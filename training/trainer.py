"""Training state, gradient accumulation and validation-selected checkpoints."""

import contextlib
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from data import image_io, prefetch, sampling
from diff_capture import psf
from evaluation import evaluator
from experiment import atomic_io, checkpoint
from model.archs import training
from training.losses import compute_loss

ARCHITECTURE = "fhd-v5-full-anchored-v1"


class Trainer:
    """Own optimizer state; compose the same pipeline used by evaluation."""

    def __init__(self, pipeline, dataset, config, protocol, output, restore=None):
        self.pipeline = pipeline
        self.dataset = dataset
        self.config = config
        self.protocol = protocol
        self.output = output
        self.writer = None
        self._input_prefetch = None
        self.evaluator = evaluator.Evaluator(pipeline, dataset, protocol, output)
        self.epoch, self.next_sample, self.updates = 0, 0, 0
        self.best, self.last_validation = -math.inf, None
        self._build_optimizer()
        if restore is not None:
            self.restore(restore)
        else:
            self.initialize_pattern()
        if config.activation_checkpointing:
            training.enable_activation_checkpointing(self.pipeline.predictor)
            training.enable_activation_checkpointing(self.pipeline.deblur)

    def _build_optimizer(self) -> None:
        """Preserve parameter-group order for optimizer checkpoint compatibility."""
        self.optimizer = torch.optim.AdamW(
            [
                dict(
                    name="shared_encoder",
                    params=self.pipeline.predictor.shared_encoder.parameters(),
                ),
                dict(
                    name="pattern_head",
                    params=self.pipeline.predictor.pattern_head.parameters(),
                ),
                dict(name="deblur", params=self.pipeline.deblur.parameters()),
            ],
            lr=self.config.learning_rate,
            eps=self.config.optimizer_eps,
            betas=self.config.betas,
            weight_decay=self.config.weight_decay,
        )
        total_updates = self.config.epochs * math.ceil(
            len(self.protocol["train"]) / self.config.batch_size
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_updates,
            eta_min=self.config.min_learning_rate,
        )

    def restore(self, restore):
        """Restore weights, optimizer, progress and RNG from one checkpoint."""
        if restore.get("architecture") != ARCHITECTURE or restore.get(
            "config_sha256"
        ) != checkpoint.config_digest(self.config):
            raise ValueError(
                "Checkpoint architecture/protocol differs; exact resume only"
            )
        if restore.get("selection_metric") != "validation_psnr_y":
            raise ValueError(
                "Checkpoint uses the previous selection metric; start a new run. Existing weights remain usable for evaluation."
            )
        checkpoint.load_weights(self.pipeline, restore)
        self.optimizer.load_state_dict(restore["optimizer"])
        self.scheduler.load_state_dict(restore["scheduler"])
        self.epoch, self.next_sample, self.updates = (
            restore["epoch"],
            restore["next_sample"],
            restore["updates"],
        )
        self.best, self.last_validation = (
            restore["best_psnr"],
            restore["validation"],
        )
        self.initialization = restore["initialization"]
        torch.set_rng_state(restore["rng_cpu"])
        if self.pipeline.device.type == "cuda":
            torch.cuda.set_rng_state_all(restore["rng_cuda"])
        random.setstate(restore["rng_python"])

    def initialize_pattern(self):
        """Calibrate the predictor using the first training preview."""
        if not self.config.capture_count:
            self.initialization = dict(kind="from_scratch", parent_checkpoint=None)
            return
        gray, _ = self.dataset.sample(self.protocol["train"][0], self.pipeline.device)
        ids = torch.tensor(
            [self.pipeline.psf_index[self.protocol["train_psfs"][0]]],
            device=self.pipeline.device,
        )
        with torch.no_grad():
            preview = self.pipeline.capture.make_preview(gray, ids)
            condition = self.pipeline.capture.psf.condition(ids)
            stats = self.pipeline.initialize_pattern(preview, condition)
        self.initialization = dict(
            kind="from_scratch",
            parent_checkpoint=None,
            predictor_sha256=checkpoint.model_digest(self.pipeline.predictor),
            deblur_sha256=checkpoint.model_digest(self.pipeline.deblur),
            mask_calibration=stats,
        )

    def open_writer(self):
        """Open the original V3 logs/ event stream; purge replayed update steps."""
        self.writer = SummaryWriter(
            log_dir=str(self.output / "logs"),
            purge_step=self.updates + 1 if self.updates else None,
        )

    def close_writer(self):
        """Flush persisted TensorBoard events even on an interrupted run."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None

    @contextlib.contextmanager
    def prefetch(self, items):
        """Overlap bounded CPU decoding with updates; discard on exit/resume."""
        if self._input_prefetch is not None:
            raise RuntimeError("Input prefetch is already active")
        reader = prefetch.OrderedPrefetch(
            self.dataset,
            (item["filename"] for item in items),
            capacity=2 * self.config.batch_size,
        )
        self._input_prefetch = reader
        try:
            yield
        finally:
            self._input_prefetch = None
            reader.close()

    def sample(self, filename, device):
        """Use the same CPU-to-device conversion for decoded or direct input."""
        if self._input_prefetch is None:
            return self.dataset.sample(filename, device)
        gray, target = self._input_prefetch.take(filename)
        return gray.float()[None].to(device) / 255, target[None].to(device)

    def train_step(self, items):
        """Accumulate sample gradients, then perform one optimizer update."""
        self.pipeline.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        for item in items:
            loss = self._sample_loss(item)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite loss")
            (loss * self.config.loss_weight / len(items)).backward()
            losses.append(float(loss.detach()))
        values = self._clip_gradients()
        learning_rate = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        self.updates += 1
        self.optimizer.zero_grad(set_to_none=True)
        mean_loss = float(np.mean(losses))
        self._log_step(mean_loss, learning_rate)
        return dict(loss=mean_loss, lr=learning_rate, **values)

    def _sample_loss(self, item) -> torch.Tensor:
        """Run the three framework stages on one training crop."""
        gray, target = self.sample(item["filename"], self.pipeline.device)
        ids = torch.tensor(
            [self.pipeline.psf_index[item["psf_number"]]], device=self.pipeline.device
        )
        origins = torch.tensor([item["origin"]], device=self.pipeline.device)
        y, x = item["origin"]
        crop_size = self.config.crop_size
        with torch.no_grad():
            condition = self.pipeline.capture.psf.condition(ids)
            context = F.pad(gray, (psf.RADIUS,) * 4, mode="reflect")[
                ...,
                y : y + crop_size + 2 * psf.RADIUS,
                x : x + crop_size + 2 * psf.RADIUS,
            ]
        # Stage 1 — Pattern prediction (omitted for Full-only).
        mask = self._predict_mask(gray, ids, condition)
        # Stage 2 — Differentiable optical capture formation.
        observations = self.pipeline.form_captures(context, origins, ids, mask)
        # Stage 3 — Full-anchored restoration; loss uses only the target crop.
        restored = self.pipeline.restore_captures(observations, condition, origins)
        return compute_loss(restored, target[..., y : y + crop_size, x : x + crop_size])

    def _predict_mask(self, gray, ids, condition):
        if not self.config.capture_count:
            return None
        with torch.no_grad():
            preview = self.pipeline.capture.make_preview(gray, ids)
        return self.pipeline.predict_pattern(preview, condition).mask

    def _clip_gradients(self) -> dict[str, float]:
        values = {}
        for group in self.optimizer.param_groups:
            parameters = [
                parameter for parameter in group["params"] if parameter.grad is not None
            ]
            if not parameters:
                continue
            norm = torch.nn.utils.clip_grad_norm_(
                parameters, self.config.grad_clip, error_if_nonfinite=True
            )
            values[group["name"] + "_grad_norm"] = float(norm)
        return values

    def _log_step(self, loss: float, learning_rate: float) -> None:
        if self.writer is None:
            return
        self.writer.add_scalar("Loss/train", loss, self.updates)
        self.writer.add_scalar("LR/backbone", learning_rate, self.updates)
        self.writer.add_scalar("LR/predictor", learning_rate, self.updates)

    def save(self, name):
        if self.writer is not None:
            self.writer.flush()
        atomic_io.atomic_torch_save(self._checkpoint_state(), self.output / name)

    def _checkpoint_state(self) -> dict:
        """Serialize the original checkpoint schema without moving any tensors."""
        return dict(
            architecture=ARCHITECTURE,
            psf_method=self.pipeline.geometry.method,
            config=self.config.record(),
            config_sha256=checkpoint.config_digest(self.config),
            predictor_model_config=self.pipeline.predictor.config(),
            predictor=self.pipeline.predictor.state_dict(),
            deblur=self.pipeline.deblur.state_dict(),
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            epoch=self.epoch,
            next_sample=self.next_sample,
            updates=self.updates,
            selection_metric="validation_psnr_y",
            best_psnr=self.best,
            validation=self.last_validation,
            initialization=self.initialization,
            rng_cpu=torch.get_rng_state(),
            rng_python=random.getstate(),
            rng_cuda=(
                torch.cuda.get_rng_state_all()
                if self.pipeline.device.type == "cuda"
                else []
            ),
        )

    def train_epoch(self, history):
        """Execute the remaining deterministic sample plan for this epoch."""
        current_epoch = self.epoch
        plan = sampling.epoch_plan(
            self.protocol["train"],
            self.protocol["train_psfs"],
            self.config.seed,
            current_epoch,
            self.config.crop_size,
            layout=self.config.layout,
        )
        print(
            f"[Epoch {current_epoch + 1}/{self.config.epochs}] "
            f"Samples: {self.next_sample}/{len(plan)}  "
            f"LR: {self.optimizer.param_groups[0]['lr']:.3e}",
            flush=True,
        )
        with self.prefetch(plan[self.next_sample :]):
            while self.next_sample < len(plan):
                tick = time.monotonic()
                items = plan[
                    self.next_sample : self.next_sample + self.config.batch_size
                ]
                values = self.train_step(items)
                self.next_sample += len(items)
                self._record_batch(history, values, len(plan), tick)

    def _record_batch(self, history, values, total_samples, started) -> None:
        row = dict(
            phase="train",
            epoch=self.epoch + 1,
            updates=self.updates,
            samples=self.next_sample,
            total_samples=total_samples,
            seconds=time.monotonic() - started,
            **values,
        )
        history.write(json.dumps(row, allow_nan=False) + "\n")
        image_io.save_json(self.output / "status.json", row)
        if self.updates % self.config.log_interval == 0 or self.updates == 1:
            batch = math.ceil(self.next_sample / self.config.batch_size)
            batches = math.ceil(total_samples / self.config.batch_size)
            print(
                f"[Batch {batch}/{batches}] "
                f"Loss: {values['loss']:.6f}  LR: {values['lr']:.3e}  "
                f"Time: {row['seconds']:.2f}s  Update: {self.updates}",
                flush=True,
            )
        if self.updates == 1 or self.updates % self.config.checkpoint_interval == 0:
            self.save("latest.pt")

    def validate_epoch(self):
        """Evaluate all validation images."""
        current_epoch = self.epoch
        tag = f"eval_epoch_{current_epoch + 1:03d}_u{self.updates}"
        if (self.output / tag).exists():
            (self.output / tag).rename(
                self.output / (tag + f"_interrupted_{time.time_ns()}")
            )
        val = self.evaluator.evaluate(
            "eval",
            self.protocol["validation"],
            self.protocol["validation_psfs"],
            tag,
        )
        if self.writer is not None:
            self.writer.add_scalar("PSNR/val", val["psnr_y"], self.updates)
            self.writer.add_scalar("SSIM/val", val["ssim_y"], self.updates)
            self.writer.flush()
        self.last_validation = val
        return val

    def fit(self):
        """Train epochs, select by validation PSNR, then evaluate best weights."""
        started = time.monotonic()
        with (self.output / "history.jsonl").open("a", buffering=1) as history:
            while self.epoch < self.config.epochs:
                epoch_started = time.monotonic()
                self.train_epoch(history)
                validation = self.validate_epoch()
                self._complete_epoch(history, validation, epoch_started)
            image_io.save_json(
                self.output / "status.json",
                dict(
                    phase="training_complete",
                    epochs=self.epoch,
                    updates=self.updates,
                    seconds=time.monotonic() - started,
                ),
            )
        self.test_best()

    def _complete_epoch(self, history, validation, started) -> None:
        """Keep best selection, checkpoint ordering and epoch reporting unchanged."""
        improved = validation["psnr_y"] > self.best
        if improved:
            self.best = validation["psnr_y"]
        self.epoch += 1
        self.next_sample = 0
        self.save("latest.pt")
        if improved:
            self.save("best.pt")
        record = dict(
            phase="epoch_complete",
            epoch=self.epoch,
            updates=self.updates,
            validation=validation,
            best_eval_psnr=self.best,
            seconds=time.monotonic() - started,
        )
        history.write(json.dumps(record, allow_nan=False) + "\n")
        image_io.save_json(self.output / "status.json", record)
        print(
            f"[Epoch {self.epoch}/{self.config.epochs}] "
            f"PSNR: {validation['psnr_y']:.4f}  Best: {self.best:.4f}  "
            f"Time: {record['seconds']:.1f}s",
            flush=True,
        )

    def test_best(self):
        """Evaluate the validation-selected weights, retaining every test image."""
        best = checkpoint.load_checkpoint(self.output / "best.pt")
        checkpoint.load_weights(self.pipeline, best)
        del best
        del self.optimizer, self.scheduler
        if self.pipeline.device.type == "cuda":
            torch.cuda.empty_cache()
        result = self.evaluator.evaluate(
            "test",
            self.protocol["test"],
            self.protocol["test_psfs"],
            "best_test",
        )
        image_io.save_json(
            self.output / "result.json",
            dict(complete=True, test=result, best_eval_psnr=self.best),
        )
        image_io.save_json(
            self.output / "status.json",
            dict(phase="complete", epochs=self.epoch, updates=self.updates),
        )
