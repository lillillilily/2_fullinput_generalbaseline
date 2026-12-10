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

import atomic_io
import checkpoint
import evaluator
from data import image_io, prefetch, sampling
from diff_capture import psf
from model.archs import training

ARCHITECTURE = "fhd-v5-full-anchored-v1"


class Trainer:
    """Own optimizer state; compose the same pipeline used by evaluation."""

    def __init__(
        self, pipeline, dataset, config, protocol, output, restore=None
    ):
        self.pipeline = pipeline
        self.dataset = dataset
        self.config = config
        self.protocol = protocol
        self.output = output
        self.writer = None
        self._input_prefetch = None
        self.evaluator = evaluator.Evaluator(
            pipeline, dataset, protocol, output
        )
        self.epoch, self.next_sample, self.updates = 0, 0, 0
        self.best, self.last_validation = -math.inf, None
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
            lr=config.learning_rate,
            eps=config.optimizer_eps,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
        total_updates = config.epochs * math.ceil(
            len(protocol["train"]) / config.batch_size
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_updates,
            eta_min=config.min_learning_rate,
        )
        if restore is not None:
            self.restore(restore)
        else:
            self.initialize_pattern()
        if config.activation_checkpointing:
            training.enable_activation_checkpointing(self.pipeline.predictor)
            training.enable_activation_checkpointing(self.pipeline.deblur)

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
        gray, _ = self.dataset.sample(
            self.protocol["train"][0], self.pipeline.device
        )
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
        """Accumulate a batch of full-preview/crop-loss samples, then update."""
        self.pipeline.train()
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        mask_gradients = []
        for item in items:
            gray, target = self.sample(item["filename"], self.pipeline.device)
            ids = torch.tensor(
                [self.pipeline.psf_index[item["psf_number"]]],
                device=self.pipeline.device,
            )
            origin = torch.tensor([item["origin"]], device=self.pipeline.device)
            y, x = item["origin"]
            p = self.config.crop_size
            with torch.no_grad():
                preview = self.pipeline.capture.make_preview(gray, ids)
                condition = self.pipeline.capture.psf.condition(ids)
                context = F.pad(gray, (psf.RADIUS,) * 4, mode="reflect")[
                    ..., y : y + p + 2 * psf.RADIUS, x : x + p + 2 * psf.RADIUS
                ]
            prediction = self.pipeline.predict_pattern(preview, condition)
            logits, features, mask = (
                prediction.logits,
                prediction.features,
                prediction.mask,
            )
            if float(mask.detach().mean()) != 0.5:
                raise RuntimeError("Mask must be global exact-half")
            logits.register_hook(
                lambda g: mask_gradients.append(float(g.detach().abs().max()))
            )
            restored = self.pipeline.reconstruct(
                context, origin, ids, mask, condition
            )
            loss = F.mse_loss(
                restored[:, :1], target[..., y : y + p, x : x + p]
            )
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite loss")
            (loss * self.config.loss_weight / len(items)).backward()
            losses.append(float(loss.detach()))
            del prediction, logits, features, mask, restored, loss
        values = {}
        for group in self.optimizer.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if (
                not params
                and self.config.capture_count == 0
                and group["name"] != "deblur"
            ):
                values[group["name"] + "_grad_norm"] = 0.0
                continue
            if not params:
                raise RuntimeError("Missing gradient " + group["name"])
            norm = torch.nn.utils.clip_grad_norm_(
                params, self.config.grad_clip, error_if_nonfinite=True
            )
            values[group["name"] + "_grad_norm"] = float(norm)
        if self.config.capture_count and (
            not mask_gradients or max(mask_gradients) <= 0
        ):
            raise RuntimeError("No gradient through pattern logits")
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        self.updates += 1
        self.optimizer.zero_grad(set_to_none=True)
        if self.writer is not None:
            self.writer.add_scalar(
                "Loss/train", float(np.mean(losses)), self.updates
            )
            self.writer.add_scalar("LR/backbone", lr, self.updates)
            self.writer.add_scalar("LR/predictor", lr, self.updates)
        return dict(
            loss=float(np.mean(losses)),
            lr=lr,
            mask_logit_grad_max=max(mask_gradients, default=0.0),
            **values,
        )

    def save(self, name):
        if self.writer is not None:
            self.writer.flush()
        atomic_io.atomic_torch_save(
            dict(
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
                temperature=1.0,
                initialization=self.initialization,
                rng_cpu=torch.get_rng_state(),
                rng_python=random.getstate(),
                rng_cuda=(
                    torch.cuda.get_rng_state_all()
                    if self.pipeline.device.type == "cuda"
                    else []
                ),
            ),
            self.output / name,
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
                row = dict(
                    phase="train",
                    epoch=current_epoch + 1,
                    updates=self.updates,
                    samples=self.next_sample,
                    total_samples=len(plan),
                    seconds=time.monotonic() - tick,
                    **values,
                )
                history.write(json.dumps(row, allow_nan=False) + "\n")
                image_io.save_json(self.output / "status.json", row)
                if (
                    self.updates % self.config.log_interval == 0
                    or self.updates == 1
                ):
                    batch = math.ceil(self.next_sample / self.config.batch_size)
                    batches = math.ceil(len(plan) / self.config.batch_size)
                    print(
                        f"[Batch {batch}/{batches}] "
                        f"Loss: {values['loss']:.6f}  LR: {values['lr']:.3e}  "
                        f"Time: {row['seconds']:.2f}s  Update: {self.updates}",
                        flush=True,
                    )
                if (
                    self.updates == 1
                    or self.updates % self.config.checkpoint_interval == 0
                ):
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
        """Run epochs, select on full validation PSNR, then evaluate best on test."""
        started = time.monotonic()
        with (self.output / "history.jsonl").open("a", buffering=1) as history:
            while self.epoch < self.config.epochs:
                epoch_started = time.monotonic()
                self.train_epoch(history)
                val = self.validate_epoch()
                improved = val["psnr_y"] > self.best
                if improved:
                    self.best = val["psnr_y"]
                self.epoch += 1
                self.next_sample = 0
                self.save("latest.pt")
                if improved:
                    self.save("best.pt")
                record = dict(
                    phase="epoch_complete",
                    epoch=self.epoch,
                    updates=self.updates,
                    validation=val,
                    best_eval_psnr=self.best,
                    seconds=time.monotonic() - epoch_started,
                )
                history.write(json.dumps(record, allow_nan=False) + "\n")
                image_io.save_json(self.output / "status.json", record)
                print(
                    f"[Epoch {self.epoch}/{self.config.epochs}] "
                    f"PSNR: {val['psnr_y']:.4f}  "
                    f"Best: {self.best:.4f}  "
                    f"Time: {record['seconds']:.1f}s",
                    flush=True,
                )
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
