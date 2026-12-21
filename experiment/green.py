"""Isolated sensor-G training/evaluation contract with exact-resume checks."""
import hashlib
import json
from pathlib import Path
import random
import time
import math
import os
from collections import deque
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import torch
import yaml
from PIL import Image

from data.green_pairs import GreenPairs
from diff_capture.green import DN_SCALE, SHAPE, verify_runtime
from experiment.atomic_io import atomic_torch_save
from experiment.runtime import configure_runtime, run_lock
from model.green_pipeline import GreenPipeline
from evaluation.green_export import DEFAULT_EXPORT, IMAGE_LABELS, export_pair

ARCHITECTURE = "green-full-anchored-v2"
PREVIOUS_ARCHITECTURE = "green-full-anchored-v1"


def selected(path):
    return yaml.safe_load(Path(path).read_text()).get("backend") == "green"


def load(path, *, test_only=False):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    expected = {"backend","name","seed","data","input","network","train","output"}
    if cfg.get("restoration_norm", "sensor") not in ("sensor", "full_mean"):
        raise ValueError("restoration_norm must be sensor or full_mean")
    if cfg.get("mask_backward","median") not in ("median","soft_topk"):
        raise ValueError("Unknown mask_backward setting")
    if cfg.get("crop_sampling","uniform") not in ("uniform","balanced"):
        raise ValueError("Unknown crop_sampling setting")
    if set(cfg) - {"evaluation", "export", "restoration_norm", "mask_backward", "crop_sampling"} != expected or cfg["backend"] != "green":
        raise ValueError("Invalid Green configuration keys")
    export = cfg.setdefault("export", dict(DEFAULT_EXPORT))
    if "dat" in export and "tiff" not in export:
        export["tiff"] = export.pop("dat")
    export.setdefault("preview_tiff", False)
    # Preserve explicit TIFF requests from profiles predating file selection.
    export.setdefault("tiff_files", "all")
    if set(export) != set(DEFAULT_EXPORT) or any(type(export[k]) is not bool for k in ("png", "tiff", "preview_tiff")):
        raise ValueError("Invalid export keys or png/tiff/preview_tiff boolean values")
    percentiles = export["png_percentiles"]
    if percentiles is not None and (not isinstance(percentiles, list) or len(percentiles) != 2
                                    or not 0 <= percentiles[0] < percentiles[1] <= 100):
        raise ValueError("png_percentiles must be null or two increasing values in [0,100]")
    limits = export["png_range_dn"]
    if limits is not None and (not isinstance(limits, list) or len(limits) != 2
            or not all(math.isfinite(float(v)) for v in limits) or limits[0] >= limits[1]):
        raise ValueError("png_range_dn must be null or two increasing finite DN values")
    if "evaluation" in cfg:
        if set(cfg["evaluation"]) != {"checkpoint", "output"}:
            raise ValueError("evaluation must contain checkpoint and output")
        cfg["evaluation"] = {k:str((path.parent/value).resolve()) for k,value in cfg["evaluation"].items()}
    nested = {"input":{"mode","mask_gradient","panel_files"},
              "data":{"root","train_root","train","validation","test"},
              "network":{"width","deep_blocks","predictor_width"},
              "train":{"epochs","crop_size","updates_per_epoch","learning_rate","grad_clip"},
              "output":{"root"}}
    for group, keys in nested.items():
        if set(cfg[group]) != keys:
            raise ValueError(f"Invalid Green {group} keys")
    if not cfg["name"] or Path(cfg["name"]).name != cfg["name"] or cfg["name"] in (".",".."):
        raise ValueError("name must be a directory basename")
    cfg["data"]["root"] = str((path.parent/cfg["data"]["root"]).resolve())
    cfg["data"]["train_root"] = str((path.parent/cfg["data"]["train_root"]).resolve())
    cfg["output"]["root"] = str((path.parent/cfg["output"]["root"]).resolve())
    groups = [cfg["data"][s] for s in ("train","validation","test")]
    flat = sum(groups, [])
    if not groups[0] or not groups[2] or len(flat) != len(set(flat)):
        raise ValueError("Train and test must be nonempty; all splits must be disjoint (validation may be empty)")
    if any(s not in [f"d{i}" for i in range(7)] for s in flat):
        raise ValueError("Expected measured d0 ... d6 sessions")
    selection = export["tiff_files"]
    if selection != "all":
        sessions = groups[2] if export["tiff"] else [f"d{i}" for i in range(7)]
        allowed = {f"{s}_{label}" for s in sessions for label in IMAGE_LABELS}
        if not isinstance(selection, list) or not selection or any(
                not isinstance(key, str) or key not in allowed for key in selection):
            raise ValueError("tiff_files must be all or a list of test image names without extensions")
    settings = cfg["input"]
    if settings["mode"] not in ("real", "sim"):
        raise ValueError("input.mode must be real or sim")
    if settings["mask_gradient"] not in ("continuous", "binary_g192"):
        raise ValueError("input.mask_gradient must be continuous or binary_g192")
    if not isinstance(settings["panel_files"], dict) or set(settings["panel_files"]) != set(flat):
        raise ValueError("input.panel_files must map every selected session to its unmasked panel PNG/NPY")
    settings["panel_files"] = {name:str((path.parent/file).resolve())
                               for name,file in settings["panel_files"].items()}
    sessions = cfg["data"]["test"] if test_only else flat
    cfg["panel_sha256"] = {name:hashlib.sha256(Path(settings["panel_files"][name]).read_bytes()).hexdigest()
                            for name in sessions}
    tr = cfg["train"]
    alignment = GreenPipeline.crop_alignment
    if (type(tr["crop_size"]) is not int or not alignment <= tr["crop_size"] <= min(SHAPE)
            or tr["crop_size"] % alignment):
        raise ValueError(f"crop_size must fit the physical frame and be a multiple of {alignment}")
    if any(type(tr[k]) is not int or tr[k]<1 for k in ("epochs","updates_per_epoch")):
        raise ValueError("epochs and updates_per_epoch must be positive integers")
    if any(not math.isfinite(float(tr[k])) or float(tr[k])<=0 for k in ("learning_rate","grad_clip")):
        raise ValueError("learning_rate and grad_clip must be finite positive values")
    for key,value in cfg["network"].items():
        if type(value) is not int or value<1:
            raise ValueError(f"Invalid network setting: {key}")
    cfg["runtime_sha256"] = verify_runtime()
    cfg["domain"] = "sensor_green_dn"
    cfg["network_dn_scale"] = DN_SCALE
    # Include sampling semantics in the digest: old 4-pixel runs may initialize
    # a new experiment, but must not silently exact-resume with different crops.
    cfg["training_crop_alignment"] = GreenPipeline.crop_alignment
    cfg["restoration_architecture"] = ARCHITECTURE
    cfg["condition"] = "signed_native_Bayer_13x13_response_12x16_endpoint_nodes"
    cfg["pair_sha256"] = {s: hashlib.sha256((pair_directory(cfg,s)/'provenance.json').read_bytes()).hexdigest() for s in sessions}
    return cfg


def pair_directory(cfg, name):
    key = "train_root" if name in cfg["data"]["train"] else "root"
    return Path(cfg["data"][key])/name


def digest(cfg):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()


def create(cfg, device, *, architecture=ARCHITECTURE, test_only=False):
    if architecture not in (PREVIOUS_ARCHITECTURE, ARCHITECTURE):
        raise ValueError(f"Unsupported Green architecture: {architecture!r}")
    configure_runtime(cfg["seed"])
    splits = ("test",) if test_only else ("train", "validation", "test")
    sessions = [name for split in splits for name in cfg["data"][split]]
    data = GreenPairs(cfg["data"]["root"], sessions,
                      cfg["runtime_sha256"], include_full=cfg["input"]["mode"] == "real",
                      panel_files=cfg["input"]["panel_files"],
                      session_dirs={s:pair_directory(cfg,s) for s in sessions})
    if cfg["input"]["mask_gradient"] == "binary_g192":
        if any(not torch.all(panel == 192) for panel in data.panels.values()):
            raise ValueError("binary_g192 requires uniform G192 panel files; use continuous for other codes")
    model = GreenPipeline(**cfg["network"], legacy_v1=architecture == PREVIOUS_ARCHITECTURE,
                          restoration_norm=cfg.get("restoration_norm", "sensor"),
                          mask_backward=cfg.get("mask_backward","median")).to(device)
    model.input_mode = cfg["input"]["mode"]
    model.binary_surrogate = cfg["input"]["mask_gradient"] == "binary_g192"
    return model, data


def predict_sample(model, data, name, device, *, crop=None, return_mask=False, return_scale=False, return_captures=False):
    full, gt = data.sample(name, device)
    prediction, mask, valid, scale, *extra = model(data.panel(name, device), input_mode=model.input_mode,
        real_full=full if model.input_mode == "real" else None, crop=crop,
        binary_surrogate=model.binary_surrogate, golden_pos=data.golden_positions[name], return_scale=True,
        return_captures=return_captures)
    return (prediction, gt, valid) + ((mask,) if return_mask else ()) + ((scale,) if return_scale else ()) + tuple(extra)


@torch.no_grad()
def save_preview(model, data, cfg, device, output, updates):
    """Export the fixed training example using the same captures as restoration."""
    model.eval()
    name = cfg["data"]["train"][0]
    prediction, gt, _, mask, captures = predict_sample(model,data,name,device,return_mask=True,return_captures=True)
    directory = output/"previews"/f"u{updates:06d}"
    directory.mkdir(parents=True,exist_ok=False)
    settings = dict(cfg["export"], tiff=cfg["export"].get("preview_tiff", False), tiff_files="all")
    record = export_frame(directory,name,prediction,gt,mask,captures,settings)
    record.update(update=updates,session=name,input_mode=model.input_mode)
    (directory/"display.json").write_text(json.dumps(record,indent=2)+"\n")
    return str(directory.relative_to(output))


def export_frame(directory,name,prediction,gt,mask,captures,settings):
    def plane(tensor):
        return tensor[0,0].detach().cpu().numpy()
    record = export_pair(directory,name,plane(prediction),plane(gt),settings,
                         captures=map(plane,captures))
    values = mask[0,0].detach().cpu().numpy()
    if not np.isin(values,[0,1]).all():
        raise ValueError("Preview mask must contain actual binary capture values")
    image = (values*255).astype(np.uint8)
    if settings["png"]:
        Image.fromarray(image).save(directory/f"{name}_mask.png")
        Image.fromarray(255-image).save(directory/f"{name}_mask_complement.png")
    record["mask_open_fraction"] = float(values.mean())
    return record


def load_weights(model, state):
    if state.get("config", {}).get("restoration_norm", "sensor") != model.restoration_norm:
        raise ValueError("Checkpoint restoration normalization differs from model")
    if state.get("architecture") not in (PREVIOUS_ARCHITECTURE, ARCHITECTURE) or state.get("domain") != "sensor_green_dn":
        raise ValueError("Green single-channel checkpoint required; legacy ISP/YCbCr checkpoints cannot be resumed or initialized")
    model.load_state_dict(state["model"], strict=True)


@torch.no_grad()
def score(model, data, names, device, output=None, export=None):
    model.eval()
    rows = {}
    exports = {}
    for name in names:
        prediction, gt, valid, *extra = predict_sample(model, data, name, device,
            return_mask=output is not None, return_captures=output is not None)
        if prediction.shape != gt.shape or valid.shape != gt.shape or valid.dtype != torch.bool:
            raise ValueError(f"Invalid evaluation shapes or valid mask for {name}")
        if not valid.any() or not torch.isfinite(prediction).all() or not torch.isfinite(gt).all():
            raise ValueError(f"Empty valid region or nonfinite evaluation values for {name}")
        error = prediction.double()-gt.double()
        error = error[valid]
        rmse = error.square().mean().sqrt().item()
        rows[name] = dict(rmse_dn=rmse, bias_dn=error.mean().item(),
            psnr_green_db=None if rmse==0 else 20*math.log10(DN_SCALE/rmse))
        if output is not None:
            mask, captures = extra
            exports[name] = export_frame(Path(output),name,prediction,gt,mask,captures,export or DEFAULT_EXPORT)
    if output is not None:
        (output/"export_manifest.json").write_text(json.dumps(exports,indent=2)+"\n")
    return dict(sessions=rows, mean_rmse_dn=float(np.mean([r["rmse_dn"] for r in rows.values()])))


def train(args):
    cfg = load(args.config)
    output = Path(cfg["output"]["root"])/cfg["name"]
    if args.resume and not (output/"latest.pt").is_file():
        raise FileNotFoundError(f"Cannot resume without {output/'latest.pt'}")
    model, data = create(cfg,args.device)
    output.mkdir(parents=True,exist_ok=args.resume)
    with run_lock(output):
        _train_locked(args,cfg,model,data,output)


def resume_extension(cfg, state, allow_extension):
    """Validate a resume and return the old update limit if increasing epochs."""
    old = state["config"]
    previous = dict(cfg, export=old.get("export", cfg["export"]))
    old_epochs = old["train"]["epochs"]
    extending = allow_extension and cfg["train"]["epochs"] > old_epochs
    if extending:
        previous["train"] = dict(cfg["train"], epochs=old_epochs)
    if state.get("architecture") != ARCHITECTURE or state.get("config_sha256") != digest(previous):
        raise ValueError("Green configuration changed. Use --resume --extend-schedule for an epoch increase only, or --init-weights in a new run")
    if extending:
        limit = old_epochs * cfg["train"]["updates_per_epoch"]
        if state["updates"] >= limit:
            raise ValueError("Cosine schedule already completed; initialize a new run instead")
        return limit
    return None


def extend_cosine(optimizer, remaining):
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)


def _train_locked(args,cfg,model,data,output):
    tr = cfg["train"]
    optimizer = torch.optim.AdamW(list(model.predictor.parameters()) + list(model.deblur.parameters()),lr=float(tr["learning_rate"]),weight_decay=0)
    total = tr["epochs"]*tr["updates_per_epoch"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total)
    rng = random.Random(cfg["seed"])
    balanced = cfg.get("crop_sampling") == "balanced"
    if balanced:
        axes, pixel_weight = model.layout.balanced_sampler(tr["crop_size"],args.device)
    updates, best = 0, float("inf")
    init = "from_scratch"
    if args.init_weights:
        state = torch.load(args.init_weights,map_location="cpu",weights_only=False)
        if state.get("config", {}).get("runtime_sha256") != cfg["runtime_sha256"]:
            raise ValueError("Weights use a different Green calibration")
        load_weights(model,state)
        init = str(args.init_weights.resolve())
    if args.resume:
        state = torch.load(output/"latest.pt",map_location="cpu",weights_only=False)
        old_limit = resume_extension(cfg,state,getattr(args,"extend_schedule",False))
        load_weights(model,state)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        updates,best,init = state["updates"],state["best_rmse_dn"],state["initialization"]
        if old_limit is not None:
            scheduler = extend_cosine(optimizer,total-updates)
            event = dict(update=updates,previous_total=old_limit,total_updates=total,
                         learning_rate=optimizer.param_groups[0]["lr"],remaining_steps=total-updates)
            with (output/"schedule_extensions.jsonl").open("a") as log:
                print(json.dumps(event),file=log)
            print("Extended cosine schedule",event,flush=True)
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if str(args.device).startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda_rng"],device=args.device)
    (output/"resolved_config.json").write_text(json.dumps(cfg,indent=2)+"\n")
    (output/"environment.json").write_text(json.dumps(dict(torch=str(torch.__version__),
        device=args.device,cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        preview_interval_updates=tr["updates_per_epoch"],
        gpu=torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") else None),indent=2)+"\n")
    def save(name):
        atomic_torch_save(dict(architecture=ARCHITECTURE,domain="sensor_green_dn",
            model=model.state_dict(),config=cfg,config_sha256=digest(cfg),
            optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            updates=updates,best_rmse_dn=best,initialization=init,rng=rng.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(args.device) if str(args.device).startswith("cuda") else None),output/name)
    limit = min(total,updates+1) if args.smoke else total
    first_update = updates + 1
    step_times, preview_times = deque(maxlen=20), deque(maxlen=3)
    def status(record):
        temporary = output/".status.json.tmp"
        temporary.write_text(json.dumps(record,indent=2)+"\n")
        temporary.replace(output/"status.json")
    with (output/"history.jsonl").open("a",buffering=1) as log:
        while updates<limit:
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize(args.device)
                torch.cuda.reset_peak_memory_stats(args.device)
            tick=time.perf_counter()
            model.train()
            name=rng.choice(cfg["data"]["train"])
            size=tr["crop_size"]
            if balanced:
                origin=tuple(rng.choices(pos,weights=probs,k=1)[0] for pos,probs in axes)
            else:
                origin=model.layout.sample_frame_origin(size, rng)
            y,x=origin
            optimizer.zero_grad(set_to_none=True)
            pred, gt, valid, scale = predict_sample(model, data, name, args.device, crop=(y,x,size,size),return_scale=True)
            error = pred-gt[...,y:y+size,x:x+size]
            squared=(error/scale).square()
            if balanced:
                squared=squared*pixel_weight[y:y+size,x:x+size]
            if not valid.any():
                raise ValueError("Empty training support")
            loss=squared[valid].mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Green loss")
            loss.backward()
            predictor_norm = torch.nn.utils.clip_grad_norm_(model.predictor.parameters(),float(tr["grad_clip"]),error_if_nonfinite=True)
            norm=torch.nn.utils.clip_grad_norm_(model.deblur.parameters(),float(tr["grad_clip"]),error_if_nonfinite=True)
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step(); scheduler.step(); updates+=1
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize(args.device)
            row=dict(update=updates,session=name,origin=origin,loss=float(loss.detach()),
                     rmse_dn=float(error.detach()[valid].square().mean().sqrt()),scale_dn=scale.item(),
                     grad_norm=float(norm),predictor_grad_norm=float(predictor_norm),input_mode=model.input_mode,seconds=time.perf_counter()-tick)
            if str(args.device).startswith("cuda"):
                row["peak_allocated_mib"] = torch.cuda.max_memory_allocated(args.device)/1024**2
            if cfg["data"]["validation"] and updates%tr["updates_per_epoch"]==0:
                val=score(model,data,cfg["data"]["validation"],args.device)
                log.write(json.dumps(dict(update=updates,validation=val))+"\n")
                if val["mean_rmse_dn"]<best:
                    best=val["mean_rmse_dn"]; save("best.pt")
            save("latest.pt")
            del pred, gt, loss, error, squared
            optimizer.zero_grad(set_to_none=True)
            preview_seconds = 0.0
            if updates == first_update or updates % tr["updates_per_epoch"] == 0:
                preview_tick = time.perf_counter()
                row["preview"] = save_preview(model,data,cfg,args.device,output,updates)
                preview_seconds = time.perf_counter()-preview_tick
                preview_times.append(preview_seconds)
            wall_seconds = time.perf_counter()-tick
            step_times.append(wall_seconds-preview_seconds)
            seconds_per_update = sum(step_times)/len(step_times)
            if preview_times:
                seconds_per_update += sum(preview_times)/len(preview_times)/tr["updates_per_epoch"]
            eta_seconds = max(0.0,(total-updates)*seconds_per_update)
            now = datetime.now(ZoneInfo("Asia/Seoul"))
            row.update(phase="training",epoch=(updates-1)//tr["updates_per_epoch"]+1,
                total_epochs=tr["epochs"],total_updates=total,learning_rate=learning_rate,
                wall_seconds=wall_seconds,preview_seconds=preview_seconds,
                estimated_seconds_per_update=seconds_per_update,eta_seconds=eta_seconds,
                eta_finish_kst=(now+timedelta(seconds=eta_seconds)).isoformat(timespec="seconds"),
                updated_at_kst=now.isoformat(timespec="seconds"),
                eta_scope="Remaining training updates including checkpoint and amortized previews; final test/export excluded")
            log.write(json.dumps(row)+"\n"); print(row,flush=True)
            status(row)
            if args.smoke:
                (output/"smoke.json").write_text(json.dumps(row,indent=2)+"\n")
        if not args.smoke:
            status(dict(phase="testing",update=updates,total_updates=total))
            selected = "best.pt" if cfg["data"]["validation"] else "latest.pt"
            load_weights(model,torch.load(output/selected,map_location="cpu",weights_only=False))
            result=score(model,data,cfg["data"]["test"],args.device,output,export=cfg["export"])
            (output/"test.json").write_text(json.dumps(result,indent=2)+"\n")
            status(dict(phase="complete",update=updates,total_updates=total,test=result))


def evaluate(args):
    cfg=load(args.config, test_only=True)
    evaluation = cfg.get("evaluation", {})
    checkpoint_path = args.checkpoint or evaluation.get("checkpoint")
    output_path = args.output or evaluation.get("output")
    if not checkpoint_path or not output_path:
        raise ValueError("Set evaluation.checkpoint/output in test YAML or pass --checkpoint/--output")
    checkpoint_path, output_path = Path(checkpoint_path), Path(output_path)
    state=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    if state.get("config",{}).get("runtime_sha256") != cfg["runtime_sha256"]:
        raise ValueError("Checkpoint uses different Green calibration")
    training_mode = state.get("config", {}).get("input", {}).get("mode")
    if training_mode is not None and training_mode != cfg["input"]["mode"] and not args.allow_cross_mode:
        raise ValueError(f"Checkpoint input mode {training_mode!r} differs from test mode {cfg['input']['mode']!r}; "
                         "pass --allow-cross-mode for an intentional comparison")
    checkpoint_norm = state["config"].get("restoration_norm", "sensor")
    if cfg.get("restoration_norm", checkpoint_norm) != checkpoint_norm:
        raise ValueError("Test configuration and checkpoint restoration normalization differ")
    cfg["restoration_norm"] = checkpoint_norm
    cfg["restoration_architecture"] = state.get("architecture")
    model,data=create(cfg,args.device,architecture=state.get("architecture"),test_only=True)
    load_weights(model,state)
    cfg["evaluation"] = dict(checkpoint=str(checkpoint_path.resolve()), output=str(output_path.resolve()),
                             checkpoint_architecture=state["architecture"], checkpoint_update=state.get("updates"),
                             checkpoint_input_mode=training_mode)
    output_path.mkdir(parents=True,exist_ok=False)
    result=score(model,data,cfg["data"]["test"],args.device,output_path,export=cfg["export"])
    (output_path/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    (output_path/"resolved_config.json").write_text(json.dumps(cfg,indent=2)+"\n")
