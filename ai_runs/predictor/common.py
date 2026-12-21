from pathlib import Path
import json, random, sys, time
import torch
import torch.nn.functional as F
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]))
from experiment.green import load,create
from model.archs.mask import binary_mask
from diff_capture.green import DN_SCALE
device='cuda:0'
cfg=load(out.parents[1]/'configs/train/real_full_mean.yml')
train=cfg['data']['train'][:4]
model,data=create(cfg,device)
# Keep distinct GoldenPos maps but share the identical frozen response bank.
from copy import copy
maps={}
def bind(n):
    if n not in maps:
        model.enable_simulator(data.golden_positions[n])
        op=model.simulator.operator
        maps[n]=(op.crop,op.indices,op.dark,op.green_mask,op.count)
    op=model.simulator.operator
    op.crop,op.indices,op.dark,op.green_mask,op.count=maps[n]
def inputs(n):
    full,gt=data.sample(n,device)
    return full,gt,data.panel(n,device)
def logits(full):
    return model.layout.unpad(model.predictor(model.layout.pad(full/DN_SCALE),model.condition))
def observe(n,panel,m):
    bind(n)
    return torch.stack([model.simulator(panel,k)[0] for k in (m,1-m)],1)
def restore(full,pair,m,crop=None):
    scale=model.restoration_scale(full)
    masks=torch.stack([m,1-m],1)
    if crop is None:
        return model.restore(full,pair,masks,scale=scale)
    (sy,sx),(ty,tx)=model.layout.aligned_crop(crop)
    oy,ox=model.layout.offset_yx
    args=[model.layout.pad(x)[...,sy,sx] for x in (full,pair,masks)]
    return model.restore(*args,scale=scale,origin=(sy.start-oy,sx.start-ox))[...,ty,tx]
def batch(rng):
    n=rng.choice(train)
    y,x=model.layout.sample_frame_origin(128,rng)
    return n,(y,x,128,128)
def update(opt,full,gt,pair,m,crop):
    y,x,h,w=crop
    pred=restore(full,pair,m,crop)
    err=pred-gt[...,y:y+h,x:x+w]
    loss=(err/model.restoration_scale(full)).square().mean()
    loss.backward()
    norms=[torch.nn.utils.clip_grad_norm_(a.parameters(),1.,error_if_nonfinite=True).item() for a in (model.predictor,model.deblur)]
    opt.step()
    return err.detach().square().mean().sqrt().item(),norms
def stats(pred,gt):
    e=pred-gt
    return dict(rmse=e.square().mean().sqrt().item(),inner=e[...,8:-8,8:-8].square().mean().sqrt().item(),bias=e.mean().item())
