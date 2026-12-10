"""Compare a new PSF with the preserved 11/23 QFHD panel/real experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/lgd_real_comparison_mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp/lgd_real_comparison_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from option import load_config
from diff_capture.psf import load_bank
from diff_capture.spatial_blur import SpatialBlur

ROOT=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(sim, real):
    sim,real=sim.astype(np.float64),real.astype(np.float64)
    d=sim-real
    return dict(rmse=float(np.sqrt(np.mean(d*d))),mae=float(np.abs(d).mean()),
                mean_sim_minus_real=float(d.mean()),
                pearson_r=float(np.corrcoef(sim.ravel(),real.ravel())[0,1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous',type=Path,default=ROOT/'runs/lab_qfhd_dat_blur_20261123')
    p.add_argument('--config',type=Path,default=ROOT/'configs/lab_qfhd_1124_nodes.yml')
    p.add_argument('--output',type=Path,default=ROOT/'runs/lab_qfhd_1124_shiftdot_real_comparison')
    args=p.parse_args()
    torch.set_num_threads(4)
    prior=json.loads((args.previous/'real_comparison/metrics.json').read_text())
    generation=json.loads((args.previous/'generation.json').read_text())
    # Reuse exactly the data and brightness convention of the earlier comparison.
    for name,expected in prior['source_sha256'].items():
        if sha(args.previous/name)!=expected:
            raise ValueError(f'Preserved source hash changed: {name}')
    sharp=np.asarray(Image.open(args.previous/'input_float32.tif')).copy()
    old=np.asarray(Image.open(args.previous/'blur_float32.tif')).copy()
    real=np.fromfile(args.previous/'G192_Normalized.DAT',dtype='<f4').reshape(prior['shape_hw'])
    real=real*np.float32(prior['real_multiply_by'])
    config=load_config(args.config)
    assert sharp.dtype==old.dtype==np.float32
    assert sharp.shape==old.shape==real.shape==tuple(config.image_size_hw)
    bank=load_bank(config,[1])
    with torch.inference_mode():
        new=SpatialBlur(bank)(F.pad(torch.from_numpy(sharp)[None,None],(12,)*4,mode='reflect'),
                             torch.tensor([[0,0]]),torch.tensor([0]))[0,0].numpy()
    assert np.isfinite(new).all()
    x0,y0,x1,y1=prior['roi_xyxy']; px,py=prior['profile_anchor_xy']
    regions={'full_image':(slice(None),slice(None)),
             'interior_border_12':(slice(12,-12),slice(12,-12)),
             'previous_roi':(slice(y0,y1),slice(x0,x1))}
    stats={name:{key:metrics(arr[sl],real[sl]) for key,sl in regions.items()}
           for name,arr in [('input',sharp),('old_psf',old),('new_psf',new)]}
    for region in ('full_image','interior_border_12'):
        for key,value in prior[region].items():
            if not np.isclose(stats['old_psf'][region][key],value,rtol=1e-6,atol=1e-6):
                raise AssertionError(f'Cannot reproduce previous metric: {region}/{key}')
    args.output.mkdir(parents=True,exist_ok=False)
    for name,arr in [('input',sharp),('real',real),('old_psf',old),('new_psf',new)]:
        Image.fromarray(arr).save(args.output/f'{name}_float32.tif',compression='tiff_deflate')
    labels=['ShiftDot merged input','Real (DAT x 128)','ShiftDot + previous PSF','ShiftDot + new PSF (1124)']
    arrays=[sharp,real,old,new]
    for filename,limits in [('comparison.png',prior['display']['enhanced_common_range']),
                            ('full_range_comparison.png',prior['display']['full_common_range'])]:
        fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
        for ax,arr,label in zip(axes.flat,arrays,labels):
            im=ax.imshow(arr,cmap='gray',vmin=limits[0],vmax=limits[1],interpolation='nearest')
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='orange',lw=1))
            ax.set_title(label); ax.axis('off')
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label='DN (shared display range)')
        fig.savefig(args.output/filename,dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    limits=prior['display']['residual_range']
    for ax,arr,label in zip(axes,[old,new],['Previous - real','New - real']):
        im=ax.imshow(arr-real,cmap='RdBu_r',vmin=limits[0],vmax=limits[1],interpolation='nearest')
        ax.set_title(label);ax.axis('off')
    fig.colorbar(im,ax=axes.tolist(),label='DN residual (shared range)')
    fig.savefig(args.output/'residual_comparison.png',dpi=160);plt.close(fig)
    fig=plt.figure(figsize=(14,8),layout='constrained'); grid=fig.add_gridspec(2,4)
    limits=prior['display']['enhanced_common_range']
    for i,(arr,label) in enumerate(zip(arrays,labels)):
        ax=fig.add_subplot(grid[0,i]);ax.imshow(arr[y0:y1,x0:x1],cmap='gray',
            vmin=limits[0],vmax=limits[1],interpolation='nearest',extent=[x0,x1,y1,y0])
        ax.axhline(py,color='orange',lw=.7);ax.axvline(px,color='orange',lw=.7)
        ax.set_title(label)
    for ax,vertical in [(fig.add_subplot(grid[1,:2]),False),(fig.add_subplot(grid[1,2:]),True)]:
        for arr,label in zip(arrays,labels):
            ax.plot(np.arange(y0,y1) if vertical else np.arange(x0,x1),
                    arr[y0:y1,px] if vertical else arr[py,x0:x1],label=label,lw=1.4)
        ax.set_title(f'Column x={px}' if vertical else f'Row y={py}')
        ax.set_ylabel('DN');ax.legend(fontsize=8);ax.grid(alpha=.3)
    fig.savefig(args.output/'roi_profiles.png',dpi=170);plt.close(fig)
    report=dict(previous=str(args.previous.resolve()),config=str(args.config.resolve()),
                input_provenance=dict(original=generation['input'],
                                      original_sha256=generation['input_sha256'],
                                      median_scaling=generation['median_scaling'],
                                      used_saved_float32_input=True),
                source_sha256=prior['source_sha256'],
                psf_protocol_sha256=sha(config.psf_root/'protocol.json'),
                psf_kernel_sha256=sha(config.psf_root/'kernels.npz'),
                comparison='Same saved panel input, coordinates and old real scaling; no extra registration, gamma, brightness fitting or Q8; metrics use unclipped FP32 arrays.',
                real_scale=prior['real_multiply_by'],shape_hw=list(sharp.shape),
                roi_xyxy=prior['roi_xyxy'],profile_anchor_xy=prior['profile_anchor_xy'],
                display=prior['display'],old_metrics_reproduced=True,metrics=stats,
                interpretation='One preserved measurement pair. Alignment, panel/camera effects and acquisition differences remain; this is not a calibration-independent PSF ranking.')
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'metrics':stats},indent=2))


if __name__=='__main__':main()
