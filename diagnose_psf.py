"""Controlled scaling / background / support ablations on preserved ShiftDot data."""
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/psf_ablation_mpl')
os.environ.setdefault('XDG_CACHE_HOME','/tmp/psf_ablation_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from option import load_config
from diff_capture.psf import load_bank, kernels_at
from diff_capture.spatial_blur import SpatialBlur
from compare_real_psf import metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/psf_ablation_1124'


def normalize(a):
    a=np.maximum(np.asarray(a,dtype=np.float32),0)
    return a/a.sum((-1,-2),keepdims=True)


def replace(bank,a):
    a=normalize(a)
    if a.ndim==3:
        a=a.reshape(*bank.geometry.grid_size,25,25)
    # Compact feature shape only marks the dense optical path in this audit.
    return dataclasses.replace(bank,kernels=torch.from_numpy(a.copy())[None],
        conditions=torch.zeros((1,625,*bank.geometry.grid_size)))


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=False)
    old=load_bank(load_config(ROOT/'configs/lab_qfhd.yml'),[1])
    new=load_bank(load_config(ROOT/'configs/lab_qfhd_1124_nodes.yml'),[1])
    folder=ROOT.parent/'dataset_960-540/PSF_LAB_1124_01'
    spec=importlib.util.spec_from_file_location('zemax_scale',ROOT.parent/'dataset_960-540/PSF_Zemax/generate.py')
    scale=importlib.util.module_from_spec(spec);spec.loader.exec_module(scale)
    old25=old.kernels[0].numpy()
    # Two explicit conventions: direct pitch-4 sampling vs centered area bins.
    point=np.pad(old25[...,::2,::2],((0,0),(0,0),(6,6),(6,6)))
    area=np.pad(scale.half_scale(old25),((0,0),(0,0),(6,6),(6,6)))
    oldroot=ROOT.parent/'dataset_FHD/PSF_LAB'
    raw=np.array(Image.open(oldroot/'G255sparseDot80.tif'))
    protocol=json.loads((oldroot/'input_protocol.json').read_text())['illumination']
    # 49 FHD pixels span 25 QFHD samples. No cross-node contamination at pitch 64.
    raw49=np.stack([raw[y-24:y+25,x-24:x+25] for y in protocol['y_positions']
                   for x in protocol['x_positions']]).reshape(17,30,49,49)
    point25=raw49[...,::2,::2]
    yy,xx=np.mgrid[-12:13,-12:13]
    ring=(abs(yy)>6)|(abs(xx)>6)
    bg_old=np.median(point25[...,ring],axis=-1)
    # Approximate the limited one-dot footprint, to isolate support effects.
    short=np.zeros((25,25),np.float32);short[11:15,11:15]=1
    variants={
        '1109_current':old,
        '1109_half_point_13':replace(old,point),
        '1109_half_area_13':replace(old,area),
        '1109_point_full_25':replace(old,point25),
        '1109_point_full_25_bg':replace(old,point25-bg_old[...,None,None]),
        '1109_half_point_short_support':replace(old,point*short),
    }
    with np.load(folder/'kernels.npz') as d:
        rawnew=d['raw_patches_25x25'];owned=d['ownership_25x25']
        bg=d['background_dn'][:,None,None]
        rawowned=np.where(owned,rawnew,0)
        corrected=np.where(owned,np.maximum(rawnew-bg,0),0)
        variants['new_no_bg_no_threshold']=replace(new,rawowned)
        variants['new_bg_no_threshold']=replace(new,corrected)
        variants['new_current']=new
        # Brightness scaling before sum normalization must not change shape.
        invariant=float(np.max(abs(normalize(rawowned)-normalize(rawowned*np.float32(128)))))
        processing_mass=dict(
            background_removed_median_fraction=float(np.median(1-corrected.sum((1,2))/rawowned.sum((1,2)))),
            threshold_removed_median_fraction=float(np.median(d['removed_positive_energy_fraction'])))
    prior=ROOT/'runs/lab_qfhd_dat_blur_20261123'
    sharp=np.array(Image.open(prior/'input_float32.tif'))
    real=np.fromfile(prior/'G192_Normalized.DAT',dtype='<f4').reshape(540,960)*np.float32(128)
    context=F.pad(torch.from_numpy(sharp)[None,None],(12,)*4,mode='reflect')
    rows={};images={};local={}
    with torch.inference_mode():
        for name,bank in variants.items():
            result=SpatialBlur(bank)(context,torch.tensor([[0,0]]),torch.tensor([0]))[0,0].numpy()
            images[name]=result
            rows[name]={'full':metrics(result,real),'interior12':metrics(result[12:-12,12:-12],real[12:-12,12:-12]),
                        'roi':metrics(result[320:392,140:212],real[320:392,140:212])}
            k=kernels_at(bank,[[170,358],[480,268]]).numpy();local[name]=k
            rows[name]['kernels_at_roi_and_center']=[]
            for v in k:
                cx=float((v*xx).sum());cy=float((v*yy).sum())
                rows[name]['kernels_at_roi_and_center'].append(dict(cx=cx,cy=cy,
                    sigma_x=float(np.sqrt((v*(xx-cx)**2).sum())),
                    sigma_y=float(np.sqrt((v*(yy-cy)**2).sum())),
                    energy_3x3=float(v[11:14,11:14].sum()),energy_5x5=float(v[10:15,10:15].sum())))
            Image.fromarray(result).save(OUT/f'{name}.tif',compression='tiff_deflate')
            print(name,rows[name]['interior12']['rmse'],flush=True)
    # Verify identical baselines before interpreting differences.
    expected=np.array(Image.open(prior/'blur_float32.tif'))
    assert np.max(abs(images['1109_current']-expected))<1e-3
    expected_new=np.array(Image.open(ROOT/'runs/lab_qfhd_1124_shiftdot_real_comparison/new_psf_float32.tif'))
    assert np.array_equal(images['new_current'],expected_new)
    report=dict(metrics=rows,normalization_gain128_max_abs_error=invariant,
        new_removed_mass=processing_mass,
        operations={
            '1109_current':'FHD 25x25 coefficients with only node coordinates halved; existing baseline',
            '1109_half_point_13':'FHD 25x25 sampled at even offsets, yielding 13x13; renormalized, zero-padded',
            '1109_half_area_13':'FHD 25x25 integrated into centered width-two bins; 13x13, zero-padded',
            '1109_point_full_25':'49x49 signed FHD source sampled at even offsets to 25x25 QFHD; clip negatives, normalize',
            '1109_point_full_25_bg':'previous variant minus median of ring outside central 13x13, clip, normalize',
            '1109_half_point_short_support':'point13 restricted to offsets -1..2 on each axis, an extraction support diagnostic',
            'new_no_bg_no_threshold':'same exclusive ownership, all nonnegative raw samples retained',
            'new_bg_no_threshold':'same ownership/background correction; threshold and connectivity removal disabled',
            'new_current':'saved new bank, including background correction and connected threshold support'},
        limitations=['Same saved ShiftDot and real pair; no registration or gain fitting.',
            'Pitch-4 resampling of an existing pitch-2 response does not undo prior RAW/GEO processing.',
            'Disabling new thresholds does not undo the exclusive ownership boundary.',
            'Lower RMSE on this pair is not proof of a physically accurate PSF.'],
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [prior/'input_float32.tif',prior/'G192_Normalized.DAT',oldroot/'G255sparseDot80.tif',folder/'kernels.npz']})
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    names=list(rows)
    axes[0].barh(names,[rows[n]['interior12']['rmse'] for n in names]);axes[0].invert_yaxis()
    axes[0].set_xlabel('RMSE vs real (12px border excluded)')
    for n in ('1109_current','1109_half_point_13','new_no_bg_no_threshold','new_current'):
        axes[1].plot(np.arange(140,212),images[n][358,140:212],label=n)
    axes[1].plot(np.arange(140,212),real[358,140:212],color='black',lw=2,label='real')
    axes[1].set_title('Same ShiftDot input; row y=358');axes[1].legend(fontsize=8)
    fig.savefig(OUT/'ablation.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for n in ('1109_current','1109_half_point_13','new_no_bg_no_threshold','new_current'):
        v=local[n][0]
        axes[0].plot(np.arange(-12,13),v.sum(0),label=n)
        axes[1].plot(np.arange(13),[float(v[(abs(xx)<=r)&(abs(yy)<=r)].sum()) for r in range(13)],label=n)
    axes[0].set_title('Kernel x marginal at (170,358)');axes[0].set_yscale('log')
    axes[1].set_title('Cumulative energy within square radius');axes[1].legend(fontsize=8)
    fig.savefig(OUT/'kernel_profiles.png',dpi=170);plt.close(fig)
    print(json.dumps({'normalization_error':invariant,'removed_mass':processing_mass},indent=2))


if __name__=='__main__':main()
