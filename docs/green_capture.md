# CaptureSim Green integration

The `green` backend retains only model-runtime components from
`CaptureSim_Green_20261217`. `diff_capture/core/` contains Torch operators and
model loaders; `diff_capture/assets/` contains fixed responses, LUT metadata,
anchors, background, black reference and GoldenPos. `assets/manifest.json`
verifies their hashes. The original source-manifest identity is retained for
existing checkpoints and measured pairs; arithmetic and calibration are unchanged.
Network coordinate helpers live in `model/coordinates.py`.

Examples, reference DATs, detector, phase-merge helper and pair-generation CLI
are not part of the plugin. `tools/prepare_green_pairs.py` uses the original
handoff in `../00_prepare_cam_and_calibration/CaptureSim_Green_20261217` and
verifies all its source hashes. Regression tests live in `tests/`.

## Domains and inputs

`GreenSimulator` accepts float32 full logical panel codes `[B,1,540,960]` in
0–255 and an optional actual binary mask (including a binary-valued STE
tensor). The mask multiplies codes **before** the LUT. Full, M and 1−M are
separate physical forwards; they are not added to obtain Full. The output is
clipped sensor G DN plus fixed valid support, not signed LAB DN or RGB16 ISP
G. The handoff rejects GoldenPos windows outside the sensor, so all returned
output pixels are valid. No empirical gain or random noise is added.

The path is measured RAW response → photographed-black subtraction → G-only
bilinear interpolation → clipping → GoldenPos 13×13 mean. `tiff_round=True`
is for parity checks only; training keeps float values. Crop currently renders
the full panel and slices the final output. This retains exact physical
support but is not yet a sparse crop optimization. Clipping before averaging
prevents blindly replacing the entire operator with one linear sparse map.

Continuous-code masking has the LUT's true zero derivative at code zero.
`binary_g192(soft_mask)` exposes the handoff's separate 0/G192 threshold forward
with code-2/190 surrogate derivative. `GreenPipeline.simulate(...,
binary_surrogate=True)` uses that surrogate for both complementary actual
masks and rejects inputs other than G192. This is an approximate gradient,
not a derivative through discrete thresholding.

## Model

`GreenPipeline` uses the existing predictor and FullAnchoredDeblur with one
image channel. KAM uses signed 13×13 native Bayer response patches sampled
at a 12×16 grid of logical endpoint nodes. These descriptors keep amplitude
and CFA information; they are not normalized Zemax PSFs. Every source still
participates in the physical capture. Descriptor interpolation is a network
conditioning choice, not an optical approximation.

The public pipeline accepts and returns sensor DN. Restoration uses the
sensor range 15375 when normalization is omitted. The default training profile selects Full mean. With `restoration_norm: full_mean`, the scale
is the per-sample mean of the physical Full before padding or cropping,
floored at 1 DN. Full and both masked observations share that divisor.
The restored output is multiplied by the same scale. Training uses MSE of
the DN error divided by that scale. Masks remain binary. Predictor input,
PSF conditioning and PSNR retain the sensor range. A checkpoint without
this setting uses the original sensor normalization.

Green restoration v2 uses replicate padding in its spatial convolutions. Each
of the three decoder PixelShuffle stages applies a centered separable
`[1, 2, 1]/4` filter before adding the skip features. This averages the four
subpixel gains on constant features. The predictor, sensor renderer and
540×960-to-544×960 reflected input layout retain their capture geometry.
Both crop training and full-frame evaluation use the same decoder.

V1 and v2 share learned parameter names and shapes. Evaluating a v1 checkpoint
selects the original v1 padding and PixelShuffle. The standalone evaluation's
`resolved_config.json` records the source checkpoint path, update, architecture
and effective restoration architecture. For training, initialize a new run
from v1 with `--init-weights`. Exact resume requires v2 and the same run config.
Use `--allow-cross-mode` for an intentional real/sim checkpoint crossover.

## Real / sim input modes

| input.mode | Model inputs | Full / predictor preview | M and 1−M |
|---|---|---|---|
| real | real_full + panel_codes | measured sensor G DN | simulated from masked panel codes |
| sim | panel_codes | simulated | simulated from masked panel codes |

Full is never reconstructed by adding masked captures. Real mode makes two
capture calls; sim mode makes three. Both train predictor and restoration.
GT is a separate loss target, never supplied to the inference forward.
`real_full` is mandatory in real mode and rejected in sim mode. Both input
arrays are float32 `[B,1,540,960]` on the model device, but their units differ:
real Full is sensor G DN, panel is display code 0–255.

```python
restored, mask, valid = model(panel_codes, input_mode="real", real_full=real_full,
                              crop=(206, 304, 128, 128), golden_pos=session_golden)
restored, mask, valid = model(panel_codes, input_mode="sim",
                              crop=(206, 304, 128, 128), golden_pos=session_golden)
```

The session GoldenPos aligns simulated masked observations to the measured
pair's output mapping. Calibration is fixed and excluded from learned
checkpoints. Switching sessions reloads the fixed simulator; startup overhead
is not covered by the earlier steady-state capture latency report.

## Training data and configuration

Training sessions d0–d4 are in `datasets/train/`, with `real_full.DAT`,
`panel_full_on.png`, `gt.DAT`, `GoldenPos_0.DAT` and `provenance.json` per session.
See `datasets/README.md` and `datasets/train/manifest.json`. Both test sessions d5/d6 are in `datasets/test`, with no validation split.
Panel PNG contains the actual native PNG's
logical G lattice, with unchanged codes (no gamma or normalization). Only d0
is uniform G192; d1–d6 have spatially corrected values. Therefore both configs
use `input.mask_gradient: continuous`; the G192-only surrogate is rejected
for non-G192 input. At off sites the exact LUT code derivative is zero.

`data.train_root` selects training pairs, `data.root` selects validation/test
pairs, and `input.panel_files` records an explicit panel file per session.
Resolved panel hashes and pair provenance hashes are part of the run digest.
In sim mode the pair loader does not open the real Full file; training still
loads measured GT and fixed GoldenPos. Inference via `model(...)` needs no GT.

Use the prepared `.venv-green` environment:

```bash
# real Full anchor, simulated masked observations
CUDA_VISIBLE_DEVICES=1 .venv-green/bin/python train.py --config configs/train/real_full_mean.yml --device cuda:0 --smoke
# all observations simulated from panel input
CUDA_VISIBLE_DEVICES=1 .venv-green/bin/python train.py --config configs/train/sim_full_mean.yml --device cuda:0 --smoke
```

These configurations create separate new run directories. After a run exists,
use `--resume` with that same config.

Training/test are session splits within one setup; d0/d1 were used
in response calibration. These are not independent camera/panel tests.
There is no validation split: test uses the final checkpoint, with no test-based
checkpoint selection. PSNR uses range 15375.
The legacy root `raw/*.DAT` is ISP-domain and is not accepted as Green data.
Targets are measured 16-phase merges, never generated from the simulator.

For evaluation, use the matching mode configuration:

```bash
.venv-green/bin/python evaluate.py --config configs/test/real_full_mean.yml --device cuda:0
```

Crop dimensions are multiples of eight. After full sensor capture, the network
uses the enclosing 8-aligned window on the padded canvas and returns the
requested physical pixels. Training includes crops touching all four frame
edges. Reflected rows supply input context and receive no target or loss.
Calling `restore` on an already extracted patch requires an aligned origin
(physical `y+2` and `x` are multiples of eight). `simulate(...)` remains a convenience
wrapper for `input_mode="sim"`. Unit routing tests are in
`tests/test_green_input_modes.py`.

## Output files

Full, both masked captures, restored and GT use independent median-centered PNGs.
Each median maps to gray 128, with a symmetric range based on the maximum absolute deviation.
Binary masks remain black and white. The manifest records each median and display range.
Use `export.preview_tiff` for intermediate float32 TIFFs (default off) and `export.tiff`
for final evaluation TIFFs (default off). When enabled, the supplied profiles select
`tiff_files: [d5_restored]`. Set `tiff_files: all` for every test image. TIFFs preserve the original DN.
See `configs/README.md` for output options.
