# MultiUFPNet V3 → FHD baseline

원본 v3의 `train → trainer → model` 형식에 FHD predictor와 Lab/Zemax blur를 추가한 코드입니다.
모델·학습 규약의 원본 대비 변경은 [docs/v3_changes.txt](docs/v3_changes.txt)에 기록합니다.

```text
Sharp → 기존 blur + Q8 → Full (YCbCr) ─────────────────┐
  └→ Preview → Predictor → mask → 기존 capture pair ──┤
                       각 capture의 실제 mask ─────────┴→ FullAnchoredDeblur
```

## Full-anchored V5 변경 (2026-12-10)

현재 폴더에는 수정된 `FullAnchoredDeblur`만 있습니다. 아래의 기존 문서 중
과거 모델 구조 설명보다 이 절과 현재 코드가 우선합니다.
검토용 `diff.patch`는 이번 작업 직전 파일을 기준으로 하며, 기존 Git HEAD 기준이 아닙니다.

- Intro는 image 3 + mask 1 channel입니다. Full mask는 내부에서 1로 만듭니다.
- 3개 early scale에서 독립 stream을 encode하고
  `Full + alpha[scale] * mean(G(Full, capture_i))`로 fusion합니다.
  앞 두 fusion은 skip에만 사용하고 마지막 fusion은 deep trunk에도 전달합니다.
- Preview projection과 fusion 이후 mask injection은 제거했습니다.
  Predictor, KAM, NAF, 광학 simulator, target, loss 및 metric 정의는 유지합니다.
- 모델 및 직접 추론 API는 N>=0과 독립 mask를 지원합니다.
  기존 simulator는 complementary pair를 유지하므로 학습 설정의 `capture_count`는
  0/1/2이며, 1은 그 pair의 첫 capture를 사용합니다.
- 기본 YAML은 **Full-only pretraining** (`capture_count: 0`, `alpha_init: 0.0`)입니다.
  Predictor는 기존 경로로 계산되지만 loss에 연결되지 않아 업데이트되지 않습니다.
- Full 입력은 원본 sharp가 아니라 기존 광학 blur와 동일한 Q8/YCbCr 변환을 거친
  unmasked capture입니다. 양자화된 pair를 합쳐 Full로 대체하지 않습니다.

직접 호출:

```python
restored = model(full, psf, captures=captures, masks=masks, origins=origins)
# full: [B,3,H,W], captures: [B,N,3,H,W], masks: [B,N,1,H,W]
# Full only: captures=masks=None (또는 두 tensor 모두 N=0)
```

Full-only checkpoint에서 다음 실험을 시작할 때는 YAML의 run name을 새로 지정하고,
`capture_count: 2`, `alpha_init: 0.01`로 바꾼 뒤 사용합니다:

```bash
python train_lgd_fusion_v3.py --config configs/lab.yml --init-weights /path/to/full_only/best.pt
```

`--init-weights`는 새 FullAnchored checkpoint의 가중치만 로드하고 alpha를 YAML 값으로
설정합니다. Optimizer/scheduler/progress는 새로 시작합니다. `--resume`은 같은 설정의
중단 재개 전용이며 함께 사용할 수 없습니다. 구형 dual-stream checkpoint는 명시적으로
거부합니다. 구형 3-channel checkpoint의 자동 migration은 제공하지 않습니다.

이번 작업은 모델 및 기존 학습·평가 경로의 전환입니다. 고정 pattern + fusion-only
학습 단계, Full-only와 multi loss의 동시 학습, batch별 N sampling, C/E ablation은
아직 별도 구현/실험이 필요합니다. 실제 데이터 장기학습과 PSNR/SSIM/ROI 성능 비교는
실행하지 않았으며, 위 joint 학습 명령은 restoration 검증 이후 사용해야 합니다.

검증: `python -m pytest -q tests/test_full_anchored.py`.
CPU의 작은 실제 네트워크로 N=0/1/2/3, gradient, 순서 불변성, PSF batch 대응,
zero-alpha/empty, crop/alignment, padding 및 학습·캐시 추론 통합을 검사합니다.

## 먼저 볼 파일

| 목적 | 위치 |
|---|---|
| 실험 설정 | `configs/lab.yml`, `configs/zemax.yml` → `option.py` |
| 학습 시작·재개 | `train_lgd_fusion_v3.py` → `trainer_fusion_v3.py` |
| 모델 연결 | `model/pipeline.py` |
| Predictor / Deblur | `model/predictor.py` / `model/deblur.py` |
| 공통 신경망 블록 | `model/archs/` |
| PSF 로딩·좌표·blur·capture | `diff_capture/` |
| 입력·split·PSF 배정 | `data/` |
| 평가·집계 | `evaluate.py` → `evaluator.py` → `metrics.py` |
| 저장·실행 환경 | `checkpoint.py`, `atomic_io.py`, `v3_runtime.py` |

[구조와 주요 함수](docs/structure.txt) · [dtype / intensity protocol](docs/dtype_protocol.txt)

## 학습·평가

명령은 이 폴더에서 실행합니다. 의존성은 `requirements.txt`에 있습니다.
YAML 상대 경로는 **YAML 파일 위치 기준**입니다. `FHD_MODEL` 전체를 옮기면
`../dataset_FHD`의 이미지·PSF·protocol을 그대로 찾습니다. 코드 폴더에 데이터 사본은 없습니다.

```bash
python train_lgd_fusion_v3.py --config configs/lab.yml --device cuda:0
python train_lgd_fusion_v3.py --config configs/zemax.yml --device cuda:0
python train_lgd_fusion_v3.py --config configs/lab.yml --device cuda:0 --resume
python train_lgd_fusion_v3.py --config configs/lab.yml --device cuda:0 --smoke
python evaluate.py --config configs/lab.yml --checkpoint runs/lab_baseline/best.pt --output runs/lab_eval --device cuda:0
tensorboard --logdir runs
```

- `name`마다 별도 run을 만듭니다. `batch_size`는 gradient accumulation을 포함한 유효 batch입니다.
- `--smoke`는 한 update와 checkpoint를 저장합니다. `--resume`은 같은 설정의 `latest.pt`를 읽습니다.
- `logs/`: TensorBoard의 loss·LR·validation PSNR/SSIM. Step은 optimizer update이며 재개 시 중복 구간을 purge합니다.
- 콘솔: `[Epoch]`, `[Batch]`, Loss·LR·시간과 평가 PSNR/SSIM을 출력합니다.
- `history.jsonl`, `status.json`: 진행 기록. `best.pt`는 전체 validation 평균 PSNR로 선택합니다.
- `config.yml`, `resolved_config.json`, `selection_protocol.json`: 입력 설정과 실제 경로·배정 기록입니다.
- 평가의 `scores.csv`, `summary.json`: 저장 전 float Y 점수. PNG는 표시용 Q8, `values.npz`는 float Y입니다.

## Blur dataset 생성

```bash
python generate_blur.py --config configs/lab.yml --output generated/lab --device cpu
python generate_blur.py --config configs/zemax.yml --split eval --output generated/zemax_eval --device cuda:0
python generate_blur.py --config configs/lab.yml --mask /path/to/binary_fhd.png --output generated/fixed_mask --device cuda:0
```

기본 출력은 `psf번호/이미지이름/preview.png`입니다. Train은 pool의 모든 조합,
eval/test는 고정 배정을 따릅니다. `--psf`로 하나를 지정할 수 있습니다.
`--mask`는 상보 capture 두 장을 추가 저장합니다. Capture PNG는 **Y 변환 전 raw grayscale uint8**입니다.
CPU/GPU는 같은 simulator를 사용하지만 backend 사이의 byte 일치는 보장하지 않습니다.
학습 predictor의 mask는 갱신되므로 고정 mask capture가 OTF 학습을 대체하지는 않습니다.

## 기본 연산

Kernel은 25×25·FP32·합=1입니다. Lab은 FHD ON JSON, Zemax는 endpoint 좌표를 사용합니다.
Preview/capture는 Q8, target/loss/metric은 limited-range Y입니다.
Predictor·Deblur·광학 계산은 기본 FP32이며 autocast를 사용하지 않습니다.
PSF feature 보간도 FP32입니다. 정밀도를 낮추는 옵션은 명시적으로 선택한 경우만 적용합니다.
MSE·AdamW·cosine 및 실험 가능한 설정값은 YAML에 명시되어 있습니다.

## FHD / Q-FHD 입력 선택

`configs/zemax_qfhd.yml`은 원본에서 생성한 960×540 이미지와 Q-FHD float32 TIFF
PSF를 사용합니다. `configs/zemax.yml`과 `configs/lab.yml`은 FHD 설정입니다.

```bash
python train_lgd_fusion_v3.py --config configs/zemax_qfhd.yml --device cuda:0 --smoke
python train_lgd_fusion_v3.py --config configs/zemax_qfhd.yml --device cuda:0
python evaluate.py --config configs/zemax_qfhd.yml --checkpoint runs/zemax_qfhd_baseline/best.pt --output runs/zemax_qfhd_eval --device cuda:0
```

- `data.image_size_hw`: 실제 파일 크기 `[H,W]`. 로더에서 resize하지 않습니다.
- `network.input_padding`: symmetric reflect로 8의 배수까지 패딩합니다.
  Q-FHD는 `[540,960] → 위 2/아래 2 → [544,960]`, FHD는 패딩이 없습니다.
- `psf.format`: Zemax는 기존 `png` 또는 `float32_tiff`, Lab은 `lab_response`입니다.
  Q-FHD TIFF의 `protocol.json` 크기·커널·셀·grid가 설정과 일치해야 합니다.
  광학 커널은 25×25 FP32/합=1을 유지하며, 조건 feature만 셀별 peak 정규화 후 Q8로 만듭니다.
- 광학 preview/capture는 실제 540×960 좌표로 계산합니다. Predictor logits를
  540×960으로 복원한 뒤 실제 픽셀의 정확히 50%를 점등합니다.
- Deblur에 full-frame capture를 넣을 때만 544×960으로 패딩하고 출력에서 제거합니다.
  loss·metric·mask/preview/restored 저장은 실제 영상 영역을 사용합니다.
- PSF endpoint는 x=0..959, y=0..539입니다. 패딩은 새 화면 영역이 아닙니다.
  네트워크 PSF feature는 y_canvas−2를 실제 좌표로 해석하고 바깥은 edge로 제한합니다.
- 학습 crop은 실제 영역 안에서 선택하되 공유 feature의 canvas 시작 좌표를 4배수로
  정렬합니다. Q-FHD 256 crop의 실제 y 시작은 2,6,...,282이며 canvas에서는 4,8,...,284입니다.
- 기존 split/PSF 번호 배정을 공유하며, 별도 중복 제외 없이 전체 split을 평가합니다.
  FHD와 Q-FHD checkpoint는 입력 규약이 다르므로 혼용하지 않습니다.

좌표 변환은 `data/layout.py`, 모델 입출력은 `model/pipeline.py`에서 관리합니다.

## Q-FHD Lab PSF 준비

`configs/lab_qfhd_1124_nodes.yml`과 `configs/lab_qfhd_panel_1124_nodes.yml`은
1124 실측 응답에서 추출한 개별 25×25 FP32 커널 32,400개를 사용합니다.
`psf.format: lab_kernel_npz`, `coordinate_mapping: native`이며 수치 입력은
`dataset_960-540/PSF_LAB_1124_01/kernels.npz`입니다. 유효 응답만 남기고
나머지는 0으로 채웠으며, 중심 사이에서는 같은 offset의 값을 bilinear 보간합니다.
추출 기준·BLACK 처리·검증 범위는 해당 폴더의 `README.txt`를 참조하세요.
새 설정은 별도 run을 사용합니다. 아래 기존 `lab_qfhd.yml`의 동작은 유지합니다.

`configs/lab_qfhd.yml`은 Q-FHD 이미지와 기존 `../dataset_FHD/PSF_LAB`을 사용합니다.
`psf.coordinate_mapping: scale_nodes`는 FHD 좌표에서 먼저 추출한 25×25 커널과
조건 feature를 수치 그대로 재사용하고 적용 중심·간격만 대상/원본 해상도 비율로
변환합니다. 첫 중심 (x,y)=(32,28)→(16,14), 간격 64→32이며 510개 노드를
Q-FHD 영역에서 공간 보간합니다. 커널 내부 픽셀 간격과 폭은 변경하지 않습니다.
응답 TIFF를 축소하거나 Q-FHD PSF 파일을 별도로 생성하지 않습니다.
이는 적용 좌표만 바꾸는 모델이며 광학적으로 반배율 resampling한 PSF와 다릅니다.

기본 `coordinate_mapping: native`는 메타데이터 해상도와 입력이 같아야 합니다.
추후 Q-FHD 실측 PSF를 사용하려면 해당 경로와 native를 명시하면 됩니다.
모델의 위·아래 2픽셀 패딩과 실제 영역 출력 규칙은 Q-FHD Zemax와 같습니다.
배경 percentile 차감은 기존 설정대로 비활성화하며 커널은 합=1 float32입니다.

```bash
python train_lgd_fusion_v3.py --config configs/lab_qfhd.yml --device cuda:0 --smoke
```

단일 DAT에 같은 blur를 적용하려면 다음을 사용합니다. DAT는 헤더 없는
little-endian float32, 행 우선 540×960입니다. DN을 변환하지 않고 reflect 경계로
계산하며 `input_float32.tif`, `blur_float32.tif`와 PNG 비교본을 저장합니다.
`--median 128`이면 blur 전 DN에 `128 / median(DAT)`를 곱합니다. 소수와
255 초과값을 유지하며 PNG만 0~255로 표시합니다. 옵션이 없으면 DN을 유지하고
PNG는 입력의 전체 min/max를 공통 표시 범위로 사용합니다. Q8/Y 변환은 없습니다.

```bash
python generate_blur.py --config configs/lab_qfhd.yml \
  --input ../../G192_ShiftDotMerge.DAT \
  --output runs/lab_qfhd_dat_blur --psf 1 --median 128 --device cpu
```

## 고정 PSF 추론

FHD/Q-FHD, Lab/Zemax의 연산 기본값은 YAML의
`runtime.deblur_precision: float32`입니다. BF16은 명시적인 실험 옵션입니다.

고정 PSF로 여러 프레임을 추론할 때는 다음 API를 사용합니다.

```python
from model.inference import FixedPSFInference

# pipeline 생성과 checkpoint 로딩을 끝낸 뒤 한 번 준비
pipeline.eval()
session = FixedPSFInference(pipeline, psf_number=1)

# 매 프레임: preview [1,1,H,W], FP32 grayscale [0,1]
prediction = session.predict_pattern(preview)
# 해당 mask로 촬영한 pair [1,2,3,H,W], FP32 limited-range YCbCr
masks = torch.stack((prediction.mask, 1 - prediction.mask), dim=1)
# full [1,3,H,W]: 별도 Full capture를 동일한 limited-range YCbCr로 변환
restored = session.restore(full, captures=captures, masks=masks)
```

PSF projection·보간·KAM의 PSF 전용 분기는 한 번 계산해 재사용하고,
이미지 특징·mask·복원은 매번 계산합니다. 학습과 기본 evaluate 경로는
캐시를 사용하지 않으며, 가중치 키·모델 구조·정밀도는 바뀌지 않습니다.
PSF가 바뀌면 새 session을 만들고 이전 session을 해제합니다.
통상적인 weight 갱신/load_state_dict, dtype/device 또는 precision 변경은
검출하여 재생성을 요구합니다. session 중 `.data` 직접 수정은 지원하지 않습니다.
동일 pipeline을 다른 스레드에서 동시에 학습/변경하지 않습니다.

단일 프레임에서는 PSF feature 준비 비용 때문에 재사용 이득이 없을 수 있습니다.

## FP32 학습 실행

중립 grayscale PNG(R=G=B)는 한 번만 decode하고, 원래 RGB→Y 변환으로 계산한
256개 uint8 값의 표를 조회합니다. 입력/target 값은 기존 처리와 같습니다.
Color PNG 및 다른 포맷은 기존 decoder의 grayscale 변환을 유지합니다.

`configs/zemax_qfhd.yml`은 FP32 activations를 보관하여 backward 재계산을 생략합니다.
메모리가 부족하면
`runtime.activation_checkpointing: true`로 되돌릴 수 있습니다. FHD와 Q-FHD Lab은
기존 checkpointing을 유지합니다. 이는 정밀도를 바꾸는 옵션이 아닙니다.
학습에서는 추론용 `FixedPSFInference` 캐시를 사용하지 않으며 PSF 합성 및 mask를
통한 gradient가 유지됩니다. GPU gradient 누적은 원래 bitwise 결정적이지 않아
같은 설정 반복에서도 작은 FP32 차이가 생기며, 학습 결과의 byte 일치를 보장하지 않습니다.


## PSF feature 다운샘플링 실행 방식

공통 Predictor의 `shared_encoder.kernel_down` 두 층은
`model/archs/psf_features.py::PSFDownsample`을 사용합니다. 기존 2×2 stride-2
convolution을 `pixel_unshuffle(2)`와 1×1 convolution으로 계산하여 느린 backward를 줄입니다.
원래 `[64,64,2,2]` weight/bias와 초기화, state_dict 키 및 optimizer parameter 연결은
유지합니다. FP32, JOINT loss/gradient, 광학 PSF와 capture 규약은 그대로입니다.
FHD/Q-FHD 및 Lab/Zemax의 공통 Predictor와 Deblur에 적용합니다.
Deblur의 image `downs` 3층은 채널 수에 맞춘 `Stride2Downsample`을 사용하고,
PSF `kernel_down` 2층은 같은 64-channel `PSFDownsample`을 사용합니다.

기존 checkpoint의 weights/optimizer를 로드할 수 있지만 weight-gradient의 FP32 누적
순서가 달라져 기존 구현과 이후 학습 궤적이 bitwise 일치한다는 뜻은 아닙니다.

## PSF feature 보간 backward

`psf_field`는 기존 four-corner forward의 곱셈·합산 순서를 유지하고, 학습에서는
세로→가로로 gradient를 누적합니다. Predictor와 Deblur 모두 같은 구현을 사용합니다.
학습된 feature를 detach/cache하지 않으며 FP32·JOINT·PSF 좌표를 유지합니다.
원래 gather backward와 FP32 누적 순서는 다르므로 이후 학습의 bitwise 일치를
보장하지는 않습니다. No-grad/inference는 같은 forward 계산만 수행합니다.


## 학습 입력 prefetch

`Trainer.train_epoch`는 다음 입력의 CPU 이미지 decode를 현재 GPU update와 겹칩니다.
Worker 1개, 최대 `2 * batch_size`개 future로 제한하며 sample/PSF/crop 순서와
FW→BW→optimizer 순서를 유지합니다. 학습 feature나 PSF 합성 결과는 cache하지 않습니다.
Epoch 종료·예외·중단 때 worker를 닫고, resume은 저장된 `next_sample`부터 다시 읽습니다.
Validation/Evaluator는 기존 직접 로딩 경로를 유지합니다.

## 보수적인 LN pointwise fusion

CUDA FP32 contiguous 입력에서는 `model/archs/ln_pointwise.py`로 독립적인
pointwise 연산만 묶습니다. Mean/variance 및 parameter gradient의 원래 PyTorch
reduction 순서와 FMA 경계를 유지합니다. CPU/다른 dtype·layout/Triton 미설치는
기존 native 경로를 사용합니다.
