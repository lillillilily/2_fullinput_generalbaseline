# CaptureSim Green restoration

`configs/train/real_full_mean.yml`을 사용하는 센서 G DN 복원 프로젝트입니다.
캡처는 `CaptureSim_Green_20261217`, 모델은 1채널 FullAnchoredDeblur입니다.

## Capture 구성

```text
diff_capture/
├── __init__.py
├── green.py          # codes·binary mask → sensor G DN 공개 API
├── core/             # Torch 연산과 보정 자산 로더
└── assets/           # response·LUT·anchor·background·black·GoldenPos·해시
```

과거 image-space/Zemax, LAB core, ISP 캡처 자산은 제거했습니다.
네트워크 좌표 처리는 `model/coordinates.py`에 있습니다.
예제·검증 DAT·detector·pair 생성 코드는 모델 plugin에서 제외했습니다.
학습 데이터는 `datasets/train/d0`–`d4`에 모았습니다. [파일 구성](datasets/README.md)을 참고하세요.

## v2 학습과 평가

프로젝트 루트에서 실행합니다. 기본 학습은 real 모드입니다. sim 모드는 학습과 평가 모두 `sim_full_mean.yml`을 지정합니다.

```bash
.venv-green/bin/python train.py --smoke
.venv-green/bin/python train.py --resume
.venv-green/bin/python evaluate.py --config configs/test/real_full_mean.yml
```

`--smoke`는 정상 학습의 첫 업데이트를 저장합니다. 처음부터 전부 학습할 때는 위 두 학습 명령 대신 `train.py`를 한 번 실행합니다.
학습은 d0–d4, 평가는 d5·d6를 사용합니다. 실험용 스크립트와 기존 실행 결과는 필요 없습니다.

중간 프리뷰와 최종 평가에서 Full, masked blur 두 장, 복원 영상, GT를 각각 중앙값 기준으로 표시한 PNG와 이진 mask 두 장을 저장합니다.
중간·최종 float32 TIFF 저장은 기본적으로 꺼져 있습니다. 최종 TIFF는 파일을 선택하거나 전체를 저장할 수 있습니다.

[설정 및 출력 경로](configs/README.md) · [캡처와 모델](docs/green_capture.md)
