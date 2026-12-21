# v2 기준 설정

| 모드 | 학습 | 평가 |
|---|---|---|
| real | `train/real_full_mean.yml` | `test/real_full_mean.yml` |
| sim | `train/sim_full_mean.yml` | `test/sim_full_mean.yml` |

초기 LR은 1e-5이며 epoch마다 20회 업데이트합니다. real은 500 epoch(10,000회), sim은 100 epoch(2,000회)입니다. 균일 crop과 유효 픽셀의 정규화 MSE를 사용합니다.

진행 중인 학습을 연장할 때는 학습을 중지한 후 학습 YAML의 `train.epochs`만 늘리고 `--resume --extend-schedule`로 재개합니다. 저장한 LR부터 남은 업데이트 동안 cosine 방식으로 0까지 줄입니다. 이후 재개할 때는 `--resume`만 사용합니다.

네 가지 Full 평균 설정은 `mask_backward: soft_topk`를 사용합니다. 촬영과 평가에서는 logit 상위 50%를 켜고 학습 역전파에서만 Soft Top-K를 사용합니다. PNG의 중앙값 표시와는 독립적입니다.
이 키가 없는 기존 YAML은 median STE를 유지합니다. 기존 학습을 정확히 재개하려면 원래 YAML을 사용하세요.
기존 `real.yml`, `sim.yml` 및 `*_low_lr.yml`은 고정 sensor 정규화 실험용으로 유지합니다.

`restoration_norm: full_mean`은 crop 전 Full의 평균 DN을 샘플별로 구하고 최소 1 DN으로 제한합니다.
복원부의 세 영상과 학습 오차를 이 값으로 나누고 출력에 다시 곱합니다.
기존 모델의 `sensor` 방식은 15375를 사용합니다. 평가 시 옵션을 생략하면 checkpoint 설정을 따릅니다.

- real: 실측 Full + panel full-on. Masked 촬영만 시뮬레이션합니다.
- sim: panel full-on으로 Full·M·1−M을 모두 시뮬레이션합니다.
- 학습은 d0–d4, 테스트는 d5·d6입니다. Validation은 비어 있고 test로 checkpoint를 선택하지 않습니다.
- 모든 파일 경로는 해당 YAML 기준입니다.

프로젝트 루트에서 필요한 모드를 선택합니다.

```bash
.venv-green/bin/python train.py --config configs/train/real_full_mean.yml --device cuda:0
.venv-green/bin/python train.py --config configs/train/sim_full_mean.yml --device cuda:0
# 학습 완료 후 평가
.venv-green/bin/python evaluate.py --config configs/test/real_full_mean.yml --device cuda:0
.venv-green/bin/python evaluate.py --config configs/test/sim_full_mean.yml --device cuda:0
```

학습 YAML은 input·data·network·train·output·export를 지정합니다.
테스트 YAML은 여기에 `evaluation.checkpoint`와 `evaluation.output`을 추가합니다.
`--checkpoint`, `--output` CLI 옵션으로 테스트 경로를 덮어쓸 수도 있습니다.
기존 출력 폴더는 덮어쓰지 않으므로 재평가 시 새 경로를 지정하세요.

## 저장 형식

학습 시작·재개 직후와 매 epoch에 d0를 `runs/<name>/previews/uXXXXXX/`에 저장합니다.
최종 d5·d6 결과는 학습 시 `runs/<name>/`, 독립 평가 시 `runs/<name>_test/`에 저장합니다.

- `export.preview_tiff: false`로 중간 TIFF 저장을 끕니다. 필요한 실험에서만 `true`로 설정합니다.
- 학습 종료 평가와 독립 평가 모두 `export.tiff: false`가 기본입니다. `true`로 바꾸면 `tiff_files: [d5_restored]`에 지정한 원본 DN 영상만 float32 TIFF로 저장합니다.
- 예를 들어 `tiff_files: [d5_restored, d6_restored, d5_masked_blur]`로 세 장을 선택합니다. 확장자는 생략합니다. 영상 종류는 `full`, `masked_blur`, `masked_blur_complement`, `restored`, `gt`입니다.
- 전체 저장은 `tiff: true`와 `tiff_files: all`로 설정합니다. 이 선택은 중간 프리뷰에 영향을 주지 않습니다.
- `export.png: true`이면 Full, masked blur (M과 1−M), 복원 영상, GT를 각각 중앙값 기준으로 표시합니다. 중앙값은 128이며 최대 절대 편차를 기준으로 양쪽을 대칭으로 펼칩니다. 상수 영상은 128로 표시합니다. mask와 complement는 0/255 PNG입니다.
- 중앙값 방식에서는 `png_percentiles`와 `png_range_dn`을 모두 `null`로 둡니다. 절대 밝기는 TIFF 또는 파일별 `median_dn`으로 비교하세요.
- `display.json`과 `export_manifest.json`에서 각각 프리뷰와 평가의 파일명 및 표시 범위를 확인할 수 있습니다.
- `status.json`과 `history.jsonl`의 `eta_finish_kst`는 최종 평가와 내보내기를 제외한 학습 종료 예상 시각입니다.

과거 YAML의 `export.dat` 값은 `export.tiff`로 읽습니다. 기존 입력 DAT와 보정 파일은 그대로 사용합니다.
