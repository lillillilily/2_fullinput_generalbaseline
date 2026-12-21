# 센서 G predictor 비교

## 실험 조건

- 프로젝트의 `real_full_mean.yml`에서 v2 복원부와 predictor 크기, 실측 Full 입력, 실측 GT, Masked CaptureSim 두 장, LR 1e-5, 128×128 crop을 가져온다. 모든 실험은 패널에서 정확히 50%를 켠다. 경계 가중치는 없다.
- d0–d3만 학습에 쓴다. d4는 후보를 검토하는 데 쓴다. d5·d6는 후속 비교에만 사용한다. 같은 장치의 세션들이며 앞선 프로젝트 진단에서도 본 데이터다.
- `warm.py`는 초기 predictor, 고정 난수, 평활화한 난수, 체크보드의 촬영을 캐시해 복원부만 600회 학습한다. 이후 모든 조건에서 같은 초기 predictor와 이 복원부를 불러오고 AdamW를 새로 만든다. 초기 패턴 중 일부와 비슷한 방법에 유리할 수 있다.
- `compare.py`는 조건마다 학습 세션과 crop 순서를 일치시킨다. 시뮬레이터는 고정 응답을 공유하고 각 세션의 GoldenPos 관련 텐서를 별도 보관한다. d0에서 다른 세션으로 바꿨다가 돌아왔을 때 기본 forward와 비교한다.
- 학습 손실은 Full 평균으로 나눈 오차의 MSE다. 평가는 540×960 전체 해상도에서 DN RMSE를 계산한다. `inner`는 네 변에서 8픽셀을 제외한다. `top2`는 각 업데이트에서 원본 logit의 gradient 제곱합 중 가장 큰 두 픽셀이 차지하는 비율의 중앙값이다. `flip`은 d4에서 해당 방법의 초기 mask와 다른 픽셀 비율이다.

## 비교 방법

| 이름 | 이진화와 역전파 |
|---|---|
| median | 전체 상위 절반 점등, 두 중앙값을 통한 기존 sigmoid STE |
| soft_topk | 동일한 순방향, soft 확률 합을 절반으로 고정한 암시적 미분 |
| projected | 동일한 순방향, 평균을 뺀 logit에 0.25를 곱한 선형 STE |
| haar | 2×2 블록마다 가로·세로·대각 Haar 계수와 부호 반전으로 6개 패턴 점수를 구한다. 최대 점수 한 개를 선택하며 softmax STE를 쓴다. 블록 내에 두 픽셀을 켜는 모든 패턴을 허용한다. 독립적인 가로·세로 차분을 적분하는 방식은 실험하지 않았다. |
| gabor | logit에 단일 주기 4픽셀의 7×7 Gabor 필터 4방향을 적용한다. 위치별 절댓값 최대 응답의 부호를 유지하고 soft_topk로 이진화한다. 연속 각도 조향은 구현하지 않았다. |
| blob | 5×5 단일 평균 필터를 logit에 적용한 뒤 soft_topk를 적용한다. 명시적인 중심·반경 회귀는 포함하지 않는다. |
| random | seed 123의 고정 난수 패턴을 사용하고 복원부만 학습한다. |

기준선으로 d0–d3 전체에 최소제곱으로 맞춘 단일 계수 × 실측 Full도 비교한다. 학습된 복원부와 별도로 계산한다.

## 재현

[결과표](results.md)와 [집계 데이터](summary.json)에 각 조건의 측정값을 기록한다. `seed21`, `seed37`은 학습 세션·crop 추출용 난수 시드다. 모델 초기화는 양쪽 모두 1이다. 저장된 결과를 덮어쓰지 않도록 새 실험 폴더에 네 Python 파일을 복사한다. 폴더는 `ai_runs/` 바로 아래에 둔다. 아래 명령에서 predictor를 해당 폴더명으로 바꿔 실행한다.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
.venv-green/bin/python ai_runs/predictor/warm.py
.venv-green/bin/python ai_runs/predictor/compare.py
.venv-green/bin/python ai_runs/predictor/compare.py --seed 37 --steps 120 --decay --test --arms gabor haar random median soft_topk
.venv-green/bin/python ai_runs/predictor/report.py
```

후속 비교는 1차 d4에서 가장 낮은 오차를 보인 두 학습형 후보와 기존 median, soft Top-K, 고정 무작위를 비교한다. 초기 mask 재촬영은 학습한 복원부를 그대로 사용하고 predictor만 공통 초기 가중치로 되돌린다. 이 값은 고정 mask로 처음부터 재학습했을 때의 점수와 다를 수 있다. 시뮬레이터의 GPU 누적 순서에 따른 미세한 부동소수점 차이가 발생할 수 있다.

상세 JSON의 `contrast_ratio`는 M 촬영과 1−M 촬영 사이의 절댓값 차이 평균을 실측 Full 평균으로 나눈 값이다. `transitions`는 가로·세로 인접 픽셀의 on/off 상태가 다른 비율의 평균이다. `peak_mib`는 PyTorch가 할당한 최대 GPU 메모리, `elapsed`는 d4 중간 확인을 포함한 학습 시간(초)이다.

## 권고

다음 predictor 실험은 기존 50% 점등을 유지하고 역전파만 `mask_backward: soft_topk`로 바꾼다. 2차에서 logit 두 픽셀의 gradient 제곱합 비중이 99.94%에서 0.33%로 낮아졌다. d5·d6 평균 RMSE의 차이는 0.0021 DN으로 작고 1차 d4에서는 순위가 반대였다. 따라서 학습 신호 개선을 위한 선택이며 복원 성능 우위는 미확정이다. 실측 Full에 계수 하나를 곱한 비교군이 3.343 DN으로 더 낮았다. 장기 비교에서는 이 비교군 및 동일 복원부의 초기 mask 재촬영 결과를 함께 확인한다.
