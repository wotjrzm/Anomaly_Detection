# 이상 탐지 프로젝트 (Anomaly Detection)

본 프로젝트는 트랜스포머 기반의 VAE(Transformer VAE)와 대조 학습(Contrastive Learning)을 활용하여 신용카드 사기(Credit Fraud)를 탐지하는 모델을 구현합니다. 이상 점수 산출에는 복원 오차(Reconstruction Error)와 마할라노비스 거리(Mahalanobis Distance)를 결합한 하이브리드 점수(Hybrid Score) 방식을 사용합니다.

## 프로젝트 구조 (Project Structure)

- `main.py`: 모델 학습 및 하이브리드 점수 기반 평가를 수행하는 메인 스크립트입니다.
- `dataset.py`: 데이터 로드 및 전처리를 담당합니다 (마스킹 증강 기법 적용).
- `model.py`: Transformer VAE 모델 아키텍처 및 손실 함수가 정의되어 있습니다.
- `scoring.py`: 하이브리드 점수 계산, 정상 분포 추정, 평가 지표(AUROC/AUPRC/F1)를 정의합니다. `main.py`, `visualize.py`가 공통으로 사용합니다.
- `visualize.py`: 학습된 모델을 불러와 성능 지표를 시각화하고 결과를 저장합니다.
- `iForest.py`: 베이스라인 모델인 Isolation Forest 구현체입니다.
- `DataLoader.py`: 원본 데이터셋을 다운로드하고 기본 전처리를 수행합니다.

## 요구 사항 (Requirements)

다음과 같은 Python 패키지가 필요합니다:

- `torch`
- `numpy`
- `pandas`
- `scikit-learn`
- `tqdm`
- `matplotlib`
- `seaborn`
- `torch_geometric`
- `requests`
- `torchvision`

설치는 다음 명령어를 통해 가능합니다:
```bash
pip install -r requirements.txt
```

## 사용 방법 (Usage)

### 1. 하이브리드 모델 학습 및 평가

Transformer VAE 모델을 학습하고 평가하려면 다음 명령어를 실행하세요.

```bash
python main.py
```

이 스크립트는 다음 과정을 수행합니다:
1.  신용카드 사기 데이터셋 로드 및 Train / Val / Test (60/20/20, 층화) 분할. Amount 스케일러는 Train으로만 fit.
2.  Transformer VAE 모델 학습 (Train에만 Masking Augmentation 적용).
3.  매 epoch마다 Train 정상 데이터로 잠재 공간 중심·공분산을 계산하고 Val AUPRC를 측정.
4.  Val AUPRC가 가장 높은 모델을 `model/best_model.pth`에 저장 (`PATIENCE` epoch 동안 개선 없으면 조기 종료).
5.  Val에서 F1이 최대가 되는 임계값을 정하고, Test에서 최종 성능(AUROC, AUPRC, 해당 임계값의 Precision/Recall/F1)을 보고.

### 평가 프로토콜 (Evaluation Protocol)

| 분할 | 용도 |
|---|---|
| Train | 모델 학습, Amount 스케일러 fit, 정상 분포(중심·공분산) 추정 |
| Val | 모델 선택(early stopping), 임계값 결정 |
| Test | 최종 성능 보고에만 사용 |

- AUPRC는 모든 스크립트에서 `average_precision_score`로 계산합니다.
- 평가 시 잠재 벡터는 샘플링 없이 `mu`를 사용하므로 점수가 결정적입니다.
- checkpoint에는 모델 가중치, 학습 설정, 정상 분포, Val 임계값이 함께 저장되어 `visualize.py`가 Test 데이터로 아무것도 다시 추정하지 않습니다.
- `iForest.py`도 같은 분할을 사용합니다 (Train으로 fit, Val로 임계값, Test로 평가).

### 2. 시각화 및 결과 분석

학습 완료 후, 다음 명령어로 성능 지표를 시각화할 수 있습니다.

```bash
python visualize.py
```

결과 이미지는 `image/` 디렉터리에 저장됩니다.

## 성능 시각화 (Performance Visualization)

`visualize.py` 실행 시 생성되는 주요 그래프입니다.

![성능 지표](image/vis_performance_metrics.png)

위 그래프는 다음 세 가지를 보여줍니다:
1.  **이상 점수 분포 (Anomaly Score Distribution)**: 정상 데이터(파란색)와 사기 데이터(빨간색)의 점수 분포 차이를 보여줍니다. 두 분포가 잘 분리될수록 성능이 우수함을 의미합니다.
2.  **PR 곡선 (Precision-Recall Curve)**: 불균형 데이터셋에서 중요한 AUPRC와 최적 F1 Score 지점을 나타냅니다.
3.  **혼동 행렬 (Confusion Matrix)**: Val에서 정한 임계값(Threshold)을 Test에 적용했을 때의 정답 및 오답 개수를 보여줍니다.

> 현재 이미지는 평가 방식 수정 전(Test 데이터로 정상 분포·임계값을 정하던 방식)에 생성된 것입니다. 수정된 코드로 다시 학습한 뒤 `visualize.py`를 실행하면 갱신됩니다.
