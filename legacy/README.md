# 신용카드 사기 탐지: Transformer VAE + 하이브리드 이상 점수

Transformer 기반 VAE에 대조 학습(Contrastive Learning)을 더해 신용카드 사기 거래를 탐지합니다.
이상 점수는 **복원 오차**와 **잠재 공간 마할라노비스 거리**를 각각 정규화해 더한 하이브리드 점수를 사용합니다.
같은 데이터 분할과 평가 절차로 비지도·지도 학습 비교 기준(baseline)과 성능을 비교합니다.

## 데이터

- [Credit Card Fraud Detection](https://www.openml.org/d/42175) (OpenML 42175): 거래 284,807건, 사기 492건 (0.17%)
- 피처: PCA 변환된 `V1`–`V28` + `Amount` (29차원). `Time`은 사용하지 않습니다.
- 첫 실행 때 `data/`에 자동으로 내려받습니다.

## 방법

### 모델 (`model.py`)

각 피처를 하나의 토큰으로 보고 Transformer 인코더로 피처 간 관계를 학습합니다.

```
x (29) → 피처별 임베딩 + 위치 임베딩 (29×64) → Transformer Encoder → mu, logvar (16)
       → z → Linear → Transformer → 복원 x̂ (29)
```

### 손실 함수

| 항 | 적용 대상 | 목적 |
|---|---|---|
| 복원 손실 (L1) | **정상 샘플만** | 정상 패턴만 잘 복원하도록 학습 → 사기는 복원 오차가 커짐 |
| KL Divergence (×0.01) | 전체 | 잠재 공간 정규화 |
| 대조 손실 (×0.1) | 잠재 벡터 `mu` | 정상끼리는 가깝게, 정상–사기는 `MARGIN` 이상 멀게 |

- 대조 손실의 거리는 차원당 RMS 거리라서 `LATENT_DIM`을 바꿔도 `MARGIN`의 의미가 유지됩니다.
- 정상–정상 쌍과 정상–사기 쌍은 각각 따로 평균합니다. 수가 훨씬 많은 정상–정상 쌍이 손실을 독식하지 않게 하기 위해서입니다.
- 사기끼리는 당기지 않습니다. 사기 유형은 서로 다를 수 있기 때문입니다.

### 사기 샘플 오버샘플링과 증강 (`dataset.py`)

사기 샘플은 Train 정상 수의 10%가 되도록 복원추출합니다(`FRAUD_OVERSAMPLE_RATIO`).
같은 샘플이 반복되는 것을 막기 위해, 뽑힐 때마다 피처 10%를 0으로 가리고(`AUG_MASK_RATIO`) 가우시안 노이즈를 더합니다(`AUG_NOISE_STD`).

### 이상 점수 (`scoring.py`)

1. Train 정상 데이터의 `mu`로 중심과 공분산을 추정합니다.
2. 두 점수를 계산합니다.
   - 복원 오차: `mean(|x − x̂|)` (평가 시에는 샘플링 없이 `mu`로 복원)
   - 마할라노비스 거리: `sqrt((mu − c)ᵀ Σ⁻¹ (mu − c))`
3. 두 점수는 크기가 크게 다르므로, 각각 Train 정상 기준 평균·표준편차로 z-score 정규화한 뒤 더합니다.

```
hybrid = w × z(복원 오차) + z(마할라노비스)
```

복원 오차 가중치 `w`는 후보(`RECON_WEIGHT_CANDIDATES`: 0, 0.1, 0.25, 0.5, 1) 중에서 매 epoch Val AUPRC가 가장 높은 값으로 고릅니다.
`w = 0`이 선택되면 하이브리드는 마할라노비스 단독과 같아집니다.
모델 선택(어느 epoch을 저장할지)도 이렇게 고른 하이브리드 점수의 Val AUPRC로 합니다.

## 평가 프로토콜

| 분할 | 비율 | 용도 |
|---|---|---|
| Train | 60% | 학습, `Amount` 스케일러 fit, 정상 분포·정규화 통계 추정 |
| Val | 20% | 모델 선택(early stopping), 임계값 결정 |
| Test | 20% | 최종 성능 보고 전용 |

- 층화 추출로 세 분할의 사기 비율을 같게 맞춥니다.
- 모든 모델(VAE, baseline)에 같은 절차를 적용합니다: **Val에서 F1 최대 임계값 결정 → Test에 적용**.
- 하이퍼파라미터 선택(VAE의 epoch·가중치, baseline의 규제·반복 횟수)도 모두 Val로만 합니다.
- 지표: AUROC, AUPRC(`average_precision_score`), Val 임계값에서의 Precision / Recall / F1.
- 불균형이 심한 데이터라 AUROC보다 **AUPRC**가 주 지표입니다.

## 비교 모델 (`baselines.py`)

| 모델 | 종류 | Val로 고르는 것 |
|---|---|---|
| Isolation Forest | 비지도 | 없음 (라벨 없이 Train 전체로 학습) |
| Logistic Regression | 지도 | 규제 강도 `C` ∈ {0.01, 0.1, 1, 10}, `class_weight='balanced'` |
| HistGradientBoosting | 지도 | 학습률 × 규제(`l2_regularization`, `min_samples_leaf`) 4개 조합과 반복 횟수(최대 400) |

- Transformer VAE는 대조 손실에서 사기 라벨을 쓰므로 지도 학습 모델과도 비교합니다.
- 지도 학습 모델의 점수는 확률(`predict_proba`) 대신 결정 함수 값(`decision_function`)을 씁니다. 확률은 1 근처에서 같은 값으로 몰려 순위 정보가 사라지기 때문입니다.
- HistGradientBoosting은 기본 설정으로 쓰면 조기 종료가 Train 내부 10%(사기 약 30건)로 판단해 10회 반복 만에 멈춥니다. 조기 종료를 끄면 규제가 약해 반복할수록 성능이 떨어지므로, 규제를 더하고 반복 횟수를 Val로 고릅니다.
또 같은 VAE에서 **복원 오차만 / 마할라노비스만 / 하이브리드**를 따로 평가해 각 점수의 기여를 확인합니다(ablation).

## 결과

> **이 결과는 이전 버전 코드(커밋 `9f7683e`)로 얻은 것입니다.** 현재 코드에는 아래 "한계와 다음 단계"의 수정(하이브리드 가중치 선택, 학습 길이 확대, 비교 모델 조정)이 반영되어 있으며, 다시 실행한 뒤 이 섹션을 갱신할 예정입니다.

기본 설정(`config.py`), SEED 42, Colab T4 GPU에서 한 번 실행한 결과입니다.
Test 세트는 거래 56,962건 중 사기 98건이며, Precision / Recall / F1은 Val에서 정한 임계값을 Test에 적용한 값입니다.

| 모델 | 종류 | AUROC | **AUPRC** | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Isolation Forest | 비지도 | 0.954 | 0.156 | 0.237 | 0.327 | 0.275 |
| Logistic Regression | 지도 | 0.972 | **0.719** | 0.726 | 0.837 | 0.777 |
| HistGradientBoosting | 지도 | 0.768 | 0.578 | 0.739 | 0.694 | 0.716 |
| VAE (복원 오차) | 준지도 | 0.961 | 0.426 | 0.386 | 0.776 | 0.515 |
| VAE (마할라노비스) | 준지도 | 0.965 | **0.717** | 0.782 | 0.806 | **0.794** |
| VAE (하이브리드) | 준지도 | 0.966 | 0.586 | 0.682 | 0.765 | 0.721 |

원본 수치: `results/main.json`, `results/baselines.json`

![모델 비교](image/vis_model_comparison.png)

![VAE 하이브리드 점수 성능](image/vis_performance_metrics.png)

### 해석

- **VAE의 마할라노비스 점수가 가장 좋은 지도 학습 모델(Logistic Regression)과 비슷한 수준입니다.** AUPRC는 0.717 대 0.719, F1은 0.794 대 0.777입니다. 다만 Test 사기가 98건뿐이라 사기 한두 건만 달라져도 이 정도 차이가 나므로, 어느 쪽이 낫다고 말할 수는 없습니다.
- **하이브리드 점수가 마할라노비스 단독보다 낮습니다** (AUPRC 0.586). 복원 오차 단독 성능이 약한데(0.426) 같은 가중치로 더해져 오히려 성능을 깎았습니다. Val에서도 같은 경향(마할라노비스 0.700, 하이브리드 0.525)이라, Val 기준으로 점수 종류를 골랐다면 마할라노비스가 선택됐을 것입니다.
- **학습이 수렴하지 않았습니다.** 모델 선택 기준인 Val 하이브리드 AUPRC가 10 epoch까지 계속 올랐습니다 (0.474 → 0.525). 최대 epoch을 늘리면 더 좋아질 여지가 있습니다.
- **HistGradientBoosting은 조정되지 않은 결과로 봐야 합니다.** AUROC 0.768은 비지도인 Isolation Forest(0.954)보다도 낮아 비정상적입니다. 이후 확인한 결과, 기본 설정의 조기 종료가 10회 반복 만에 학습을 멈춘 것이 원인이었습니다 (현재 코드에서 수정).
- Isolation Forest는 라벨을 쓰지 않는 방법이라 AUPRC가 낮은 것이 예상된 결과입니다.

### 한계와 다음 단계

- SEED 하나로 한 번 실행한 결과입니다. 여러 시드로 반복해 평균과 편차를 봐야 모델 간 차이를 판단할 수 있습니다. (미반영)
- 하이브리드 가중치를 Val AUPRC로 고르고, 모델 선택 기준도 그 점수로 맞춥니다. (현재 코드에 반영)
- `EPOCHS`와 `PATIENCE`를 10 / 3에서 30 / 5로 늘렸습니다. (현재 코드에 반영)
- 비교 모델의 하이퍼파라미터를 Val로 고르고, 확률 대신 결정 함수 값으로 점수를 매깁니다. (현재 코드에 반영)

## 실행 방법

### 설치

```bash
pip install -r requirements.txt
```

### 순서

```bash
python main.py --quick   # (선택) 환경 점검: Train 정상 2만 건, 1 epoch. model/quick_model.pth, results/quick.json
python main.py           # Transformer VAE 학습 + 평가 (GPU 권장)
python baselines.py      # 비교 모델 학습 + 평가 (CPU로 충분)
python visualize.py      # 그래프 생성 (main.py 이후, baselines.py까지 끝났다면 비교 그래프도 생성)
```

`main.py` 명령행 옵션: `--epochs`, `--batch-size`, `--lr`, `--latent-dim`, `--seed`, `--quick`.
그 밖의 설정은 `config.py`의 `DEFAULT_CONFIG`에서 바꿉니다.

### Google Colab에서 실행

1. 런타임 → 런타임 유형 변경 → **T4 GPU**
2. 셀에서 실행:

```python
!git clone https://github.com/wotjrzm/Anomaly_Detection.git
%cd Anomaly_Detection
!pip install -q -r requirements.txt

!python main.py --quick   # 1~2분: 첫 줄에 "Device: cuda"가 나오는지 확인
!python main.py
!python baselines.py
!python visualize.py
```

3. 결과 내려받기 (Colab 세션이 끝나면 파일이 사라집니다):

```python
!zip -r outputs.zip results image model
from google.colab import files
files.download('outputs.zip')
```

## 프로젝트 구조

| 파일 | 역할 |
|---|---|
| `config.py` | 모든 설정(`DEFAULT_CONFIG`), 시드 고정, 디바이스 선택 |
| `fraud_data.py` | OpenML에서 데이터 로드 |
| `dataset.py` | Train/Val/Test 분할, 스케일링, 오버샘플링·증강, DataLoader |
| `model.py` | Transformer VAE, 손실 함수 |
| `scoring.py` | 정상 분포 추정, 이상 점수, 평가 지표, 결과 저장 (모든 스크립트가 공유) |
| `main.py` | VAE 학습, 모델 선택, 최종 평가 |
| `baselines.py` | 비교 모델 학습·평가 |
| `visualize.py` | 성능 그래프와 모델 비교 그래프 생성 |

## 주요 설정 (`config.py`)

| 키 | 기본값 | 설명 |
|---|---|---|
| `EPOCHS` / `PATIENCE` | 30 / 5 | 최대 epoch, Val AUPRC가 개선되지 않을 때 조기 종료까지의 epoch |
| `BATCH_SIZE` / `LR` | 64 / 1e-4 | |
| `LATENT_DIM` | 16 | 잠재 공간 차원 |
| `KLD_WEIGHT` / `CONTRASTIVE_WEIGHT` | 0.01 / 0.1 | 손실 가중치 |
| `MARGIN` | 2.0 | 정상–사기 최소 거리 (차원당 RMS 거리) |
| `FRAUD_OVERSAMPLE_RATIO` | 0.1 | 증강 후 사기 수 = Train 정상 수 × 비율 |
| `AUG_MASK_RATIO` / `AUG_NOISE_STD` | 0.1 / 0.05 | 사기 샘플 증강 강도 |
| `RECON_WEIGHT_CANDIDATES` | [0, 0.1, 0.25, 0.5, 1] | 하이브리드 점수의 복원 오차 가중치 후보 (Val AUPRC로 선택) |

증강·손실 관련 기본값은 위 원리에 따라 정한 출발점이며, Val AUPRC를 보며 조정하는 것을 권장합니다.
