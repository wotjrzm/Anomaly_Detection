# 복원 오차가 놓치는 사기를 정상 분포 거리로 잡는 준지도 이상탐지 (v2)

과거 거래로 학습한 모델이 **학습 때 보지 못한 사기**를 잡을 수 있는지 검증하는 프로젝트입니다. "보지 못한 사기"는 두 가지로 평가합니다.
- **미래 사기**(E4): 시간순 분할의 test 구간 사기 전체
- **처음 보는 사기 유형**(E5): 라벨에서 통째로 뺀 사기 유형 설계와 가설은 [PROJECT_PLAN.md](PROJECT_PLAN.md)에 있고, 이 저장소의 코드는 그 계획을 구현한 것입니다.

> **현재 상태**: 전체 실험 완료 (2026-12-17, Colab T4). 결과는 [results/](results/), 상세 분석은 [reports/final_report.md](reports/final_report.md)에 있습니다.
> 이전 버전(v1, 랜덤 분할 + Transformer VAE)의 코드와 결과는 [legacy/](legacy/)에 그대로 보관했습니다.

## 결과 요약

**핵심 가설 H4는 지지되지 않았습니다.** 보지 못한 사기에서도 지도 모델이 우리 모델보다 낫거나 같았고, 가장 강한 모델은 로지스틱 회귀였습니다.

| 가설 | 결과 |
| --- | --- |
| H1 복원 누출 | **일부 지지**. test 사기의 12~15%가 정상만큼 잘 복원되지만, 용량이 커져도 늘지 않음 |
| H2 보완성 | **지지**. 복원이 놓친 사기의 31.9%를 거리 점수가 잡음 (정상 오탐 0.1%) |
| H3 하이브리드 우위 | **미지지**. 복원 점수보다 +0.379 AUPRC이지만 거리 점수와 같음 (−0.006) |
| H4 보지 못한 사기 | **미지지**. E4에서 LightGBM보다 낮음, E5에서 LightGBM과 동률 |

**E4 미래 사기** (test 사기 전체, 3 fold × 5 시드)

| 모델 | AUPRC | Recall@10 | Recall@50 |
| --- | --- | --- | --- |
| Isolation Forest | 0.137 | 0.109 | 0.431 |
| ECOD | 0.199 | 0.156 | 0.630 |
| VAE 복원만 | 0.186 | 0.126 | 0.491 |
| Deep SAD | 0.673 | 0.613 | 0.814 |
| 로지스틱 회귀 | **0.776** | **0.641** | **0.863** |
| LightGBM | 0.751 | 0.631 | 0.829 |
| LightGBM + 우리 점수 | 0.741 | 0.631 | 0.848 |
| 우리 모델 | 0.613 | 0.555 | 0.834 |

우리 모델에서 LightGBM을 뺀 차이(짝지은 비교)는 다음과 같습니다.
- AUPRC: −0.138 [−0.198, −0.076]
- Recall@10: −0.064 [−0.091, −0.036]

**E5 처음 보는 사기 유형** (빠진 유형 8개 × 3 시드)

| 모델 | 빠진 유형 AUPRC | 빠진 유형 Recall@10 | 하락 폭 (익숙한 − 빠진, R@10) |
| --- | --- | --- | --- |
| Deep SAD | 0.363 | 0.493 | 0.146 |
| 로지스틱 회귀 | **0.694** | **0.642** | **0.002** |
| LightGBM | 0.454 | 0.504 | 0.121 |
| 우리 모델 | 0.393 | 0.484 | 0.123 |

우리 모델과 LightGBM을 짝지어 비교하면 Recall@10 차이는 +0.001 [−0.036, +0.040], AUPRC 차이는 −0.061 [−0.170, +0.042]입니다. 둘 다 신뢰구간이 0을 포함합니다.

**알게 된 것**

1. **성능은 대조 손실로 만든 거리 점수에서 나옵니다.**
   - 대조 손실을 빼면 AUPRC가 0.625에서 0.219로 떨어집니다.
   - val로 고른 하이브리드 가중치도 대부분 거리 점수 쪽 최댓값이었습니다.
2. **대조 손실은 강할수록 좋았습니다** (E3).
   - λ=10이면 AUPRC 0.729로, LightGBM(0.751)에 근접합니다.
   - 단, test 결과로 고른 값이라 성능 주장에는 쓰지 않습니다. val 기준 선택이 후속 과제입니다.
3. **이 데이터(PCA 특성)에서는 사기와 정상이 거의 선형으로 갈립니다.** 그래서 로지스틱 회귀가 미래 사기와 처음 보는 유형 모두에서 가장 강합니다.

## 1. 아이디어

- 정상 거래만 복원하도록 학습한 VAE는 일부 사기도 잘 복원해 버립니다(**복원 누출**).
- 그래서 과거 사기 라벨로 잠재공간의 정상 분포를 중심 쪽으로 모아 둡니다.
- 그러면 복원 오차가 놓친 사기를 **정상 분포와의 거리**로 잡을 수 있습니다.

```
score(x) = z_recon(x) + w · z_dist(x)
  z_recon : 복원 오차 (val 정상 기준 표준화)
  z_dist  : 잠재 평균 μ의 Mahalanobis 거리 (train 정상, Ledoit-Wolf 공분산; val 정상 기준 표준화)
  w       : val AUPRC로 선택
```

| # | 가설 | 실험 스크립트 |
| --- | --- | --- |
| H1 | 정상만 학습한 VAE는 일부 사기를 정상만큼 잘 복원하고, 용량이 클수록 심해진다 | [e1_recon_leak.py](experiments/e1_recon_leak.py) |
| H2 | 복원이 놓친 사기의 상당수는 잠재공간에서 정상 분포 밖에 있다 | [e2_complementarity.py](experiments/e2_complementarity.py) |
| H3 | 두 점수를 합치면 각각보다 낫다 | [e3_ablation.py](experiments/e3_ablation.py) |
| **H4** | **학습 때 보지 못한 사기를 LightGBM보다 잘 잡는다 (핵심)** | [e4_unseen_fraud.py](experiments/e4_unseen_fraud.py) (미래 사기), [e5_unseen_type.py](experiments/e5_unseen_type.py) (처음 보는 유형) |

## 2. 방법

**손실** ([src/models/losses.py](src/models/losses.py)). N은 배치의 정상 거래, F는 배치의 라벨 있는 사기입니다.

$$
\mathcal{L} = \frac{1}{|N|}\sum_{i \in N} \lVert x_i - \hat{x}_i \rVert_1 + \beta\,\mathrm{KL}_N
+ \lambda \Big[\frac{1}{|N|}\sum_{i \in N} \lVert \mu_i - c \rVert^2 + \frac{1}{|F|}\sum_{j \in F} \max(0,\ m - \lVert \mu_j - c \rVert)^2\Big]
$$

- 사기는 복원 손실과 KL에 넣지 않습니다. 정상 영역의 경계를 정하는 데만 씁니다.
- margin 밖에 있는 사기는 손실이 0입니다. 그래서 같은 사기가 반복돼도 외우지 않습니다.

**학습 순서** ([src/train.py](src/train.py))

1. **웜업** 5에폭: 정상 거래로 복원과 KL만 학습합니다. 이 모델이 E1의 측정 대상이자 E4의 "VAE 복원 오차만" 베이스라인입니다.
2. **중심과 margin 고정**: 중심 c는 train 정상 μ의 평균입니다. margin m은 1.5 × (train 정상의 ‖μ − c‖ 99백분위)입니다.
3. **본 학습** 최대 30에폭: 중심 기반 대조 손실을 더합니다. 배치마다 정상 256건과 train 사기 8건을 섞습니다. 매 에폭 val에서 w를 다시 고르고, 하이브리드 점수의 val AUPRC로 조기 종료합니다(patience 5).
4. **점수 기준**: 잠재 가우시안은 train 정상으로, 표준화는 val 정상으로 맞춥니다.

**모델**: 기본은 MLP VAE입니다(29 → 64 → 32 → 잠재 8). Transformer 인코더는 E3에서 비교합니다.

## 3. 데이터와 시간순 분할

- 데이터: OpenML 신용카드 사기(id 42175). 거래 284,807건 중 사기 492건(약 48시간 분량)입니다.
- 피처: V1~V28과 log1p(Amount)이고, fold마다 train 구간으로만 표준화합니다. `Time`은 분할과 시간당 알림 계산에만 씁니다.
- 롤링 원점 평가: `Time` 순서 기준으로 3개 fold를 만들고, fold마다 모델을 처음부터 다시 학습합니다.

| fold | train (사기) | val (사기) | test (사기) | test 구간 |
| --- | --- | --- | --- | --- |
| fold1 | 0~40%: 113,923 (241) | 40~50%: 28,481 (28) | 50~65%: 42,722 (99) | 23.5~35.1시간 |
| fold2 | 0~55%: 156,644 (350) | 55~65%: 28,482 (18) | 65~80%: 42,720 (49) | 35.1~40.3시간 |
| fold3 | 0~70%: 199,368 (384) | 70~80%: 28,478 (33) | 80~100%: 56,961 (75) | 40.3~48.0시간 |

val 사기가 18~33건뿐이라, val로 고르는 값(w, 조기 종료, 베이스라인 하이퍼파라미터)에는 잡음이 큽니다.

## 4. "보지 못한 사기"의 정의

| 정의 | 어떻게 만드나 | 실험 | 역할 |
| --- | --- | --- | --- |
| 미래 사기 | 시간순 분할의 test 구간 사기 전체 | E4 | 주 평가 |
| 처음 보는 사기 유형 | fold마다 train 사기를 k-means로 6개 유형으로 나누고, 한 유형을 train과 val에서 통째로 뺀 뒤, test에서 그 유형의 사기를 평가 | E5 | H4의 핵심 근거 |
| 유사도 분할 | test 사기를 가장 가까운 train 사기까지의 거리로 익숙한/처음 보는 사기로 나눔 ([src/novelty.py](src/novelty.py)) | E4 보조, E1~E3 | 보조 분석 |

**E5를 추가한 이유.** 처음에는 계획서대로 유사도 분할을 주 평가로 쓰려 했습니다. 그런데 사기는 같은 카드에 대한 연속 거래처럼 묶음으로 일어납니다. train 사기의 64~67%는 가장 가까운 다른 사기가 1시간 안에 있습니다. 이 묶음을 빼고 기준선을 다시 잡으면, 90백분위 기준 처음 보는 사기는 fold별 11 / 0 / 0건뿐입니다. 이 48시간 데이터에서 미래 사기는 대부분 과거 사기와 비슷하다는 뜻입니다. 그래서 미래 사기 전체를 주 평가로 하고, 처음 보는 사기는 사기 유형을 라벨에서 빼는 방식(E5)으로 직접 만들어 평가합니다.

**유사도 분할 설정** (`configs/default.yaml`의 `novelty`)
- 기준 분포는 1시간 안의 train 사기를 빼고 계산합니다(`nn1_x1h`).
- 75백분위를 넘으면 처음 보는 사기로 봅니다. fold별 24 / 2 / 9건입니다.
- 묶음을 빼지 않은 정의, 90/95백분위, k-최근접 평균 거리도 민감도 표에 함께 나옵니다.

**E5 유형 구성**
- 유형 6개 기준으로, test 사기가 5건 이상이면서 test 사기 전체는 아닌 (fold, 유형) 조합이 8개 나옵니다. fold1에 4개, fold2와 fold3에 2개씩입니다.
- 조합마다 빠진 유형의 test 사기는 16~48건입니다.
- 군집에는 train 사기만 쓰고, val과 test 사기는 가장 가까운 군집 중심으로 배정합니다.

## 5. 베이스라인 ([src/models/baselines.py](src/models/baselines.py))

모든 하이퍼파라미터는 val AUPRC로만 고릅니다. 점수는 모두 "클수록 이상"으로 맞췄습니다.

| 그룹 | 모델 | 사기 라벨 | 구현 |
| --- | --- | --- | --- |
| 비지도 | Isolation Forest | 안 씀 | train 정상으로 학습, 트리 200개 |
| 비지도 | ECOD (`pyod`) | 안 씀 | train 정상으로 학습, 하이퍼파라미터 없음 |
| 비지도 | VAE 복원 오차만 | 안 씀 | 우리 모델의 웜업 단계 |
| 준지도 | Deep SAD (Ruff et al., 2020) | 씀 | 바이어스 없는 같은 크기 MLP, AE 사전학습 후 중심 고정; 배치 구성, 에폭, 조기 종료는 우리 모델과 같음 |
| 지도 | 로지스틱 회귀 | 씀 | `class_weight='balanced'`, C ∈ {0.01, 0.1, 1, 10} |
| 지도 | LightGBM | 씀 | num_leaves × min_child_samples 격자, 트리 수는 val 조기 종료; 확률 대신 raw score 사용 |
| 조합 | LightGBM + 우리 점수 2개 | 씀 | z_recon과 z_dist를 피처로 추가 |

조합 모델에는 알려진 약점이 있습니다. 우리 모델은 train 사기로 학습하므로, train 사기에서 나온 우리 점수는 test에서보다 낙관적으로 나옵니다. 그래서 LightGBM이 이 두 피처를 실제보다 많이 믿게 될 수 있습니다. 해석할 때 이 점을 감안해야 합니다.

## 6. 실험과 출력

모든 스크립트는 `results/<실험>/<날짜-시각>/`에 새 폴더를 만들고, 기존 결과를 덮어쓰지 않습니다. 각 폴더에는 다음 파일이 공통으로 들어갑니다.
- `config.yaml`: 실행에 쓴 설정
- `fold_summary.csv`: fold별 거래 수와 사기 수
- `novelty_counts.csv`: 신규성 정의별 처음 보는 사기 수
- `summary.md`: 결과표

| 실험 | 하는 일 | 주요 출력 |
| --- | --- | --- |
| E1 | 잠재 차원 {4, 8, 16, 32} × 은닉층 {64-32, 256-128} × 에폭 {5, 10, 20}마다 웜업 VAE를 학습. 누출 비율 = 복원 오차가 val 정상 95백분위보다 낮은 test 사기의 비율 | `table_leak.csv`, `fig_recon_leak.png` |
| E2 | val 임계값(점수별 F1 최대)으로 test 사기를 4개 영역으로 나눔. P(거리로 잡힘 \| 복원이 놓침)과 P(거리로 잡힘 \| 정상)을 비교. 알림 유형 분류, 상관계수 | `summary.md`, `fig_scatter_*.png` |
| E3 | 전체 모델, 대조 손실 제거, margin ×0.5/×2, λ 0.01/1/10, Transformer 인코더. 각각 복원만, 거리만, 하이브리드 점수로 평가 | `table_ablation.csv`, `fig_collapse_monitor.png` |
| E4 | 8개 모델을 같은 fold와 시드로 학습하고 test 사기 전체로 평가: AUPRC, AUROC, 시간당 Recall@K, 짝지은 비교. 보조: 유사도 분할별 결과, 유사도 구간별 곡선, 시간 거리별 결과, 신규성 정의별 민감도 | `table_main.csv`, `table_paired.csv`, `fig_novelty_curve.png`, `runs/*.npz` |
| E5 | (fold, 빠진 유형) 8개 × 시드 3개마다 8개 모델을 다시 학습. 빠진 유형과 나머지 유형의 AUPRC와 Recall@K, 성능 하락 폭, 빠진 유형에서의 짝지은 비교, 유형별 표 | `table_main.csv`, `table_per_type.csv`, `fig_familiar_vs_novel.png`, `runs/*.npz` |

지표 정의 ([src/metrics.py](src/metrics.py))
- **Recall@K**: test 구간의 매 시간마다 점수 상위 K건을 알림으로 냈을 때, 해당 집합의 사기 중 알림에 들어간 비율입니다. 익숙한 사기와 처음 보는 사기는 같은 알림 한도를 나눠 씁니다.
- **집합별 AUPRC**: 정상 거래 전체와 해당 집합의 사기만 남겨 계산합니다.
- **신뢰구간**: 평균 ± 95% 신뢰구간이며, run(fold × 시드) 단위 부트스트랩으로 구합니다. run이 1개면 구간 폭은 0입니다.
- **짝지은 비교**
  - 처음 보는 사기 Recall@K: 모든 run의 같은 사기를 합쳐 부트스트랩합니다.
  - AUPRC: 같은 run끼리의 차이로 부트스트랩합니다.
  - 사기가 시간 묶음으로 발생하므로, 사기 단위 부트스트랩의 신뢰구간은 실제보다 좁게 나올 수 있습니다.

## 7. 실행 방법

### 로컬 (동작 확인용, CPU, 각 1분 이내)

```bash
pip install -r requirements.txt
python experiments/e4_unseen_fraud.py --quick
python experiments/e1_recon_leak.py --quick
python experiments/e2_complementarity.py --quick
python experiments/e3_ablation.py --quick
python experiments/e5_unseen_type.py --quick
```

`--quick`은 1 fold, 시드 1개, train 정상 20,000건, 에폭 1+2로 돌리는 축소 실행이라 결과 수치에는 의미가 없습니다.

### Colab (전체 실험, GPU, 약 1.5~2시간)

1. 런타임 유형을 GPU로 바꿉니다. MLP 모델은 CPU로도 충분히 빠르지만, E3의 Transformer 변형은 GPU가 있어야 빨리 끝납니다.
2. 결과가 세션 종료로 사라지지 않도록 Google Drive를 연결하고, 결과를 Drive에 저장합니다.

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone -b v2-redesign https://github.com/wotjrzm/Anomaly_Detection.git
%cd /content/Anomaly_Detection
!pip install -q -r requirements.txt
OUT = "/content/drive/MyDrive/anomaly_results"
!bash scripts/run_all.sh /content/quick_check --quick     # 2~3분: 전체 흐름 확인
!bash scripts/run_all.sh {OUT}                            # 본 실험
```

`scripts/run_all.sh`는 두 줄기를 병렬로 돌립니다. 진행 상황은 `{OUT}/logs/stream_a.log`와 `stream_b.log`에 기록됩니다.

| 줄기 | 순서 | 시드 |
|---|---|---|
| A | E4 → E2 (E4 점수 재사용) → E5 | E4 5개, E5 3개 |
| B | E3 → E1 | 3개 |

세션이 끊긴 경우 (노트북을 닫은 경우 포함): Colab은 새 런타임으로 시작하므로 위 셀을 처음부터 다시 실행하되, quick 확인은 건너뛰고 본 실험 명령(`run_all.sh {OUT}`)을 그대로 다시 실행합니다. 결과는 Drive에 남아 있으므로 스크립트가 알아서 이어 갑니다.

- 끝난 실험(`summary.md`가 있는 폴더)은 건너뜁니다.
- E4와 E5는 끊긴 폴더에서 이어서, 끝난 fold와 시드는 건너뜁니다.
- E1, E2, E3은 새 폴더에서 처음부터 다시 돌립니다.
- 마지막에 실험별로 `done` 또는 `MISSING`이 출력됩니다.

- 범위를 줄이는 옵션도 있습니다.
  - `--folds`, `--seeds`: 돌릴 fold와 시드를 고릅니다.
  - E3 `--variants`: 일부 변형만 돌립니다.
  - E5 `--skip-models`: 일부 비교 모델을 뺍니다.
- E4와 E5는 `--analyze <폴더>`로 분석만 다시 할 수 있습니다.

## 8. 폴더 구조

```
configs/default.yaml        모든 설정 (seeds, folds, 모델, 손실 가중치, 신규성 기준, --quick 설정)
src/data.py                 데이터 로드, 롤링 원점 시간 분할, train 구간 전용 스케일링
src/novelty.py              유사도 분할 (보조 분석): leave-one-out 최근접 거리 + 시간 묶음 보정
src/fraud_types.py          E5 사기 유형 (train 사기 k-means)
src/models/vae.py           MLP VAE (+ Transformer 인코더 옵션)
src/models/losses.py        정상 전용 복원/KL, 중심 기반 대조 손실
src/models/baselines.py     Isolation Forest, ECOD, Deep SAD, 로지스틱 회귀, LightGBM (+ 조합)
src/train.py                웜업 → 중심/margin → 본 학습 → 점수 기준
src/scoring.py              Ledoit-Wolf Mahalanobis, 표준화, 하이브리드 가중치 선택
src/metrics.py              집합별 AUPRC, 시간당 Recall@K, 부트스트랩
experiments/e1~e5_*.py      실험 스크립트 (common.py: 공통 설정/CLI, report.py: E4/E5 공통 표)
scripts/run_all.sh          전체 실험 일괄 실행 (두 줄기 병렬, Colab용)
reports/final_report.md     최종 보고서 틀
legacy/                     v1 코드, 결과, README
```

## 9. 계획서와 다르게 구현했거나 계획서에 없던 결정

| 항목 | 구현 | 이유 |
| --- | --- | --- |
| 주 평가 | 유사도 분할 → 미래 사기 전체(E4) + 사기 유형 제외(E5) | 4절. PROJECT_PLAN.md도 같이 고침 |
| 유사도 분할 기준 | 1시간 묶음 보정, 75백분위 | 묶음 때문에 기준선이 과소 추정됨. 90백분위에서는 처음 보는 사기가 거의 없음 |
| 하이브리드 w 후보 | {0, 0.25, …, 32}, 0이면 복원 오차만 | 축소 실행에서 큰 w가 자주 선택됨 |
| E2 임계값 | 점수별 val F1 최대 지점 | 계획서의 "val 임계값"을 구체화 |
| E1 누출 기준 | val 정상의 복원 오차 95백분위 | test 정보를 기준에 쓰지 않기 위해 |
| 짝지은 비교 | 6절의 방식 (사기 단위, run 단위) | 표본별 AUPRC 부트스트랩은 run이 15개면 너무 느림 |
| KL 가중치 β | 0.1 (복원 오차와 KL 모두 차원 합) | 계획서에 값이 없음 |
| E4 결과 저장 | run별 점수를 `npz`로 저장하고, `--resume`과 `--analyze` 지원 | Colab 세션이 끊겨도 이어서 돌릴 수 있게 |
