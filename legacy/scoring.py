"""
이상 점수 계산과 평가 지표를 한 곳에서 정의합니다.
main.py / visualize.py / baselines.py가 같은 함수를 사용하므로 수치가 항상 일치합니다.
"""
import json
import os
import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix,
)

SCORE_TYPES = ('recon', 'mahal', 'hybrid')

# ==========================================
# 1. 모델 출력 수집
# ==========================================
@torch.no_grad()
def collect_outputs(model, loader, device):
    """
    각 샘플의 잠재 벡터 mu와 복원 오차(L1)를 모읍니다.
    평가 시에는 샘플링 없이 mu로 복원하여 점수가 결정적(deterministic)이 되게 합니다.
    """
    model.eval()
    mus, recons, labels = [], [], []
    for x, y in loader:
        x = x.to(device)
        mu, _ = model.encode(x)
        recon_x = model.decode(mu)
        mus.append(mu.double().cpu().numpy())
        recons.append(torch.mean(torch.abs(x - recon_x), dim=1).double().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(mus), np.concatenate(recons), np.concatenate(labels).astype(int)

def mahalanobis(mus, center, cov_inv):
    diff = mus - center
    return np.sqrt(np.clip(np.sum((diff @ cov_inv) * diff, axis=1), 0, None))

# ==========================================
# 2. 정상 분포 추정 (Train 정상 데이터 전용)
# ==========================================
def fit_score_stats(model, normal_loader, device):
    """
    Train 정상 데이터로 다음을 추정합니다 (Val/Test는 절대 사용하지 않음).
    - 잠재 공간 중심과 공분산 역행렬 (마할라노비스 거리용)
    - 복원 오차와 마할라노비스 거리 각각의 평균/표준편차 (z-score 정규화용)
    """
    mus, recon, _ = collect_outputs(model, normal_loader, device)
    center = mus.mean(axis=0)
    cov_inv = np.linalg.pinv(np.cov(mus, rowvar=False), hermitian=True)
    mahal = mahalanobis(mus, center, cov_inv)
    return {
        'center': center, 'cov_inv': cov_inv,
        'recon_mean': float(recon.mean()), 'recon_std': float(max(recon.std(), 1e-12)),
        'mahal_mean': float(mahal.mean()), 'mahal_std': float(max(mahal.std(), 1e-12)),
    }

def pack_stats(stats):
    """checkpoint 저장용: numpy 배열을 tensor로 (torch.load의 weights_only 기본값과 호환)"""
    return {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in stats.items()}

def unpack_stats(stats):
    # checkpoint를 map_location='cuda'로 불러오면 텐서가 GPU에 있으므로 CPU로 옮긴 뒤 변환
    return {k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in stats.items()}

def compute_scores(model, loader, stats, device, recon_weight=None):
    """
    Returns:
        scores (dict): 'recon', 'mahal' (그리고 recon_weight가 주어지면 'hybrid') -> (N,) 배열
            두 점수는 크기(scale)가 크게 달라 그대로 더하면 한쪽이 무시되므로,
            Train 정상 기준 z-score로 정규화합니다.
        labels (N,)
    """
    mus, recon, labels = collect_outputs(model, loader, device)
    mahal = mahalanobis(mus, stats['center'], stats['cov_inv'])
    scores = {
        'recon': (recon - stats['recon_mean']) / stats['recon_std'],
        'mahal': (mahal - stats['mahal_mean']) / stats['mahal_std'],
    }
    if recon_weight is not None:
        scores['hybrid'] = hybrid_score(scores, recon_weight)
    return scores, labels

def hybrid_score(scores, recon_weight):
    """hybrid = recon_weight x z(복원 오차) + z(마할라노비스)"""
    return recon_weight * scores['recon'] + scores['mahal']

def select_recon_weight(val_scores, val_labels, candidates):
    """
    복원 오차 가중치를 Val AUPRC가 가장 높은 후보로 고릅니다 (Val 전용).
    Returns: (best_weight, {weight: val_auprc})
    """
    auprcs = {float(w): float(average_precision_score(val_labels, hybrid_score(val_scores, w)))
              for w in candidates}
    best = max(auprcs, key=auprcs.get)
    return best, auprcs

# ==========================================
# 3. 평가 지표
# ==========================================
def ranking_metrics(labels, scores):
    """임계값과 무관한 지표 (AUPRC = average_precision_score)"""
    return {
        'auroc': float(roc_auc_score(labels, scores)),
        'auprc': float(average_precision_score(labels, scores)),
    }

def best_f1_threshold(labels, scores):
    """F1을 최대화하는 임계값. 반드시 Val 데이터로만 호출해야 합니다."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # 마지막 (precision=1, recall=0) 지점에는 대응하는 threshold가 없음
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    idx = int(np.argmax(f1))
    return float(thresholds[idx]), float(f1[idx])

def threshold_metrics(labels, scores, threshold):
    preds = (scores >= threshold).astype(int)
    return {
        'precision': float(precision_score(labels, preds, zero_division=0)),
        'recall': float(recall_score(labels, preds, zero_division=0)),
        'f1': float(f1_score(labels, preds, zero_division=0)),
        'confusion_matrix': confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
    }

def evaluate(val_labels, val_scores, test_labels, test_scores):
    """
    모든 모델에 같은 절차를 적용합니다:
    Val에서 임계값 결정 -> Test에서 AUROC/AUPRC와 해당 임계값의 Precision/Recall/F1 보고.
    """
    threshold, val_f1 = best_f1_threshold(val_labels, val_scores)
    return {
        'val_auprc': ranking_metrics(val_labels, val_scores)['auprc'],
        'val_f1': val_f1,
        'threshold': threshold,
        'test': {**ranking_metrics(test_labels, test_scores),
                 **threshold_metrics(test_labels, test_scores, threshold)},
    }

# ==========================================
# 4. 결과 출력/저장
# ==========================================
def print_results_table(results):
    print(f"\n{'Model':<22s} {'AUROC':>7s} {'AUPRC':>7s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s}   (Test, threshold from Val)")
    print("-" * 64)
    for name, r in results.items():
        t = r['test']
        print(f"{name:<22s} {t['auroc']:7.4f} {t['auprc']:7.4f} {t['precision']:7.4f} {t['recall']:7.4f} {t['f1']:7.4f}")

def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
    print(f"Results saved: {path}")
