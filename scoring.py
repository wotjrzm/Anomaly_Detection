"""
하이브리드 이상 점수 계산과 평가 지표를 한 곳에서 정의합니다.
main.py / visualize.py가 같은 함수를 사용하므로 두 스크립트의 수치가 항상 일치합니다.
"""
import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix,
)

@torch.no_grad()
def fit_normal_distribution(model, normal_loader, device):
    """
    Train 정상 데이터의 잠재 벡터(mu) 평균과 공분산 역행렬을 계산합니다.
    normal_loader에는 Train 정상 데이터만 있어야 합니다 (Val/Test 사용 금지).
    """
    model.eval()
    mus = []
    for x, _ in normal_loader:
        mu, _ = model.encode(x.to(device))
        mus.append(mu.double().cpu())
    mus = torch.cat(mus, dim=0)

    center = mus.mean(dim=0)
    cov = torch.cov(mus.T)
    cov_inv = torch.linalg.pinv(cov, hermitian=True)
    return center.float(), cov_inv.float()

@torch.no_grad()
def compute_scores(model, loader, center, cov_inv, device):
    """
    Hybrid Score = Reconstruction Error(L1) + Mahalanobis Distance
    평가 시에는 샘플링 없이 mu로 복원하여 점수가 결정적(deterministic)이 되게 합니다.
    """
    model.eval()
    center = center.to(device)
    cov_inv = cov_inv.to(device)
    all_scores, all_labels = [], []

    for x, y in loader:
        x = x.to(device)
        mu, _ = model.encode(x)
        recon_x = model.decode(mu)
        recon_score = torch.mean(torch.abs(x - recon_x), dim=1)

        diff = mu - center
        mahal_sq = torch.sum((diff @ cov_inv) * diff, dim=1).clamp_min(0)
        latent_dist = torch.sqrt(mahal_sq)

        all_scores.append((recon_score + latent_dist).cpu().numpy())
        all_labels.append(y.numpy())

    return np.concatenate(all_scores), np.concatenate(all_labels).astype(int)

def ranking_metrics(labels, scores):
    """임계값과 무관한 지표 (AUPRC는 average_precision_score로 통일)"""
    return {
        'auroc': roc_auc_score(labels, scores),
        'auprc': average_precision_score(labels, scores),
    }

def best_f1_threshold(labels, scores):
    """F1을 최대화하는 임계값. 반드시 Val 데이터로만 호출해야 합니다."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # 마지막 (precision=1, recall=0) 지점에는 대응하는 threshold가 없음
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    idx = int(np.argmax(f1))
    return float(thresholds[idx]), float(f1[idx])

def threshold_metrics(labels, scores, threshold):
    """주어진 임계값에서의 분류 지표"""
    preds = (scores >= threshold).astype(int)
    return {
        'precision': precision_score(labels, preds, zero_division=0),
        'recall': recall_score(labels, preds, zero_division=0),
        'f1': f1_score(labels, preds, zero_division=0),
        'confusion_matrix': confusion_matrix(labels, preds, labels=[0, 1]),
    }
