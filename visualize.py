import torch
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve
from dataset import get_splits, make_eval_loader
from model import TransformerVAE
from scoring import compute_scores, ranking_metrics, threshold_metrics

# ==========================================
# 1. Configuration
# ==========================================
CHECKPOINT = 'model/best_model.pth'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_checkpoint():
    """
    main.py가 저장한 checkpoint에서 모델, 학습 설정,
    Train 정상 분포(center, cov_inv), Val에서 정한 임계값을 불러옵니다.
    """
    print(f"Loading checkpoint on {DEVICE}...")
    if not os.path.exists(CHECKPOINT):
        sys.exit(f"'{CHECKPOINT}'가 없습니다. 먼저 python main.py 로 학습하세요.")

    ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
    if not isinstance(ckpt, dict) or 'model_state' not in ckpt or 'threshold' not in ckpt:
        sys.exit("이전 형식의 checkpoint입니다. 수정된 main.py로 다시 학습하세요.")

    model = TransformerVAE(input_dim=ckpt['input_dim'], latent_dim=ckpt['config']['LATENT_DIM']).to(DEVICE)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"Best model 로드 성공 (epoch {ckpt['epoch']}, Val AUPRC {ckpt['val_auprc']:.4f})")
    return model, ckpt

# ==========================================
# 시각화 함수
# ==========================================
def plot_performance_metrics(scores, labels, threshold):
    """
    Test 성능 그래프 3종. 임계값은 Val에서 결정된 값을 사용합니다.
    """
    print("\n[Vis] 성과 분석 그래프 생성 중...")
    ranking = ranking_metrics(labels, scores)
    at_thr = threshold_metrics(labels, scores, threshold)

    plt.figure(figsize=(18, 5))

    # --- 1. Score Distribution (Separability) ---
    plt.subplot(1, 3, 1)
    bins = np.histogram_bin_edges(scores, bins=50)
    sns.histplot(x=scores[labels == 0], bins=bins, kde=True, stat='density', color='blue', label='Normal')
    sns.histplot(x=scores[labels == 1], bins=bins, kde=True, stat='density', color='red', label='Fraud')
    plt.axvline(threshold, color='black', linestyle='--', label='Threshold (Val)')
    plt.title('Anomaly Score Distribution (Test)', fontsize=14)
    plt.xlabel('Hybrid Score (Recon + Mahalanobis)')
    plt.legend()
    plt.grid(alpha=0.3)

    # --- 2. PR Curve & Operating Point ---
    precision, recall, _ = precision_recall_curve(labels, scores)

    plt.subplot(1, 3, 2)
    plt.plot(recall, precision, marker='.', label=f"AUPRC (AP) = {ranking['auprc']:.4f}", color='darkorange')
    plt.scatter(at_thr['recall'], at_thr['precision'], marker='o', c='black', s=100,
                label=f"Val threshold (F1 {at_thr['f1']:.4f})", zorder=10)
    plt.title('Precision-Recall Curve (Test)', fontsize=14)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.grid(alpha=0.3)

    # --- 3. Confusion Matrix (at Val threshold) ---
    plt.subplot(1, 3, 3)
    sns.heatmap(at_thr['confusion_matrix'], annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 14})
    plt.title(f'Confusion Matrix (Val Thresh={threshold:.3f})', fontsize=14)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks([0.5, 1.5], ['Normal', 'Fraud'])
    plt.yticks([0.5, 1.5], ['Normal', 'Fraud'])

    plt.tight_layout()
    os.makedirs('image', exist_ok=True)
    save_path = "image/vis_performance_metrics.png"
    plt.savefig(save_path)
    print(f"✅ 저장 완료: {save_path}")
    print(f"Test AUROC {ranking['auroc']:.4f} | AUPRC {ranking['auprc']:.4f} | "
          f"F1@Val-thr {at_thr['f1']:.4f}")

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    # 1. 모델 + Train 정상 분포 + Val 임계값 로드
    model, ckpt = load_checkpoint()

    # 2. 학습 때와 같은 설정으로 Test 분할 재현
    splits = get_splits(ckpt['config'])
    test_loader = make_eval_loader(splits['X_test'], splits['y_test'], ckpt['config'].get('EVAL_BATCH_SIZE', 1024))

    # 3. Test 점수 계산 (정상 분포는 checkpoint의 Train 기준 값 사용)
    scores, labels = compute_scores(model, test_loader, ckpt['center'], ckpt['cov_inv'], DEVICE)

    # 4. 핵심 그래프 3종 (분포, PR Curve, 혼동행렬)
    plot_performance_metrics(scores, labels, ckpt['threshold'])
