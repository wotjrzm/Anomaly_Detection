"""
학습된 모델의 Test 성능을 시각화합니다.

    python visualize.py                                   # model/best_model.pth
    python visualize.py --checkpoint model/quick_model.pth

결과:
    image/vis_performance_metrics.png  점수 분포, PR 곡선, 혼동 행렬 (Hybrid 점수)
    image/vis_model_comparison.png     results/의 모든 모델 Test AUPRC·F1 비교
                                       (results/baselines.json이 있을 때)
    --quick으로 학습한 모델이면 파일명 끝에 _quick이 붙습니다.
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from config import get_device
from dataset import get_splits, make_eval_loader
from model import build_model
from scoring import compute_scores, ranking_metrics, threshold_metrics, unpack_stats

# 검증된 기본 categorical 팔레트의 1·2번 슬롯과 텍스트/그리드 색
COLOR_NORMAL = '#257de0'   # blue
COLOR_FRAUD = '#f47230'    # orange
TEXT_PRIMARY = '#191919'
TEXT_SECONDARY = '#666666'
GRID = '#e6e6e6'

plt.rcParams.update({
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT_SECONDARY, 'axes.titlecolor': TEXT_PRIMARY,
    'xtick.color': TEXT_SECONDARY, 'ytick.color': TEXT_SECONDARY,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'legend.frameon': False, 'axes.axisbelow': True,
})

def load_checkpoint(path, device):
    if not os.path.exists(path):
        sys.exit(f"'{path}'가 없습니다. 먼저 python main.py 로 학습하세요.")
    ckpt = torch.load(path, map_location=device)
    if not isinstance(ckpt, dict) or 'thresholds' not in ckpt or 'recon_weight' not in ckpt:
        sys.exit("이전 형식의 checkpoint입니다. 현재 main.py로 다시 학습하세요.")
    model = build_model(ckpt['input_dim'], ckpt['config']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"Model loaded (epoch {ckpt['epoch']}, Val Hybrid AUPRC {ckpt['val_auprc']:.4f})")
    return model, ckpt

def plot_performance_metrics(scores, labels, threshold, save_path, recon_weight):
    ranking = ranking_metrics(labels, scores)
    at_thr = threshold_metrics(labels, scores, threshold)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- 1. 점수 분포: 극단값 때문에 정상 분포가 눌리지 않도록 99.9 백분위까지 표시 ---
    ax = axes[0]
    hi = np.percentile(scores, 99.9)
    bins = np.linspace(scores.min(), hi, 60)
    ax.hist(np.clip(scores[labels == 0], None, hi), bins=bins, density=True,
            color=COLOR_NORMAL, alpha=0.6, label='Normal', edgecolor='white', linewidth=0.5)
    ax.hist(np.clip(scores[labels == 1], None, hi), bins=bins, density=True,
            color=COLOR_FRAUD, alpha=0.6, label='Fraud', edgecolor='white', linewidth=0.5)
    ax.axvline(threshold, color=TEXT_PRIMARY, linestyle='--', linewidth=1.5, label='Threshold (from Val)')
    ax.set_title('Anomaly score distribution (Test)', fontsize=13)
    ax.set_xlabel(f'Hybrid score = {recon_weight:g} x z(recon) + z(mahal)  (above 99.9th pct. clipped)')
    ax.set_ylabel('Density')
    ax.legend()

    # --- 2. PR 곡선 + Val 임계값의 동작점 ---
    ax = axes[1]
    precision, recall, _ = precision_recall_curve(labels, scores)
    ax.plot(recall, precision, color=COLOR_NORMAL, linewidth=2, label=f"AUPRC (AP) = {ranking['auprc']:.4f}")
    ax.scatter(at_thr['recall'], at_thr['precision'], s=80, color=TEXT_PRIMARY, zorder=10,
               edgecolor='white', linewidth=2, label=f"Val threshold: F1 {at_thr['f1']:.4f}")
    ax.set_title('Precision-recall curve (Test)', fontsize=13)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(loc='lower left')

    # --- 3. 혼동 행렬 (Val 임계값) ---
    ax = axes[2]
    cm = np.array(at_thr['confusion_matrix'])
    # 정답(대각선)은 연한 파랑, 오답은 연한 회색
    ax.imshow(np.eye(2), cmap=matplotlib.colors.ListedColormap(['#f0f0f0', '#cce3fd']), vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha='center', va='center', fontsize=15, color=TEXT_PRIMARY)
    ax.set_xticks([0, 1], ['Normal', 'Fraud'])
    ax.set_yticks([0, 1], ['Normal', 'Fraud'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.grid(False)
    ax.set_title(f'Confusion matrix (Val threshold = {threshold:.2f})', fontsize=13)

    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Saved: {save_path}")
    print(f"Test AUROC {ranking['auroc']:.4f} | AUPRC {ranking['auprc']:.4f} | "
          f"Precision {at_thr['precision']:.4f} | Recall {at_thr['recall']:.4f} | F1 {at_thr['f1']:.4f}")

def plot_model_comparison(result_files, save_path):
    """results/*.json의 Test AUPRC와 F1(Val 임계값)을 모델별로 비교합니다."""
    results = {}
    for path in result_files:
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                results.update(json.load(f)['results'])
    if not results:
        return

    names = list(results)
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(names) + 1.5), sharey=True)
    for ax, metric, title in [(axes[0], 'auprc', 'Test AUPRC'), (axes[1], 'f1', 'Test F1 (threshold from Val)')]:
        values = [results[n]['test'][metric] for n in names]
        y = np.arange(len(names))
        ax.barh(y, values, height=0.6, color=COLOR_NORMAL)
        for yi, v in zip(y, values):
            ax.text(v + 0.01, yi, f"{v:.3f}", va='center', fontsize=10, color=TEXT_PRIMARY)
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_title(title, fontsize=13)
        ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Saved: {save_path}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='model/best_model.pth')
    args = p.parse_args()

    device = get_device()
    model, ckpt = load_checkpoint(args.checkpoint, device)
    cfg = ckpt['config']

    # 학습 때와 같은 설정으로 Test 분할 재현 (정상 분포·임계값은 checkpoint 값 사용)
    splits = get_splits(cfg)
    test_loader = make_eval_loader(splits['X_test'], splits['y_test'], cfg['EVAL_BATCH_SIZE'])
    scores, labels = compute_scores(model, test_loader, unpack_stats(ckpt['stats']), device,
                                    recon_weight=ckpt['recon_weight'])

    # quick 실행 결과가 본 실험 그래프를 덮어쓰지 않도록 RUN_NAME을 파일명에 붙임
    suffix = '' if cfg['RUN_NAME'] == 'main' else f"_{cfg['RUN_NAME']}"
    os.makedirs('image', exist_ok=True)
    plot_performance_metrics(scores['hybrid'], labels, ckpt['thresholds']['hybrid'],
                             f'image/vis_performance_metrics{suffix}.png', ckpt['recon_weight'])
    plot_model_comparison([os.path.join(cfg['RESULTS_DIR'], 'baselines.json'),
                           os.path.join(cfg['RESULTS_DIR'], f"{cfg['RUN_NAME']}.json")],
                          f'image/vis_model_comparison{suffix}.png')

if __name__ == "__main__":
    main()
