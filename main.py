import torch
import os
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from dataset import get_dataloaders
from model import TransformerVAE, LossFunction
from scoring import (
    fit_normal_distribution, compute_scores, ranking_metrics,
    best_f1_threshold, threshold_metrics,
)

# ==========================================
# 1. Configuration
# ==========================================
CONFIG = {
    'PROJECT_NAME': 'Credit_Fraud_Hybrid_Score',
    'SEED': 42,
    'EPOCHS': 10,
    'PATIENCE': 3,              # Val AUPRC가 개선되지 않으면 조기 종료
    'BATCH_SIZE': 64,
    'EVAL_BATCH_SIZE': 1024,
    'LR': 1e-4,
    'LATENT_DIM': 16,
    'CONTRASTIVE_WEIGHT': 0.1,
    'VAL_SIZE': 0.2,            # 전체 대비 비율
    'TEST_SIZE': 0.2,           # 전체 대비 비율
    'CHECKPOINT': 'model/best_model.pth',
    'DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu'
}

# ==========================================
# 2. Helper Functions
# ==========================================
def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0

    pbar = tqdm(dataloader, desc="Training")
    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        recon_x, mu, logvar, z = model(x)
        loss, r_loss, k_loss, c_loss = criterion(recon_x, x, mu, logvar, z, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'Recon': r_loss.item(), 'CL': c_loss.item()})

    return total_loss / len(dataloader)

def print_threshold_metrics(name, m):
    tn, fp, fn, tp = m['confusion_matrix'].ravel()
    print(f"  {name}: Precision {m['precision']:.4f} | Recall {m['recall']:.4f} | F1 {m['f1']:.4f}"
          f"  (TP {tp}, FP {fp}, FN {fn}, TN {tn})")

# ==========================================
# 3. Main Execution
# ==========================================
if __name__ == "__main__":
    device = CONFIG['DEVICE']
    print(f"Project: {CONFIG['PROJECT_NAME']} | Device: {device}")
    seed_everything(CONFIG['SEED'])

    # 1. Data Load
    loaders, input_dim = get_dataloaders(CONFIG)

    # 2. Model Init
    model = TransformerVAE(input_dim=input_dim, latent_dim=CONFIG['LATENT_DIM']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['LR'])
    criterion = LossFunction(contrastive_weight=CONFIG['CONTRASTIVE_WEIGHT'])
    os.makedirs(os.path.dirname(CONFIG['CHECKPOINT']), exist_ok=True)

    # 3. Training Loop (Val AUPRC 기준 모델 선택 + Early Stopping)
    print("\nStarting Training...")
    best_val_auprc, best_epoch, bad_epochs = -1.0, 0, 0
    for epoch in range(1, CONFIG['EPOCHS'] + 1):
        avg_loss = train(model, loaders['train'], optimizer, criterion, device)

        # 정상 분포는 Train 정상 데이터로만 추정
        center, cov_inv = fit_normal_distribution(model, loaders['train_normal'], device)
        val_scores, val_labels = compute_scores(model, loaders['val'], center, cov_inv, device)
        val = ranking_metrics(val_labels, val_scores)
        print(f"Epoch [{epoch}/{CONFIG['EPOCHS']}] Loss: {avg_loss:.4f} | "
              f"Val AUROC: {val['auroc']:.4f} | Val AUPRC: {val['auprc']:.4f}")

        if val['auprc'] > best_val_auprc:
            best_val_auprc, best_epoch, bad_epochs = val['auprc'], epoch, 0
            torch.save({
                'model_state': model.state_dict(),
                'config': {k: v for k, v in CONFIG.items() if k != 'DEVICE'},
                'input_dim': input_dim,
                'center': center,
                'cov_inv': cov_inv,
                'epoch': epoch,
                'val_auprc': val['auprc'],
            }, CONFIG['CHECKPOINT'])
            print(f"  -> Best model saved (epoch {epoch})")
        else:
            bad_epochs += 1
            if bad_epochs >= CONFIG['PATIENCE']:
                print(f"Early stopping: {CONFIG['PATIENCE']} epoch 동안 Val AUPRC 개선 없음")
                break

    # 4. Best Model 로드
    ckpt = torch.load(CONFIG['CHECKPOINT'], map_location=device)
    model.load_state_dict(ckpt['model_state'])
    center, cov_inv = ckpt['center'], ckpt['cov_inv']
    print(f"\nBest epoch: {best_epoch} (Val AUPRC {best_val_auprc:.4f})")

    # 5. 임계값은 Val에서 결정
    val_scores, val_labels = compute_scores(model, loaders['val'], center, cov_inv, device)
    threshold, val_f1 = best_f1_threshold(val_labels, val_scores)
    ckpt['threshold'] = threshold
    torch.save(ckpt, CONFIG['CHECKPOINT'])
    print(f"Threshold (Val Best F1 {val_f1:.4f}): {threshold:.4f}")

    # 6. Test 최종 평가 (Test는 어떤 결정에도 사용하지 않음)
    test_scores, test_labels = compute_scores(model, loaders['test'], center, cov_inv, device)
    test = ranking_metrics(test_labels, test_scores)
    test_at_thr = threshold_metrics(test_labels, test_scores, threshold)
    _, oracle_f1 = best_f1_threshold(test_labels, test_scores)

    print("\n[Final Test Result (Hybrid Score)]")
    print(f"  AUROC : {test['auroc']:.4f}")
    print(f"  AUPRC : {test['auprc']:.4f}")
    print_threshold_metrics("@Val threshold", test_at_thr)
    print(f"  (참고용) Test에서 직접 고른 최적 F1: {oracle_f1:.4f}  <- 보고용 수치로 사용하지 말 것")
