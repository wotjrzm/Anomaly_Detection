"""
Transformer VAE 학습 + 평가.

    python main.py                 # 전체 학습 (GPU 권장)
    python main.py --quick         # 환경 점검용: Train 정상 2만 건, 1 epoch
    python main.py --epochs 20 --lr 3e-4

결과:
    model/best_model.pth   모델 가중치 + 설정 + 정상 분포 + Val 임계값
    results/main.json      설정, epoch별 기록, Recon/Mahal/Hybrid 점수별 Test 성능
"""
import argparse
import os
import torch
import torch.optim as optim
from tqdm import tqdm
from config import get_config, get_device, seed_everything
from dataset import get_dataloaders
from model import build_model, LossFunction
from scoring import (
    SCORE_TYPES, fit_score_stats, compute_scores, ranking_metrics, evaluate,
    pack_stats, unpack_stats, print_results_table, save_json,
)

def parse_args():
    p = argparse.ArgumentParser(description="Transformer VAE fraud detection")
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int, dest='BATCH_SIZE')
    p.add_argument('--lr', type=float, dest='LR')
    p.add_argument('--latent-dim', type=int, dest='LATENT_DIM')
    p.add_argument('--seed', type=int, dest='SEED')
    p.add_argument('--quick', action='store_true',
                   help="환경 점검용 빠른 실행 (Train 정상 2만 건, 1 epoch, 별도 파일로 저장)")
    args = p.parse_args()

    overrides = {k: v for k, v in vars(args).items() if k.isupper() and v is not None}
    if args.epochs is not None:
        overrides['EPOCHS'] = args.epochs
    if args.quick:
        overrides.update({'MAX_TRAIN_NORMAL': 20000, 'EPOCHS': overrides.get('EPOCHS', 1),
                          'CHECKPOINT': 'model/quick_model.pth', 'RUN_NAME': 'quick'})
    return get_config(**overrides)

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    totals = {'loss': 0.0, 'recon': 0.0, 'kld': 0.0, 'contrast': 0.0}
    pbar = tqdm(loader, desc="Training", leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        recon_x, mu, logvar = model(x)
        loss, parts = criterion(recon_x, x, mu, logvar, y)
        loss.backward()
        optimizer.step()

        totals['loss'] += loss.item()
        for k, v in parts.items():
            totals[k] += v
        pbar.set_postfix({'Recon': f"{parts['recon']:.3f}", 'CL': f"{parts['contrast']:.3f}"})
    return {k: v / len(loader) for k, v in totals.items()}

def main():
    cfg = parse_args()
    device = get_device()
    print(f"Project: {cfg['PROJECT_NAME']} | Run: {cfg['RUN_NAME']} | Device: {device}")
    seed_everything(cfg['SEED'])

    loaders, input_dim = get_dataloaders(cfg)
    model = build_model(input_dim, cfg).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg['LR'])
    criterion = LossFunction(cfg['KLD_WEIGHT'], cfg['CONTRASTIVE_WEIGHT'], cfg['MARGIN'])
    weights = dict(recon_weight=cfg['RECON_WEIGHT'], mahal_weight=cfg['MAHAL_WEIGHT'])
    os.makedirs(os.path.dirname(cfg['CHECKPOINT']) or '.', exist_ok=True)

    # ---------- Training: Val Hybrid AUPRC 기준 모델 선택 + Early Stopping ----------
    print("\nStarting Training...")
    history, best_val_auprc, best_epoch, bad_epochs = [], -1.0, 0, 0
    for epoch in range(1, cfg['EPOCHS'] + 1):
        losses = train_one_epoch(model, loaders['train'], optimizer, criterion, device)

        stats = fit_score_stats(model, loaders['train_normal'], device)  # Train 정상만 사용
        val_scores, val_labels = compute_scores(model, loaders['val'], stats, device, **weights)
        val = ranking_metrics(val_labels, val_scores['hybrid'])
        history.append({'epoch': epoch, **losses, 'val_auroc': val['auroc'], 'val_auprc': val['auprc']})
        print(f"Epoch [{epoch}/{cfg['EPOCHS']}] Loss {losses['loss']:.4f} "
              f"(Recon {losses['recon']:.4f}, KLD {losses['kld']:.4f}, CL {losses['contrast']:.4f}) | "
              f"Val AUROC {val['auroc']:.4f} | Val AUPRC {val['auprc']:.4f}")

        if val['auprc'] > best_val_auprc:
            best_val_auprc, best_epoch, bad_epochs = val['auprc'], epoch, 0
            torch.save({'model_state': model.state_dict(), 'config': cfg, 'input_dim': input_dim,
                        'stats': pack_stats(stats), 'epoch': epoch, 'val_auprc': val['auprc']},
                       cfg['CHECKPOINT'])
            print(f"  -> Best model saved (epoch {epoch})")
        else:
            bad_epochs += 1
            if bad_epochs >= cfg['PATIENCE']:
                print(f"Early stopping: {cfg['PATIENCE']} epoch 동안 Val AUPRC 개선 없음")
                break

    # ---------- Best model로 최종 평가 ----------
    ckpt = torch.load(cfg['CHECKPOINT'], map_location=device)
    model.load_state_dict(ckpt['model_state'])
    stats = unpack_stats(ckpt['stats'])
    print(f"\nBest epoch: {best_epoch} (Val Hybrid AUPRC {best_val_auprc:.4f})")

    val_scores, val_labels = compute_scores(model, loaders['val'], stats, device, **weights)
    test_scores, test_labels = compute_scores(model, loaders['test'], stats, device, **weights)

    # Ablation: 같은 모델에서 점수 종류별로 따로 평가 (임계값은 각각 Val에서 결정)
    results = {f"VAE ({name})": evaluate(val_labels, val_scores[name], test_labels, test_scores[name])
               for name in SCORE_TYPES}
    print_results_table(results)

    ckpt['thresholds'] = {name: results[f"VAE ({name})"]['threshold'] for name in SCORE_TYPES}
    torch.save(ckpt, cfg['CHECKPOINT'])

    save_json({'config': cfg, 'best_epoch': best_epoch, 'history': history, 'results': results},
              os.path.join(cfg['RESULTS_DIR'], f"{cfg['RUN_NAME']}.json"))

if __name__ == "__main__":
    main()
