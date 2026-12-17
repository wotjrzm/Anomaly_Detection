import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from fraud_data import load_fraud

# ==========================================
# 1. Dataset
# ==========================================
class FraudDataset(Dataset):
    """
    augment=True이면 사기(label=1) 샘플에만 증강을 적용합니다.
    - 마스킹: 피처의 mask_ratio 비율을 0으로 가림
    - 노이즈: 표준편차 noise_std의 가우시안 노이즈 추가
    오버샘플링으로 같은 사기 샘플이 여러 번 뽑혀도 매번 조금씩 다른 입력이 되도록 하기 위함입니다.
    """
    def __init__(self, X, y, augment=False, mask_ratio=0.0, noise_std=0.0):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.augment = augment
        self.mask_ratio = mask_ratio
        self.noise_std = noise_std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x, y = self.X[idx], self.y[idx]
        if self.augment and y == 1:
            if self.mask_ratio > 0:
                x = x * (torch.rand_like(x) >= self.mask_ratio).float()
            if self.noise_std > 0:
                x = x + torch.randn_like(x) * self.noise_std
        return x, y

# ==========================================
# 2. Train / Val / Test 분할
# ==========================================
def get_splits(config):
    """
    Train / Val / Test로 층화 분할하고, Amount 스케일러를 Train으로만 fit 하여 적용합니다.

    - Train : 학습, 스케일러 fit, 정상 분포 추정
    - Val   : 모델 선택(early stopping)과 임계값 결정
    - Test  : 최종 성능 보고 전용
    """
    seed = config['SEED']
    test_size, val_size = config['TEST_SIZE'], config['VAL_SIZE']

    df = load_fraud()
    features = df.drop(columns=['Class'])
    X = features.values.astype(np.float32)
    y = df['Class'].values.astype(int)
    amount_idx = list(features.columns).index('Amount')

    X_trval, X_test, y_trval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval, y_trval, test_size=val_size / (1 - test_size), random_state=seed, stratify=y_trval)

    # 빠른 점검용: Train 정상 샘플 수 제한 (사기 샘플은 모두 유지)
    max_normal = config.get('MAX_TRAIN_NORMAL')
    if max_normal is not None and (y_train == 0).sum() > max_normal:
        rng = np.random.default_rng(seed)
        normal_idx = rng.choice(np.where(y_train == 0)[0], max_normal, replace=False)
        keep = np.sort(np.concatenate([normal_idx, np.where(y_train == 1)[0]]))
        X_train, y_train = X_train[keep], y_train[keep]

    scaler = StandardScaler()
    X_train[:, amount_idx] = scaler.fit_transform(X_train[:, [amount_idx]]).ravel()
    X_val[:, amount_idx] = scaler.transform(X_val[:, [amount_idx]]).ravel()
    X_test[:, amount_idx] = scaler.transform(X_test[:, [amount_idx]]).ravel()

    print(f"\n[Data Split] Input Dim: {X.shape[1]}")
    for name, labels in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
        print(f"  {name:5s}: {len(labels):6d} samples, Fraud {int(labels.sum())}")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
    }

def make_eval_loader(X, y, batch_size):
    """증강 없이 순서를 유지하는 평가용 DataLoader"""
    return DataLoader(FraudDataset(X, y), batch_size=batch_size, shuffle=False)

# ==========================================
# 3. DataLoaders
# ==========================================
def get_dataloaders(config, splits=None):
    """
    Returns:
        loaders (dict):
            'train'        : 사기 오버샘플링 + 증강이 적용된 학습용 (shuffle)
            'train_normal' : 증강 없는 Train 정상 데이터 (정상 분포 추정용)
            'val', 'test'  : 증강 없는 평가용
        input_dim (int)
    """
    splits = splits or get_splits(config)
    X_train, y_train = splits['X_train'], splits['y_train']
    eval_bs = config['EVAL_BATCH_SIZE']

    X_normal = X_train[y_train == 0]
    X_fraud = X_train[y_train == 1]

    # 사기 샘플 오버샘플링 (증강은 FraudDataset에서 매번 무작위로 적용)
    n_fraud = max(len(X_fraud), int(len(X_normal) * config['FRAUD_OVERSAMPLE_RATIO']))
    rng = np.random.default_rng(config['SEED'])
    X_fraud_over = X_fraud[rng.choice(len(X_fraud), n_fraud, replace=True)]

    X_final = np.concatenate([X_normal, X_fraud_over], axis=0)
    y_final = np.concatenate([np.zeros(len(X_normal)), np.ones(n_fraud)], axis=0)
    print(f"Oversampled Train -> Normal: {len(X_normal)}, Fraud: {n_fraud} "
          f"(unique {len(X_fraud)}, x{n_fraud / max(len(X_fraud), 1):.1f})")

    train_ds = FraudDataset(X_final, y_final, augment=True,
                            mask_ratio=config['AUG_MASK_RATIO'], noise_std=config['AUG_NOISE_STD'])
    generator = torch.Generator().manual_seed(config['SEED'])

    loaders = {
        'train': DataLoader(train_ds, batch_size=config['BATCH_SIZE'], shuffle=True, generator=generator),
        'train_normal': make_eval_loader(X_normal, np.zeros(len(X_normal)), eval_bs),
        'val': make_eval_loader(splits['X_val'], splits['y_val'], eval_bs),
        'test': make_eval_loader(splits['X_test'], splits['y_test'], eval_bs),
    }
    return loaders, X_train.shape[1]
