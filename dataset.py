import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
from DataLoader import load_dataset

# ==========================================
# 1. Custom Dataset Class
# ==========================================
class ContrastiveDataset(Dataset):
    def __init__(self, X, y, mode='train', noise_level=0.01):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.mode = mode
        self.noise_level = noise_level

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        if self.mode == 'train' and y == 1:
            # Masking Augmentation
            mask = torch.rand_like(x) > self.noise_level
            x = x * mask.float()

        return x, y

# ==========================================
# 2. Train / Val / Test 분할
# ==========================================
def get_splits(config):
    """
    데이터를 Train / Val / Test (기본 60/20/20, 층화 추출)로 나누고
    Amount 스케일러를 Train 데이터로만 fit 하여 세 분할에 적용합니다.

    - Val  : 모델 선택(early stopping)과 임계값(threshold) 결정에만 사용
    - Test : 최종 성능 보고에만 사용 (어떤 결정에도 사용하지 않음)
    """
    seed = config['SEED']
    test_size = config.get('TEST_SIZE', 0.2)
    val_size = config.get('VAL_SIZE', 0.2)

    df = load_dataset('fraud')
    features = df.drop(columns=['Class'])
    X = features.values.astype(np.float32)
    y = df['Class'].astype(int).values
    amount_idx = list(features.columns).index('Amount')

    X_trval, X_test, y_trval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    # val_size는 전체 대비 비율 -> 남은 데이터 대비 비율로 변환
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval, y_trval, test_size=val_size / (1 - test_size),
        random_state=seed, stratify=y_trval
    )

    # Amount 스케일링: Train으로만 fit
    scaler = StandardScaler()
    X_train[:, amount_idx] = scaler.fit_transform(X_train[:, [amount_idx]]).ravel()
    X_val[:, amount_idx] = scaler.transform(X_val[:, [amount_idx]]).ravel()
    X_test[:, amount_idx] = scaler.transform(X_test[:, [amount_idx]]).ravel()

    print(f"\n[Data Loaded] Input Dim: {X.shape[1]}")
    for name, labels in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
        print(f"  {name:5s}: {len(labels):6d} samples, Fraud {int(labels.sum())}")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
    }

def make_eval_loader(X, y, batch_size):
    """증강 없이 순서를 유지하는 평가용 DataLoader"""
    return DataLoader(ContrastiveDataset(X, y, mode='test'), batch_size=batch_size, shuffle=False)

# ==========================================
# 3. Data Loader Function
# ==========================================
def get_dataloaders(config):
    """
    Returns:
        loaders (dict):
            'train'        : 사기 데이터 증강이 적용된 학습용 (shuffle)
            'train_normal' : 증강 없는 Train 정상 데이터 (정상 분포 추정용)
            'val', 'test'  : 증강 없는 평가용
        input_dim (int)
    """
    splits = get_splits(config)
    X_train, y_train = splits['X_train'], splits['y_train']
    eval_bs = config.get('EVAL_BATCH_SIZE', 1024)

    # Contrastive Learning을 위한 데이터 재구성 (증강)
    X_train_normal = X_train[y_train == 0]
    X_train_fraud = X_train[y_train == 1]

    target_fraud_count = int(len(X_train_normal) * 0.2)
    rng = np.random.default_rng(config['SEED'])
    indices = rng.choice(len(X_train_fraud), target_fraud_count, replace=True)
    X_train_fraud_augmented = X_train_fraud[indices]

    X_train_final = np.concatenate([X_train_normal, X_train_fraud_augmented], axis=0)
    y_train_final = np.concatenate([np.zeros(len(X_train_normal)), np.ones(target_fraud_count)], axis=0)

    print(f"Augmented Train Counts -> Normal: {len(X_train_normal)}, Fraud: {target_fraud_count}")

    loaders = {
        'train': DataLoader(ContrastiveDataset(X_train_final, y_train_final, mode='train'),
                            batch_size=config['BATCH_SIZE'], shuffle=True),
        'train_normal': make_eval_loader(X_train_normal, np.zeros(len(X_train_normal)), eval_bs),
        'val': make_eval_loader(splits['X_val'], splits['y_val'], eval_bs),
        'test': make_eval_loader(splits['X_test'], splits['y_test'], eval_bs),
    }
    return loaders, X_train.shape[1]
