"""
모든 스크립트가 공유하는 단일 설정과 공통 유틸리티.
값을 바꿀 때는 이 파일만 수정하거나, main.py의 명령행 인자로 덮어쓰세요.
"""
import random
import numpy as np
import torch

DEFAULT_CONFIG = {
    'PROJECT_NAME': 'Credit_Fraud_Hybrid_Score',
    'SEED': 42,

    # --- Data ---
    'VAL_SIZE': 0.2,                # 전체 대비 비율
    'TEST_SIZE': 0.2,               # 전체 대비 비율
    'MAX_TRAIN_NORMAL': None,       # 빠른 점검용 Train 정상 샘플 상한 (None = 전체)
    'FRAUD_OVERSAMPLE_RATIO': 0.1,  # 증강 후 사기 샘플 수 = Train 정상 수 x 비율
    'AUG_MASK_RATIO': 0.1,          # 사기 샘플 피처를 0으로 가리는 비율
    'AUG_NOISE_STD': 0.05,          # 사기 샘플에 더하는 가우시안 노이즈 표준편차

    # --- Model ---
    'EMBED_DIM': 64,
    'FF_DIM': 64,
    'NUM_HEADS': 4,
    'NUM_LAYERS': 2,
    'LATENT_DIM': 16,

    # --- Loss ---
    'KLD_WEIGHT': 0.01,
    'CONTRASTIVE_WEIGHT': 0.1,
    'MARGIN': 2.0,                  # 정상-사기 사이 최소 거리 (차원당 RMS 거리 단위)

    # --- Training ---
    'EPOCHS': 30,
    'PATIENCE': 5,                  # Val AUPRC가 이 epoch 수만큼 개선되지 않으면 조기 종료
    'BATCH_SIZE': 64,
    'EVAL_BATCH_SIZE': 1024,
    'LR': 1e-4,

    # --- Scoring ---
    # hybrid = w x z(복원 오차) + z(마할라노비스). 두 점수는 Train 정상 기준 z-score.
    # w는 매 epoch Val AUPRC가 가장 높은 후보로 고릅니다 (0이면 마할라노비스 단독과 같음).
    'RECON_WEIGHT_CANDIDATES': [0.0, 0.1, 0.25, 0.5, 1.0],

    # --- Paths ---
    'CHECKPOINT': 'model/best_model.pth',
    'RESULTS_DIR': 'results',
    'RUN_NAME': 'main',             # results/<RUN_NAME>.json 으로 저장
}

def get_config(**overrides):
    """기본 설정에 overrides를 덮어쓴 사본을 반환합니다. 오타로 인한 무시를 막기 위해 없는 키는 거부합니다."""
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"알 수 없는 설정 키: {sorted(unknown)}")
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(overrides)
    return cfg

def get_device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
