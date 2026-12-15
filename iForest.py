from sklearn.ensemble import IsolationForest
from dataset import get_splits
from scoring import ranking_metrics, best_f1_threshold, threshold_metrics

# ==========================================
# 1. 설정 (main.py와 같은 분할을 쓰도록 SEED/비율을 맞춤)
# ==========================================
CONFIG = {
    'SEED': 42,
    'VAL_SIZE': 0.2,
    'TEST_SIZE': 0.2,
}

def run_baseline():
    print("데이터 로드 및 전처리 중...")
    s = get_splits(CONFIG)

    # ==========================================
    # 2. Isolation Forest 학습 (Train, 증강 없음, 라벨 미사용)
    # ==========================================
    print("🌲 Isolation Forest 학습 중... (Baseline)")
    iso_forest = IsolationForest(n_estimators=100, random_state=CONFIG['SEED'], n_jobs=-1)
    iso_forest.fit(s['X_train'])

    # score_samples는 높을수록 정상 -> 부호를 뒤집어 이상 점수로 사용
    val_scores = -iso_forest.score_samples(s['X_val'])
    test_scores = -iso_forest.score_samples(s['X_test'])

    # ==========================================
    # 3. 임계값은 Val에서, 성능은 Test에서
    # ==========================================
    threshold, _ = best_f1_threshold(s['y_val'], val_scores)
    ranking = ranking_metrics(s['y_test'], test_scores)
    at_thr = threshold_metrics(s['y_test'], test_scores, threshold)

    print("\n" + "=" * 40)
    print("📊 [Baseline Result: Isolation Forest (Test)]")
    print(f" - AUROC : {ranking['auroc']:.4f}")
    print(f" - AUPRC : {ranking['auprc']:.4f}")
    print(f" - F1 @Val threshold : {at_thr['f1']:.4f} "
          f"(Precision {at_thr['precision']:.4f}, Recall {at_thr['recall']:.4f})")
    print("=" * 40)

if __name__ == "__main__":
    run_baseline()
