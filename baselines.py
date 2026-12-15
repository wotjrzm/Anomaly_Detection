"""
비교 기준(baseline) 모델. main.py와 같은 분할·같은 평가 절차를 사용합니다.

    python baselines.py

- Isolation Forest     : 비지도 (라벨 미사용)
- Logistic Regression  : 지도 학습, 선형
- HistGradientBoosting : 지도 학습, 트리 부스팅 (XGBoost/LightGBM과 같은 계열)

Transformer VAE는 대조 학습에서 사기 라벨을 사용하므로 지도 학습 모델과도 비교해야 합니다.
결과: results/baselines.json
"""
import os
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from config import get_config, seed_everything
from dataset import get_splits
from scoring import evaluate, print_results_table, save_json

def get_models(seed):
    return {
        'Isolation Forest': IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1),
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
        'HistGradientBoosting': HistGradientBoostingClassifier(random_state=seed),
    }

def anomaly_scores(model, X):
    """값이 클수록 사기일 가능성이 높은 점수"""
    if isinstance(model, IsolationForest):
        return -model.score_samples(X)  # score_samples는 높을수록 정상
    return model.predict_proba(X)[:, 1]

def main():
    cfg = get_config()
    seed_everything(cfg['SEED'])
    s = get_splits(cfg)

    results = {}
    for name, model in get_models(cfg['SEED']).items():
        print(f"Training {name}...")
        if isinstance(model, IsolationForest):
            model.fit(s['X_train'])  # 비지도: 라벨 없이 Train 전체로 fit
        else:
            model.fit(s['X_train'], s['y_train'])
        results[name] = evaluate(s['y_val'], anomaly_scores(model, s['X_val']),
                                 s['y_test'], anomaly_scores(model, s['X_test']))

    print_results_table(results)
    save_json({'config': cfg, 'results': results}, os.path.join(cfg['RESULTS_DIR'], 'baselines.json'))

if __name__ == "__main__":
    main()
