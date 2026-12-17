"""
비교 기준(baseline) 모델. main.py와 같은 분할·같은 평가 절차를 사용합니다.

    python baselines.py      # CPU로 2~3분

- Isolation Forest     : 비지도 (라벨 미사용, 조정 없음)
- Logistic Regression  : 지도 학습, 선형. C를 Val AUPRC로 선택
- HistGradientBoosting : 지도 학습, 트리 부스팅 (XGBoost/LightGBM과 같은 계열).
                         규제 설정과 반복 횟수를 Val AUPRC로 선택

VAE가 Val로 epoch과 점수 가중치를 고르므로, 지도 학습 모델도 Val로 하이퍼파라미터를 고릅니다.
Test는 어떤 선택에도 쓰지 않습니다.

점수는 확률(predict_proba) 대신 결정 함수 값(decision_function)을 씁니다.
확률은 1 근처에서 같은 값으로 몰려 순위 정보가 사라지기 때문입니다.

결과: results/baselines.json
"""
import os
from itertools import product
import numpy as np
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from config import get_config, seed_everything
from dataset import get_splits
from scoring import evaluate, print_results_table, save_json

LOGREG_C = [0.01, 0.1, 1.0, 10.0]

# 기본 설정은 조기 종료가 Train 내부 10%(사기 약 30건)로 판단해 10회 반복 만에 멈추고,
# 조기 종료를 끄면 규제가 약해 반복할수록 성능이 떨어집니다. 그래서 규제를 더하고
# 반복 횟수는 Val AUPRC가 가장 높은 지점으로 고릅니다.
HGB_GRID = {
    'learning_rate': [0.05, 0.1],
    'reg': [(1.0, 50), (10.0, 100)],   # (l2_regularization, min_samples_leaf)
}
HGB_MAX_ITER = 400

def run_isolation_forest(s, seed):
    model = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(s['X_train'])
    # score_samples는 높을수록 정상 -> 부호를 뒤집어 이상 점수로 사용
    return -model.score_samples(s['X_val']), -model.score_samples(s['X_test']), {}

def make_logistic_regression(c):
    # scikit-learn 1.10부터 C 대신 alpha(=1/C)를 쓰고, 이전 버전에는 alpha가 없음 -> 둘 다 지원
    if 'alpha' in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / c, max_iter=2000, class_weight='balanced')
    return LogisticRegression(C=c, max_iter=2000, class_weight='balanced')

def run_logistic_regression(s, seed):
    best = None
    for c in LOGREG_C:
        model = make_logistic_regression(c)
        model.fit(s['X_train'], s['y_train'])
        val = model.decision_function(s['X_val'])
        auprc = average_precision_score(s['y_val'], val)
        print(f"    C={c:<6g} val AUPRC {auprc:.4f}")
        if best is None or auprc > best[0]:
            best = (auprc, val, model.decision_function(s['X_test']), {'C': c})
    return best[1], best[2], best[3]

def run_hist_gradient_boosting(s, seed):
    best = None
    for lr, (l2, leaf) in product(HGB_GRID['learning_rate'], HGB_GRID['reg']):
        model = HistGradientBoostingClassifier(
            learning_rate=lr, l2_regularization=l2, min_samples_leaf=leaf,
            max_iter=HGB_MAX_ITER, early_stopping=False, random_state=seed)
        model.fit(s['X_train'], s['y_train'])
        val_stages = list(model.staged_decision_function(s['X_val']))
        auprcs = [average_precision_score(s['y_val'], v) for v in val_stages]
        it = int(np.argmax(auprcs))
        print(f"    lr={lr} l2={l2} min_leaf={leaf}: best iter {it + 1}/{HGB_MAX_ITER}, val AUPRC {auprcs[it]:.4f}")
        if best is None or auprcs[it] > best[0]:
            test = next(v for i, v in enumerate(model.staged_decision_function(s['X_test'])) if i == it)
            best = (auprcs[it], val_stages[it], test,
                    {'learning_rate': lr, 'l2_regularization': l2, 'min_samples_leaf': leaf, 'n_iter': it + 1})
    return best[1], best[2], best[3]

MODELS = {
    'Isolation Forest': run_isolation_forest,
    'Logistic Regression': run_logistic_regression,
    'HistGradientBoosting': run_hist_gradient_boosting,
}

def main():
    cfg = get_config()
    seed_everything(cfg['SEED'])
    s = get_splits(cfg)

    results = {}
    for name, run in MODELS.items():
        print(f"Training {name}...")
        val_scores, test_scores, params = run(s, cfg['SEED'])
        results[name] = {**evaluate(s['y_val'], val_scores, s['y_test'], test_scores), 'params': params}
        if params:
            print(f"  -> selected {params}")

    print_results_table(results)
    save_json({'config': cfg, 'results': results}, os.path.join(cfg['RESULTS_DIR'], 'baselines.json'))

if __name__ == "__main__":
    main()
