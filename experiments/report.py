"""
Tables shared by E4 and E5.

`long` is a DataFrame with one row per (run, model, subset, metric) and columns
run, model, subset, metric, value. `caught[(model, subset, k)]` is a list (one entry per run) of
boolean arrays: was each fraud of the subset among the top-k alerts of its hour?
"""
import numpy as np
import pandas as pd

from src.metrics import bootstrap_mean_ci, paired_bootstrap_recall


def ci_text(values, n_boot, signed=False):
    mean, lo, hi = bootstrap_mean_ci(values, n_boot)
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(mean)} [{f.format(lo)}, {f.format(hi)}]"


def run_values(long, model, subset, metric):
    """Per-run values ordered by run id, so two models' arrays are paired."""
    sel = long[(long.model == model) & (long.subset == subset) & (long.metric == metric)]
    return sel.sort_values("run")["value"].to_numpy()


def metric_table(long, models, names, subset, metrics, n_boot):
    rows = []
    for m in models:
        row = {"model": names[m]}
        for metric in metrics:
            row[metric] = ci_text(run_values(long, m, subset, metric), n_boot)
        rows.append(row)
    return pd.DataFrame(rows)


def familiar_novel_table(long, caught, models, names, metrics, K, n_boot):
    """familiar / novel / drop (= familiar - novel, paired by run) per metric, plus pooled novel Recall@K."""
    rows = []
    for m in models:
        row = {"model": names[m]}
        for metric in metrics:
            fam, nov = run_values(long, m, "familiar", metric), run_values(long, m, "novel", metric)
            row[f"familiar {metric}"] = ci_text(fam, n_boot)
            row[f"novel {metric}"] = ci_text(nov, n_boot)
            row[f"drop {metric}"] = ci_text(fam - nov, n_boot, signed=True)
        pooled = np.concatenate(caught[(m, "novel", K)]) if caught[(m, "novel", K)] else np.array([])
        row[f"pooled novel recall@{K}"] = f"{pooled.mean():.3f} (n={len(pooled)})" if len(pooled) else "nan"
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(long, caught, pairs, models, names, subset, K, n_boot):
    """a - b on the same runs and frauds: pooled Recall@K (fraud bootstrap) and AUPRC (run bootstrap)."""
    rows = []
    for a, b in pairs:
        if a not in models or b not in models:
            continue
        rec = paired_bootstrap_recall(np.concatenate(caught[(a, subset, K)]),
                                      np.concatenate(caught[(b, subset, K)]), n_boot)
        diff = run_values(long, a, subset, "auprc") - run_values(long, b, subset, "auprc")
        rows.append({"comparison": f"{names[a]} - {names[b]}",
                     f"{subset} R@{K} diff (pooled frauds)": f"{rec['diff']:+.3f} [{rec['lo']:+.3f}, {rec['hi']:+.3f}]",
                     f"{subset} AUPRC diff (paired runs)": ci_text(diff, n_boot, signed=True),
                     "runs a > b (AUPRC)": f"{int((diff > 0).sum())}/{len(diff)}"})
    return pd.DataFrame(rows)


def pooled_recall_table(caught, models, names, subsets, ks):
    rows = []
    for m in models:
        row = {"model": names[m]}
        for subset in subsets:
            for k in ks:
                arrs = caught[(m, subset, k)]
                arr = np.concatenate(arrs) if arrs else np.array([])
                row[f"{subset} R@{k}"] = float(arr.mean()) if len(arr) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)
