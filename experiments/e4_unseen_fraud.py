"""
E4 - Future fraud under a time split -> H4. PROJECT_PLAN.md section 7, E4.

Trains every model on the same folds and seeds, saves the val/test scores of every run to
runs/<fold>_seed<k>.npz, then analyses them:

  main          all test frauds (= frauds after the train and val windows): AUPRC, AUROC, hourly Recall@K,
                mean over runs with a bootstrap 95% CI, paired comparisons on the same fold and seed
                (ours vs LightGBM, combination vs LightGBM, ours vs Deep SAD)
  supplementary test frauds split by similarity to the train frauds (src/novelty.py): familiar / novel table,
                every novelty definition, recall by similarity bin, recall by time since the train window

Usage:
    python experiments/e4_unseen_fraud.py --quick           # smoke test
    python experiments/e4_unseen_fraud.py                   # full: 3 folds x 5 seeds
    python experiments/e4_unseen_fraud.py --folds 0 --seeds 0 1                     # a subset of the runs
    python experiments/e4_unseen_fraud.py --resume results/e4_unseen_fraud/<run>    # continue after a disconnect
    python experiments/e4_unseen_fraud.py --analyze results/e4_unseen_fraud/<run>   # re-analyse saved scores
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import (BLUE, GRAY, ORANGE, Timer, parse_args, plot_style, setup)  # noqa: F401  (sets sys.path)
from report import familiar_novel_table, metric_table, paired_table
from src.metrics import bootstrap_mean_ci, evaluate_scores, hourly_alerts
from src.models import baselines
from src.novelty import NoveltySplit
from src.scoring import hybrid
from src.train import train_ours
from src.utils import load_json, load_yaml_or_none, markdown_table, save_json, write_text

MODELS = {
    "iforest": "Isolation Forest",
    "ecod": "ECOD",
    "vae_recon": "VAE recon only (warm-up)",
    "deep_sad": "Deep SAD",
    "logreg": "Logistic Regression",
    "lightgbm": "LightGBM",
    "lightgbm_combo": "LightGBM + our scores",
    "ours": "Ours (hybrid)",
}
PAIRS = [("ours", "lightgbm"), ("lightgbm_combo", "lightgbm"), ("ours", "deep_sad")]


# ------------------------------------------------------------------ training
def run_models(fold, cfg, seed, device, cache, skip=()):
    """Train our model and every baseline (except those in `skip`) on one fold; returns val/test scores."""
    scores, params = {}, {}
    with Timer("ours"):
        ours = train_ours(fold, cfg, seed, device, component_splits=("train", "val", "test"))
    scores["ours"] = {s: hybrid(ours.components[s], ours.dist_weight) for s in ("val", "test")}
    scores["vae_recon"] = ours.warmup_recon
    params["ours"] = {"dist_weight": ours.dist_weight, "best_epoch": ours.best_epoch, "margin": ours.margin,
                      "val_auprc_by_weight": ours.val_auprc_by_weight}

    # deterministic given the fold: computed once per fold
    for name, fn in (("ecod", baselines.ecod), ("logreg", baselines.logistic_regression)):
        if name in skip:
            continue
        if name not in cache:
            with Timer(name):
                cache[name] = fn(fold, cfg, 0)
        scores[name] = {s: cache[name][s] for s in ("val", "test")}
        params[name] = cache[name]["params"]

    runs = [("iforest", lambda: baselines.isolation_forest(fold, cfg, seed)),
            ("deep_sad", lambda: baselines.deep_sad(fold, cfg, seed, device)),
            ("lightgbm", lambda: baselines.lightgbm(fold, cfg, seed))]
    extra = {s: np.column_stack([ours.components[s]["recon"], ours.components[s]["dist"]])
             for s in ("train", "val", "test")}
    runs.append(("lightgbm_combo", lambda: baselines.lightgbm(fold, cfg, seed, extra=extra)))
    for name, fn in runs:
        if name in skip:
            continue
        with Timer(name):
            out = fn()
        scores[name] = {s: out[s] for s in ("val", "test")}
        params[name] = out["params"]
    return scores, params, ours


def save_run(path, fold, novelty, scores, ours):
    arrays = {
        "y_val": fold.y["val"], "y_test": fold.y["test"], "time_test": fold.time["test"],
        "train_end_time": np.array(fold.train_end_time), "fraud_idx": novelty.test_fraud_idx,
        "ours_recon_val": ours.components["val"]["recon"], "ours_dist_val": ours.components["val"]["dist"],
        "ours_recon_test": ours.components["test"]["recon"], "ours_dist_test": ours.components["test"]["dist"],
        "ours_dist_weight": np.array(ours.dist_weight),
    }
    for d in novelty.scores:
        arrays[f"novelty_{d}"] = novelty.scores[d]
        arrays[f"reference_{d}"] = novelty.reference[d]
    for name, s in scores.items():
        arrays[f"score_{name}_val"] = np.asarray(s["val"], dtype=np.float64)
        arrays[f"score_{name}_test"] = np.asarray(s["test"], dtype=np.float64)
    np.savez_compressed(path, **arrays)


# ------------------------------------------------------------------ analysis
def load_runs(run_dir):
    runs = []
    for path in sorted((Path(run_dir) / "runs").glob("*.npz")):
        fold, seed = path.stem.split("_seed")
        z = dict(np.load(path))
        defs = [k[len("novelty_"):] for k in z if k.startswith("novelty_")]
        z["novelty"] = NoveltySplit(reference={d: z[f"reference_{d}"] for d in defs},
                                    scores={d: z[f"novelty_{d}"] for d in defs}, test_fraud_idx=z["fraud_idx"])
        z["fold"], z["seed"], z["run"] = fold, int(seed), path.stem
        z["models"] = [m for m in MODELS if f"score_{m}_test" in z]
        runs.append(z)
    return runs


def collect(runs, models, ks, definitions):
    """Long metric table and per-fraud alert hits for every novelty definition (None = all test frauds)."""
    rows, caught = [], {}
    for r in runs:
        hours = np.floor(r["time_test"] / 3600).astype(int)
        n = len(r["y_test"])
        for m in models:
            s = r[f"score_{m}_test"]
            for d, p in definitions:
                if d is None:
                    subsets = {"all": r["y_test"] == 1}
                else:
                    subsets = {k: v for k, v in r["novelty"].subsets(d, p, n).items() if k != "all"}
                res, alerts = evaluate_scores(r["y_test"], s, hours, subsets, ks)
                for subset, metrics in res.items():
                    for metric, value in metrics.items():
                        rows.append({"run": r["run"], "fold": r["fold"], "seed": r["seed"], "model": m,
                                     "definition": d or "-", "percentile": p or 0, "subset": subset,
                                     "metric": metric, "value": value})
                    for k in ks:
                        caught.setdefault((d, p), {}).setdefault((m, subset, k), []).append(alerts[k][subsets[subset]])
    return pd.DataFrame(rows), caught


def analyze(run_dir, cfg):
    run_dir = Path(run_dir)
    runs = load_runs(run_dir)
    if not runs:
        raise SystemExit(f"No runs found in {run_dir / 'runs'}")
    ks, K, nb = cfg["eval"]["recall_k"], cfg["eval"]["primary_k"], cfg["eval"]["n_bootstrap"]
    models = runs[0]["models"]
    sup = cfg["novelty"]["split"]
    sdef = (sup["definition"], sup["percentile"])
    defs = [(None, None)] + runs[0]["novelty"].definitions(cfg["novelty"]["percentiles"])

    long, caught = collect(runs, models, ks, defs)
    long.to_csv(run_dir / "metrics_long.csv", index=False, encoding="utf-8")
    future = long[long.definition == "-"]
    sim = long[(long.definition == sdef[0]) & (long.percentile == sdef[1])]

    # ---- main: all test frauds = future fraud
    main = metric_table(future, models, MODELS, "all", ["auprc", "auroc"] + [f"recall@{k}" for k in ks], nb)
    pairs = paired_table(future, caught[(None, None)], PAIRS, models, MODELS, "all", K, nb)

    # ---- supplementary: split of the test frauds by similarity to the train frauds
    fam_nov = familiar_novel_table(sim, caught[sdef], models, MODELS, ["auprc", f"recall@{K}"], K, nb)
    sens_rows = []
    nov = long[long.subset == "novel"]
    for (d, p), grp in nov.groupby(["definition", "percentile"]):
        row = {"definition": d, "percentile": p,
               "novel frauds (all runs)": int(grp[(grp.model == models[0]) & (grp.metric == "n_fraud")]["value"].sum())}
        for m in models:
            hits = caught[(d, p)][(m, "novel", K)]
            arr = np.concatenate(hits) if hits else np.array([])
            row[f"{m} R@{K}"] = float(arr.mean()) if len(arr) else float("nan")
        sens_rows.append(row)
    sens = pd.DataFrame(sens_rows)

    for name, tbl in (("main", main), ("paired", pairs), ("familiar_novel", fam_nov), ("sensitivity", sens)):
        tbl.to_csv(run_dir / f"table_{name}.csv", index=False, encoding="utf-8")
    _figures(run_dir, runs, models, sim, cfg, sdef, K)

    lines = [
        "# E4 - future fraud (time split)", "",
        f"Runs: {len(runs)} ({', '.join(sorted({r['fold'] for r in runs}))}; seeds "
        f"{sorted({r['seed'] for r in runs})}). Test frauds = frauds after the train and val windows.",
        f"Recall@K = share of frauds among the top-K alerts of their hour. "
        "Mean over runs [bootstrap 95% CI over runs].", "",
        "## Main: all test frauds", "", markdown_table(main), "",
        "## Paired comparisons (all test frauds)", "", markdown_table(pairs), "",
        "## Supplementary: test frauds split by similarity to train frauds", "",
        f"Definition {sdef[0]}, P{sdef[1]}. drop = familiar - novel (paired by run).", "",
        markdown_table(fam_nov), "",
        f"### Pooled novel Recall@{K} under every novelty definition", "", markdown_table(sens, "{:.3f}"), "",
        "Figures: fig_novelty_curve.png (main supplementary figure), fig_familiar_vs_novel.png, fig_time_distance.png",
    ]
    write_text("\n".join(lines) + "\n", run_dir / "summary.md")
    print("\n".join(lines))


def _figures(run_dir, runs, models, sim, cfg, sdef, K):
    plt = plot_style()
    colors = {m: plt.cm.tab10(i) for i, m in enumerate(models)}
    nb = cfg["eval"]["n_bootstrap"]

    # 1. familiar vs novel recall@K (supplementary definition)
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for m in models:
        sel = sim[(sim.model == m) & (sim.metric == f"recall@{K}")]
        fam = bootstrap_mean_ci(sel[sel.subset == "familiar"]["value"], nb)
        nov = bootstrap_mean_ci(sel[sel.subset == "novel"]["value"], nb)
        ax.errorbar(fam[0], nov[0], xerr=[[fam[0] - fam[1]], [fam[2] - fam[0]]],
                    yerr=[[nov[0] - nov[1]], [nov[2] - nov[0]]], fmt="o", color=colors[m],
                    capsize=3, label=MODELS[m], markersize=8 if m == "ours" else 6)
    ax.plot([0, 1], [0, 1], "--", color=GRAY, lw=1)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"familiar fraud Recall@{K}/hour",
           ylabel=f"novel fraud Recall@{K}/hour",
           title=f"Familiar vs novel test fraud ({sdef[0]}, P{sdef[1]})")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(run_dir / "fig_familiar_vs_novel.png")
    plt.close(fig)

    # 2. recall by similarity bin (quantile bins within each run, pooled over runs); threshold-free
    n_bins = cfg["eval"]["novelty_bins"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for m in models:
        hit, tot = np.zeros(n_bins), np.zeros(n_bins)
        for r in runs:
            nov = r[f"novelty_{sdef[0]}"]
            bins = np.minimum((pd.Series(nov).rank(pct=True).to_numpy() * n_bins).astype(int), n_bins - 1)
            hours = np.floor(r["time_test"] / 3600).astype(int)
            alerts = hourly_alerts(r[f"score_{m}_test"], hours, K)[r["fraud_idx"]]
            np.add.at(hit, bins, alerts)
            np.add.at(tot, bins, 1)
        ax.plot(np.arange(1, n_bins + 1), hit / np.maximum(tot, 1), "o-", color=colors[m], label=MODELS[m],
                lw=2.5 if m == "ours" else 1.2)
    ax.set_xticks(np.arange(1, n_bins + 1))
    ax.set(xlabel=f"distance to nearest train fraud, quantile bin (1 = most similar, {n_bins} = least)",
           ylabel=f"Recall@{K}/hour", title="Recall as test fraud becomes less similar to train fraud",
           ylim=(0, 1.02))
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(run_dir / "fig_novelty_curve.png")
    plt.close(fig)

    # 3. recall by time since the end of the train window (near / far half of each test window)
    near, far = {m: [] for m in models}, {m: [] for m in models}
    for r in runs:
        t = r["time_test"][r["fraud_idx"]] - float(r["train_end_time"])
        is_far = t > np.median(t)
        hours = np.floor(r["time_test"] / 3600).astype(int)
        for m in models:
            a = hourly_alerts(r[f"score_{m}_test"], hours, K)[r["fraud_idx"]]
            near[m].append(a[~is_far])
            far[m].append(a[is_far])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(models))
    ax.bar(x - 0.2, [np.concatenate(near[m]).mean() for m in models], 0.4, color=BLUE, label="near (first half)")
    ax.bar(x + 0.2, [np.concatenate(far[m]).mean() for m in models], 0.4, color=ORANGE, label="far (second half)")
    ax.set_xticks(x, [MODELS[m] for m in models], rotation=30, ha="right", fontsize=8)
    ax.set(ylabel=f"Recall@{K}/hour (pooled)", title="Test frauds by time since the train window", ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "fig_time_distance.png")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    def extra(p):
        p.add_argument("--analyze", type=Path, help="only re-analyse an existing E4 run folder")
        p.add_argument("--resume", type=Path, help="continue an E4 run folder, skipping finished runs")
    args = parse_args(__doc__, extra)
    if args.analyze:
        cfg = load_yaml_or_none(args.analyze / "config.yaml")
        if cfg is None:
            raise SystemExit(f"No config.yaml in {args.analyze}")
        analyze(args.analyze, cfg)
        return

    cfg, device, folds, novelty, run_dir = setup(args, "e4_unseen_fraud", resume_dir=args.resume)
    (run_dir / "runs").mkdir(exist_ok=True)
    params_path = run_dir / "params.json"
    all_params = load_json(params_path) if params_path.exists() else {}
    for fold in folds:
        cache = {}
        for seed in cfg["seeds"]:
            if (run_dir / "runs" / f"{fold.name}_seed{seed}.npz").exists():
                print(f"skip {fold.name} seed {seed} (already saved)")
                continue
            print(f"\n== {fold.name} seed {seed} ==")
            scores, params, ours = run_models(fold, cfg, seed, device, cache)
            save_run(run_dir / "runs" / f"{fold.name}_seed{seed}.npz", fold, novelty[fold.name], scores, ours)
            all_params[f"{fold.name}_seed{seed}"] = params
            save_json(all_params, run_dir / "params.json")
    analyze(run_dir, cfg)


if __name__ == "__main__":
    main()
