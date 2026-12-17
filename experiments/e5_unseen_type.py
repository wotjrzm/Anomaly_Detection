"""
E5 - Unseen fraud types (leave-one-type-out) -> H4. PROJECT_PLAN.md section 7, E5.

Within each time-split fold, the train frauds are clustered into `n_types` fraud types (k-means,
src/fraud_types.py). For every type t:

  - frauds of type t are removed from train AND val, so no model (and no model selection) sees them
  - all models from E4 are trained on the reduced fold
  - test frauds of type t are "novel", test frauds of the other types are "familiar"

Reports familiar / novel AUPRC and hourly Recall@K, the drop (familiar - novel), paired comparisons on
the novel frauds (ours vs LightGBM, combination vs LightGBM, ours vs Deep SAD), and a per-type table.

Usage:
    python experiments/e5_unseen_type.py --quick
    python experiments/e5_unseen_type.py                              # folds x e5.seeds x types
    python experiments/e5_unseen_type.py --resume results/e5_unseen_type/<run>
    python experiments/e5_unseen_type.py --analyze results/e5_unseen_type/<run>
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import GRAY, parse_args, plot_style, setup
from e4_unseen_fraud import MODELS, PAIRS, run_models
from report import familiar_novel_table, paired_table, pooled_recall_table
from src.data import drop_rows
from src.fraud_types import fit_fraud_types, type_counts
from src.metrics import bootstrap_mean_ci, evaluate_scores
from src.utils import load_json, load_yaml_or_none, markdown_table, save_json, write_text


def save_run(path, fold, test_types, held_out, scores):
    arrays = {"y_test": fold.y["test"], "time_test": fold.time["test"], "test_types": test_types,
              "held_out": np.array(held_out)}
    for name, s in scores.items():
        arrays[f"score_{name}_test"] = np.asarray(s["test"], dtype=np.float64)
    np.savez_compressed(path, **arrays)


def load_runs(run_dir):
    runs = []
    for path in sorted((Path(run_dir) / "runs").glob("*.npz")):
        z = dict(np.load(path))
        fold, rest = path.stem.split("_seed")
        seed, t = rest.split("_type")
        z.update(run=path.stem, fold=fold, seed=int(seed), type=int(t),
                 models=[m for m in MODELS if f"score_{m}_test" in z])
        runs.append(z)
    return runs


def analyze(run_dir, cfg):
    run_dir = Path(run_dir)
    runs = load_runs(run_dir)
    if not runs:
        raise SystemExit(f"No runs found in {run_dir / 'runs'}")
    ks, K, nb = cfg["eval"]["recall_k"], cfg["eval"]["primary_k"], cfg["eval"]["n_bootstrap"]
    models = runs[0]["models"]

    rows, caught = [], {}
    for r in runs:
        y, types = r["y_test"], r["test_types"]
        hours = np.floor(r["time_test"] / 3600).astype(int)
        subsets = {"all": y == 1, "familiar": (y == 1) & (types != r["held_out"]), "novel": types == r["held_out"]}
        for m in models:
            res, alerts = evaluate_scores(y, r[f"score_{m}_test"], hours, subsets, ks)
            for subset, metrics in res.items():
                for metric, value in metrics.items():
                    rows.append({"run": r["run"], "fold": r["fold"], "seed": r["seed"], "type": r["type"],
                                 "model": m, "subset": subset, "metric": metric, "value": value})
                for k in ks:
                    caught.setdefault((m, subset, k), []).append(alerts[k][subsets[subset]])
    long = pd.DataFrame(rows)
    long.to_csv(run_dir / "metrics_long.csv", index=False, encoding="utf-8")

    main = familiar_novel_table(long, caught, models, MODELS, ["auprc", f"recall@{K}"], K, nb)
    pairs = paired_table(long, caught, PAIRS, models, MODELS, "novel", K, nb)
    recall = pooled_recall_table(caught, models, MODELS, ("familiar", "novel"), ks)

    # per held-out type: novel Recall@K averaged over seeds
    nov = long[(long.subset == "novel") & (long.metric.isin(["n_fraud", f"recall@{K}"]))]
    per_type = nov.pivot_table(index=["fold", "type"], columns=["metric", "model"], values="value", aggfunc="mean")
    per_type = per_type[[c for c in per_type.columns if c[0] == f"recall@{K}" or c == ("n_fraud", models[0])]]
    per_type.columns = ["novel frauds" if c[0] == "n_fraud" else f"{c[1]} R@{K}" for c in per_type.columns]
    per_type = per_type.reset_index()

    for name, tbl in (("main", main), ("paired", pairs), ("recall_by_k", recall), ("per_type", per_type)):
        tbl.to_csv(run_dir / f"table_{name}.csv", index=False, encoding="utf-8")

    plt = plot_style()
    colors = {m: plt.cm.tab10(i) for i, m in enumerate(models)}
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for m in models:
        sel = long[(long.model == m) & (long.metric == f"recall@{K}")]
        fam = bootstrap_mean_ci(sel[sel.subset == "familiar"]["value"], nb)
        nv = bootstrap_mean_ci(sel[sel.subset == "novel"]["value"], nb)
        ax.errorbar(fam[0], nv[0], xerr=[[fam[0] - fam[1]], [fam[2] - fam[0]]],
                    yerr=[[nv[0] - nv[1]], [nv[2] - nv[0]]], fmt="o", color=colors[m], capsize=3,
                    label=MODELS[m], markersize=8 if m == "ours" else 6)
    ax.plot([0, 1], [0, 1], "--", color=GRAY, lw=1)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"seen-type fraud Recall@{K}/hour",
           ylabel=f"held-out-type fraud Recall@{K}/hour",
           title="Leave-one-type-out (closer to diagonal = more robust)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(run_dir / "fig_familiar_vs_novel.png")
    plt.close(fig)

    lines = [
        "# E5 - unseen fraud types (leave-one-type-out)", "",
        f"Runs: {len(runs)} (fold x seed x held-out type). novel = test frauds of the held-out type, "
        "familiar = test frauds of the other types. Held-out frauds were removed from train and val.",
        "Mean over runs [bootstrap 95% CI over runs]. drop = familiar - novel (paired by run).", "",
        "## Main", "", markdown_table(main), "",
        "## Paired comparisons on held-out-type frauds", "", markdown_table(pairs), "",
        "## Recall@K for every K (pooled over runs)", "", markdown_table(recall, "{:.3f}"), "",
        "## Per held-out type (mean over seeds)", "", markdown_table(per_type, "{:.3f}"), "",
        "Figure: fig_familiar_vs_novel.png",
    ]
    write_text("\n".join(lines) + "\n", run_dir / "summary.md")
    print("\n".join(lines))


def main():
    def extra(p):
        p.add_argument("--analyze", type=Path, help="only re-analyse an existing E5 run folder")
        p.add_argument("--resume", type=Path, help="continue an E5 run folder, skipping finished runs")
        p.add_argument("--skip-models", nargs="+", default=[], choices=[m for m in MODELS if m not in ("ours", "vae_recon")],
                       help="baselines to leave out to save time")
    args = parse_args(__doc__, extra)
    if args.analyze:
        cfg = load_yaml_or_none(args.analyze / "config.yaml")
        if cfg is None:
            raise SystemExit(f"No config.yaml in {args.analyze}")
        analyze(args.analyze, cfg)
        return

    cfg, device, folds, _, run_dir = setup(args, "e5_unseen_type", resume_dir=args.resume)
    e5 = cfg["experiments"]["e5"]
    seeds = args.seeds or e5["seeds"]
    (run_dir / "runs").mkdir(exist_ok=True)
    params_path = run_dir / "params.json"
    all_params = load_json(params_path) if params_path.exists() else {}

    counts = []
    for fold in folds:
        types = fit_fraud_types(fold, e5["n_types"])
        counts += type_counts(fold, types, e5["n_types"])
        pd.DataFrame(counts).to_csv(run_dir / "type_counts.csv", index=False, encoding="utf-8")
        for t in range(e5["n_types"]):
            n_test = int((types["test"] == t).sum())
            if n_test < e5["min_test_frauds"] or n_test == int(fold.y["test"].sum()):
                print(f"skip {fold.name} type {t}: {n_test} of {int(fold.y['test'].sum())} test frauds")
                continue
            reduced = drop_rows(fold, {"train": types["train"] == t, "val": types["val"] == t})
            cache = {}
            for seed in seeds:
                name = f"{fold.name}_seed{seed}_type{t}"
                if (run_dir / "runs" / f"{name}.npz").exists():
                    print(f"skip {name} (already saved)")
                    continue
                print(f"\n== {name}: held out {int((types['train'] == t).sum())} train / "
                      f"{int((types['val'] == t).sum())} val frauds, {n_test} test frauds ==")
                scores, params, _ = run_models(reduced, cfg, seed, device, cache, skip=args.skip_models)
                save_run(run_dir / "runs" / f"{name}.npz", reduced, types["test"], t, scores)
                all_params[name] = params
                save_json(all_params, params_path)
    print(pd.DataFrame(counts).to_string(index=False))
    analyze(run_dir, cfg)


if __name__ == "__main__":
    main()
