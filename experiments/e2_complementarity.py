"""
E2 - Complementarity of the two scores -> H2. PROJECT_PLAN.md section 7, E2.

Uses the standardised reconstruction (z_recon) and latent-distance (z_dist) scores of our model.
Thresholds come from val (best F1 per score). For test frauds:

  - 4 regions: caught by recon / dist / both / neither, split into familiar and novel frauds
  - key number: frauds missed by recon but caught by dist (and how many of them are novel)
  - H2 check: P(dist flags | recon missed fraud) vs P(dist flags | normal) (= random-flag baseline)
  - every hybrid alert on a fraud labelled "recon type / distance type / both / combination only"
  - Pearson and Spearman correlation of the two scores

Usage:
    python experiments/e2_complementarity.py --quick
    python experiments/e2_complementarity.py --from-e4 results/e4_unseen_fraud/<run>   # reuse E4 scores, no training
    python experiments/e2_complementarity.py                                         # trains our model itself
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import BLUE, GRAY, ORANGE, parse_args, plot_style, setup
from src.metrics import best_f1_threshold, bootstrap_mean_ci
from src.novelty import NoveltySplit
from src.scoring import hybrid
from src.train import train_ours
from src.utils import load_yaml_or_none, markdown_table, write_text


def runs_from_e4(e4_dir):
    runs = []
    for path in sorted((Path(e4_dir) / "runs").glob("*.npz")):
        z = dict(np.load(path))
        defs = [k[len("novelty_"):] for k in z if k.startswith("novelty_")]
        runs.append({
            "name": path.stem, "y_val": z["y_val"], "y_test": z["y_test"], "w": float(z["ours_dist_weight"]),
            "val": {"recon": z["ours_recon_val"], "dist": z["ours_dist_val"]},
            "test": {"recon": z["ours_recon_test"], "dist": z["ours_dist_test"]},
            "novelty": NoveltySplit({d: z[f"reference_{d}"] for d in defs}, {d: z[f"novelty_{d}"] for d in defs},
                                    z["fraud_idx"]),
        })
    return runs


def runs_by_training(cfg, device, folds, novelty):
    runs = []
    for fold in folds:
        for seed in cfg["seeds"]:
            print(f"\n== {fold.name} seed {seed} ==")
            ours = train_ours(fold, cfg, seed, device)
            runs.append({"name": f"{fold.name}_seed{seed}", "y_val": fold.y["val"], "y_test": fold.y["test"],
                         "w": ours.dist_weight, "val": ours.components["val"], "test": ours.components["test"],
                         "novelty": novelty[fold.name]})
    return runs


def analyze_run(run, cfg):
    prim = cfg["novelty"]["split"]
    y_val, y_test = run["y_val"], run["y_test"]
    subsets = run["novelty"].subsets(prim["definition"], prim["percentile"], len(y_test))
    t_recon, _ = best_f1_threshold(y_val, run["val"]["recon"])
    t_dist, _ = best_f1_threshold(y_val, run["val"]["dist"])
    t_hyb, _ = best_f1_threshold(y_val, hybrid(run["val"], run["w"]))
    r_flag = run["test"]["recon"] >= t_recon
    d_flag = run["test"]["dist"] >= t_dist
    h_flag = hybrid(run["test"], run["w"]) >= t_hyb
    normal = y_test == 0

    row = {"run": run["name"], "w": run["w"]}
    for name in ("all", "familiar", "novel"):
        m = subsets[name]
        row[f"{name}_n"] = int(m.sum())
        row[f"{name}_both"] = int((m & r_flag & d_flag).sum())
        row[f"{name}_recon_only"] = int((m & r_flag & ~d_flag).sum())
        row[f"{name}_dist_only"] = int((m & ~r_flag & d_flag).sum())
        row[f"{name}_neither"] = int((m & ~r_flag & ~d_flag).sum())
        # hybrid alerts on frauds, by which component signal fired
        caught = m & h_flag
        row[f"{name}_hyb_caught"] = int(caught.sum())
        row[f"{name}_hyb_type_recon"] = int((caught & r_flag & ~d_flag).sum())
        row[f"{name}_hyb_type_dist"] = int((caught & ~r_flag & d_flag).sum())
        row[f"{name}_hyb_type_both"] = int((caught & r_flag & d_flag).sum())
        row[f"{name}_hyb_type_combo_only"] = int((caught & ~r_flag & ~d_flag).sum())
    missed = subsets["all"] & ~r_flag
    row["p_dist_given_recon_missed"] = float(d_flag[missed].mean()) if missed.any() else np.nan
    row["p_dist_given_normal"] = float(d_flag[normal].mean())
    row["pearson_normal"] = float(np.corrcoef(run["test"]["recon"][normal], run["test"]["dist"][normal])[0, 1])
    row["spearman_normal"] = float(spearmanr(run["test"]["recon"][normal], run["test"]["dist"][normal])[0])
    fr = subsets["all"]
    row["pearson_fraud"] = float(np.corrcoef(run["test"]["recon"][fr], run["test"]["dist"][fr])[0, 1])
    row["spearman_fraud"] = float(spearmanr(run["test"]["recon"][fr], run["test"]["dist"][fr])[0])
    return row, (t_recon, t_dist), subsets


def scatter(run, thresholds, subsets, path):
    plt = plot_style()
    rng = np.random.default_rng(0)
    normal = np.flatnonzero(run["y_test"] == 0)
    normal = rng.choice(normal, size=min(20000, len(normal)), replace=False)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    x, y = run["test"]["recon"], run["test"]["dist"]
    ax.scatter(x[normal], y[normal], s=3, color=GRAY, alpha=0.3, label="normal (sample)", rasterized=True)
    ax.scatter(x[subsets["familiar"]], y[subsets["familiar"]], s=22, color=BLUE, label="familiar fraud")
    ax.scatter(x[subsets["novel"]], y[subsets["novel"]], s=22, color=ORANGE, marker="^", label="novel fraud")
    ax.axvline(thresholds[0], color="k", ls="--", lw=1)
    ax.axhline(thresholds[1], color="k", ls="--", lw=1)
    ax.set_xscale("symlog")
    ax.set_yscale("symlog")
    ax.set(xlabel="z reconstruction error", ylabel="z latent Mahalanobis distance",
           title=f"Score complementarity ({run['name']}, val thresholds)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    args = parse_args(__doc__, lambda p: p.add_argument("--from-e4", type=Path,
                                                         help="reuse the saved scores of an E4 run"))
    cfg, device, folds, novelty, run_dir = setup(args, "e2_complementarity")
    if args.from_e4:
        e4_cfg = load_yaml_or_none(args.from_e4 / "config.yaml")
        if e4_cfg:
            cfg["novelty"] = e4_cfg["novelty"]
        runs = runs_from_e4(args.from_e4)
    else:
        runs = runs_by_training(cfg, device, folds, novelty)

    rows = []
    for i, run in enumerate(runs):
        row, thresholds, subsets = analyze_run(run, cfg)
        rows.append(row)
        if i == 0 or run["name"].startswith("fold3_seed0"):
            scatter(run, thresholds, subsets, run_dir / f"fig_scatter_{run['name']}.png")
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "complementarity_runs.csv", index=False, encoding="utf-8")

    total = df.sum(numeric_only=True)
    regions = pd.DataFrame([{
        "subset": s, "frauds": int(total[f"{s}_n"]), "both": int(total[f"{s}_both"]),
        "recon only": int(total[f"{s}_recon_only"]), "dist only": int(total[f"{s}_dist_only"]),
        "neither": int(total[f"{s}_neither"])} for s in ("all", "familiar", "novel")])
    alert_types = pd.DataFrame([{
        "subset": s, "hybrid caught": int(total[f"{s}_hyb_caught"]),
        "recon type": int(total[f"{s}_hyb_type_recon"]), "distance type": int(total[f"{s}_hyb_type_dist"]),
        "both": int(total[f"{s}_hyb_type_both"]), "combination only": int(total[f"{s}_hyb_type_combo_only"])}
        for s in ("all", "familiar", "novel")])
    nb = cfg["eval"]["n_bootstrap"]
    stats = pd.DataFrame([{"statistic": c, "mean [95% CI over runs]": "{:.3f} [{:.3f}, {:.3f}]".format(
        *bootstrap_mean_ci(df[c], nb))} for c in ("p_dist_given_recon_missed", "p_dist_given_normal",
                                                    "pearson_normal", "spearman_normal",
                                                    "pearson_fraud", "spearman_fraud")])

    key = (f"Missed by recon but caught by distance: {int(total['all_dist_only'])} of {int(total['all_n'])} test frauds "
           f"({int(total['novel_dist_only'])} of them novel), pooled over {len(df)} runs.")
    text = "\n".join([
        "# E2 - complementarity (H2)", "", key, "",
        "H2 holds if P(dist flags | recon missed) is clearly above P(dist flags | normal) (random-flag baseline).", "",
        "## Regions of test frauds (pooled counts)", "", markdown_table(regions), "",
        "## Hybrid alerts on frauds by signal type (pooled counts)", "", markdown_table(alert_types), "",
        "## Statistics", "", markdown_table(stats), "",
    ])
    write_text(text, run_dir / "summary.md")
    print(text)


if __name__ == "__main__":
    main()
