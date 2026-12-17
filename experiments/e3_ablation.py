"""
E3 - Ablation -> H3. PROJECT_PLAN.md section 7, E3.

Variants (each retrained per fold x seed):
  full                 default config
  no_contrast          lambda = 0 (normal-only VAE trained as long as the full model)
  margin_x{s}          margin_k scaled by s
  lambda_{l}           contrastive weight l (watch latent_trace for collapse)
  transformer          Transformer encoder instead of the MLP
Every variant is scored with recon only / dist only / hybrid, for all / familiar / novel test frauds.
H3: the hybrid beats both single scores of the full model with non-overlapping CIs.

Usage:
    python experiments/e3_ablation.py --quick
    python experiments/e3_ablation.py
    python experiments/e3_ablation.py --variants full no_contrast     # subset of variants
"""
import numpy as np
import pandas as pd

from common import Timer, parse_args, plot_style, similarity_subsets, setup
from src.metrics import bootstrap_mean_ci, evaluate_scores
from src.scoring import hybrid
from src.train import train_ours
from src.utils import markdown_table, save_json, write_text


def variants(cfg):
    e3, base_k, base_l = cfg["experiments"]["e3"], cfg["train"]["margin_k"], cfg["train"]["contrast_weight"]
    out = [("full", {}, {}), ("no_contrast", {}, {"contrast_weight": 0.0})]
    out += [(f"margin_x{s:g}", {}, {"margin_k": base_k * s}) for s in e3["margin_scales"] if s != 1.0]
    out += [(f"lambda_{l:g}", {}, {"contrast_weight": l}) for l in e3["contrast_weights"] if l != base_l]
    out += [("transformer", {"encoder": "transformer"}, {})]
    return out


def main():
    args = parse_args(__doc__, lambda p: p.add_argument("--variants", nargs="+", help="names of variants to run"))
    cfg, device, folds, novelty, run_dir = setup(args, "e3_ablation")
    todo = [v for v in variants(cfg) if not args.variants or v[0] in args.variants]
    ks, K = cfg["eval"]["recall_k"], cfg["eval"]["primary_k"]

    rows, info = [], {}
    for fold in folds:
        subsets = similarity_subsets(cfg, fold, novelty)
        hours = fold.hours["test"]
        for seed in cfg["seeds"]:
            for name, m_over, t_over in todo:
                print(f"\n== {fold.name} seed {seed} variant {name} ==")
                with Timer(name):
                    ours = train_ours(fold, cfg, seed, device, m_over, t_over)
                comps = ours.components["test"]
                score_types = {"recon": comps["recon"], "dist": comps["dist"], "hybrid": hybrid(comps, ours.dist_weight)}
                main_hist = [h for h in ours.history if h["stage"] == "main"]
                info[f"{fold.name}_seed{seed}_{name}"] = {
                    "dist_weight": ours.dist_weight, "best_epoch": ours.best_epoch, "margin": ours.margin,
                    "latent_trace": [h["latent_trace"] for h in main_hist]}
                for stype, s in score_types.items():
                    res, _ = evaluate_scores(fold.y["test"], s, hours, subsets, ks)
                    for subset, metrics in res.items():
                        rows.append({"fold": fold.name, "seed": seed, "variant": name, "score": stype,
                                     "subset": subset, "auprc": metrics["auprc"],
                                     f"recall@{K}": metrics[f"recall@{K}"],
                                     "latent_trace": main_hist[ours.best_epoch - 1]["latent_trace"],
                                     "dist_weight": ours.dist_weight})
                pd.DataFrame(rows).to_csv(run_dir / "ablation_runs.csv", index=False, encoding="utf-8")
                save_json(info, run_dir / "variant_info.json")

    df = pd.DataFrame(rows)
    nb = cfg["eval"]["n_bootstrap"]

    def fmt(v):
        m, lo, hi = bootstrap_mean_ci(v, nb)
        return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"

    table = []
    for (variant, stype), g in df.groupby(["variant", "score"], sort=False):
        row = {"variant": variant, "score": stype}
        for subset in ("all", "familiar", "novel"):
            gs = g[g.subset == subset]
            row[f"{subset} AUPRC"] = fmt(gs["auprc"])
            row[f"{subset} R@{K}"] = fmt(gs[f"recall@{K}"])
        row["latent trace"] = f"{g['latent_trace'].mean():.3g}"
        table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(run_dir / "table_ablation.csv", index=False, encoding="utf-8")

    # H3 check on the full model: hybrid vs each single score, paired by run
    h3 = []
    full = df[(df.variant == "full") & (df.subset == "all")].sort_values(["fold", "seed"])
    if len(full):
        hyb = full[full.score == "hybrid"]["auprc"].to_numpy()
        for single in ("recon", "dist"):
            diff = hyb - full[full.score == single]["auprc"].to_numpy()
            m, lo, hi = bootstrap_mean_ci(diff, nb)
            h3.append({"comparison": f"hybrid - {single} (AUPRC, all)", "diff [95% CI]": f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                       "runs hybrid better": f"{int((diff > 0).sum())}/{len(diff)}"})
    h3 = pd.DataFrame(h3)

    plt = plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for variant, g in df[df.score == "hybrid"].groupby("variant", sort=False):
        traces = [v["latent_trace"] for k, v in info.items() if k.endswith(f"_{variant}")]
        longest = max(len(t) for t in traces)
        mean = np.nanmean([t + [np.nan] * (longest - len(t)) for t in traces], axis=0)
        ax.plot(np.arange(1, longest + 1), mean, "o-", label=variant, markersize=3)
    ax.set_yscale("log")
    ax.set(xlabel="main-stage epoch", ylabel="trace of normal latent covariance",
           title="Collapse monitor (falling to ~0 = collapse)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(run_dir / "fig_collapse_monitor.png")
    plt.close(fig)

    text = "\n".join([
        "# E3 - ablation (H3)", "",
        "Mean over folds x seeds [bootstrap 95% CI over runs]. familiar / novel = similarity split "
        f"{cfg['novelty']['split']['definition']}, P{cfg['novelty']['split']['percentile']}.", "",
        markdown_table(table), "",
        "## H3: hybrid vs single scores (full model, paired by run)", "",
        markdown_table(h3) if len(h3) else "(full variant not run)", "",
        "Figure: fig_collapse_monitor.png",
    ])
    write_text(text + "\n", run_dir / "summary.md")
    print(text)


if __name__ == "__main__":
    main()
