"""
E1 - Reconstruction leak -> H1. PROJECT_PLAN.md section 7, E1.

A warm-up VAE (normal-only recon + KL) is trained for every capacity setting
(latent dim x hidden sizes x epochs). A test fraud "leaks" when its reconstruction error is below the
P`leak_percentile` of the val normals' errors. Reported per capacity for all / familiar / novel frauds,
together with the reconstruction-error AUPRC.

Usage:
    python experiments/e1_recon_leak.py --quick
    python experiments/e1_recon_leak.py
"""
import numpy as np
import pandas as pd

from common import Timer, parse_args, plot_style, similarity_subsets, setup
from src.metrics import bootstrap_mean_ci, subset_auprc
from src.train import warmup_recon_curve
from src.utils import markdown_table, write_text


def main():
    args = parse_args(__doc__)
    cfg, device, folds, novelty, run_dir = setup(args, "e1_recon_leak")
    e1 = cfg["experiments"]["e1"]
    pct = cfg["eval"]["leak_percentile"]

    rows = []
    for fold in folds:
        subsets = similarity_subsets(cfg, fold, novelty)
        y_val, y_test = fold.y["val"], fold.y["test"]
        for seed in cfg["seeds"]:
            for hidden in e1["hidden_options"]:
                for latent in e1["latent_dims"]:
                    with Timer(f"{fold.name} seed {seed} hidden {hidden} latent {latent}"):
                        curve = warmup_recon_curve(fold, cfg, seed, device, hidden, latent, e1["epoch_checkpoints"])
                    for epoch, rec in curve.items():
                        thr = np.percentile(rec["val"][y_val == 0], pct)
                        row = {"fold": fold.name, "seed": seed, "hidden": "x".join(map(str, hidden)),
                               "latent_dim": latent, "epoch": epoch, "threshold": float(thr)}
                        for name, mask in subsets.items():
                            row[f"leak_{name}"] = float((rec["test"][mask] < thr).mean()) if mask.any() else np.nan
                            row[f"auprc_{name}"] = subset_auprc(y_test, rec["test"], mask)
                            row[f"n_{name}"] = int(mask.sum())
                        rows.append(row)
                        pd.DataFrame(rows).to_csv(run_dir / "leak_runs.csv", index=False, encoding="utf-8")

    df = pd.DataFrame(rows)
    nb = cfg["eval"]["n_bootstrap"]
    summary = []
    for (hidden, latent, epoch), g in df.groupby(["hidden", "latent_dim", "epoch"]):
        row = {"hidden": hidden, "latent_dim": latent, "epoch": epoch}
        for col in ("leak_all", "leak_familiar", "leak_novel", "auprc_all", "auprc_novel"):
            m, lo, hi = bootstrap_mean_ci(g[col], nb)
            row[col] = f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(run_dir / "table_leak.csv", index=False, encoding="utf-8")

    # Spearman correlation between capacity and leak (H1: leak grows with capacity)
    trend = {f"spearman(leak_all, {c})": float(df[["leak_all", c]].corr(method="spearman").iloc[0, 1])
             for c in ("latent_dim", "epoch")}

    plt = plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    means = df.groupby(["hidden", "epoch", "latent_dim"])[["leak_all", "leak_novel", "auprc_all"]].mean().reset_index()
    for (hidden, epoch), g in means.groupby(["hidden", "epoch"]):
        label = f"hidden {hidden}, {epoch} ep"
        axes[0].plot(g["latent_dim"], g["leak_all"], "o-", label=label)
        axes[1].plot(g["latent_dim"], g["auprc_all"], "o-", label=label)
    for ax, ylabel, title in ((axes[0], f"leak ratio (recon < val-normal P{pct})", "Reconstruction leak of test frauds"),
                              (axes[1], "recon-error AUPRC", "Recon-only detection")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(df["latent_dim"].unique()), [str(v) for v in sorted(df["latent_dim"].unique())])
        ax.set(xlabel="latent dim", ylabel=ylabel, title=title)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "fig_recon_leak.png")
    plt.close(fig)

    text = "\n".join([
        "# E1 - reconstruction leak (H1)", "",
        f"Leak = share of test frauds whose reconstruction error is below P{pct} of val normals.",
        "Mean over folds x seeds [bootstrap 95% CI].", "",
        markdown_table(summary), "",
        "Capacity trend: " + ", ".join(f"{k} = {v:.3f}" for k, v in trend.items()), "",
        "Figure: fig_recon_leak.png",
    ])
    write_text(text + "\n", run_dir / "summary.md")
    print(text)


if __name__ == "__main__":
    main()
