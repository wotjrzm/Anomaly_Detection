"""Shared setup for the experiment scripts: CLI, config, folds, novelty split, run directory."""
import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data import load_transactions, make_folds  # noqa: E402
from src.novelty import compute_novelty, novelty_counts  # noqa: E402
from src.utils import (DEFAULT_CONFIG, get_device, load_config, load_yaml_or_none, make_run_dir,  # noqa: E402
                       save_yaml)

BLUE, ORANGE, GRAY, GREEN, RED, PURPLE = "#257de0", "#f47230", "#9aa0a6", "#2ca02c", "#d62728", "#8e44ad"


def parse_args(description, extra=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--quick", action="store_true", help="small smoke test (1 fold, 1 seed, few epochs)")
    parser.add_argument("--seeds", type=int, nargs="+", help="override the seeds in the config")
    parser.add_argument("--folds", type=int, nargs="+", help="fold indices (0-based) to run")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--data-home", type=Path, default=None)
    if extra:
        extra(parser)
    return parser.parse_args()


def setup(args, experiment, resume_dir=None):
    """Load config, data, folds and novelty split; create (or reuse, with resume_dir) the run folder."""
    if resume_dir is not None:
        cfg = load_yaml_or_none(Path(resume_dir) / "config.yaml")
        if cfg is None:
            raise SystemExit(f"No config.yaml in {resume_dir}")
        run_dir = Path(resume_dir)
    else:
        cfg = load_config(args.config, quick=args.quick)
    # --seeds / --folds also apply when resuming, so one folder can be filled over several sessions
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.folds is not None:
        cfg["run_folds"] = args.folds
    if args.data_home is not None:
        cfg["data"]["data_home"] = str(args.data_home)
    if resume_dir is None:
        run_dir = make_run_dir(args.results_dir, experiment, quick=args.quick)
        save_yaml(cfg, run_dir / "config.yaml")

    device = get_device()
    print(f"[{experiment}] device={device}  output={run_dir}")

    df = load_transactions(cfg["data"]["data_home"])
    folds = make_folds(df, cfg)
    novelty = {f.name: compute_novelty(f, cfg["novelty"]["knn_k"], cfg["novelty"]["exclude_hours"]) for f in folds}

    fold_rows = [r for f in folds for r in f.summary()]
    nov_rows = [r for f in folds for r in novelty_counts(f, novelty[f.name], cfg["novelty"]["percentiles"])]
    pd.DataFrame(fold_rows).to_csv(run_dir / "fold_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(nov_rows).to_csv(run_dir / "novelty_counts.csv", index=False, encoding="utf-8")
    print(pd.DataFrame(fold_rows).to_string(index=False))
    nov = pd.DataFrame(nov_rows)
    print(nov.pivot_table(index=["definition", "percentile"], columns="fold", values="n_novel").to_string())

    prim = cfg["novelty"]["split"]
    for f in folds:
        n_novel = int(novelty[f.name].novel_mask(prim["definition"], prim["percentile"]).sum())
        flag = "  <-- below eval.min_novel_frauds, use pooled results" if n_novel < cfg["eval"]["min_novel_frauds"] else ""
        print(f"  {f.name}: novel test frauds ({prim['definition']}, P{prim['percentile']}) = {n_novel}{flag}")
    return cfg, device, folds, novelty, run_dir


def similarity_subsets(cfg, fold, novelty):
    prim = cfg["novelty"]["split"]
    return novelty[fold.name].subsets(prim["definition"], prim["percentile"], len(fold.y["test"]))


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        print(f"  {self.label}: {time.time() - self.start:.1f}s")


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.axisbelow": True, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
    return plt
