"""
Data loading and rolling-origin time split.

- OpenML credit card fraud data (id 42175), sorted by `Time`.
- Features: V1..V28 + log1p(Amount). `Time` is used only for splitting and per-hour alerting.
- The feature scaler is fit on the train window of each fold only.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler

OPENML_ID = 42175
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
SPLITS = ("train", "val", "test")


def load_transactions(data_home="data"):
    """Return a DataFrame sorted by Time with columns Time, FEATURES, Class (Amount is log1p'd)."""
    Path(data_home).mkdir(parents=True, exist_ok=True)
    df = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto", data_home=str(data_home)).frame
    df = df[["Time"] + FEATURES + ["Class"]].copy()
    df[["Time"] + FEATURES] = df[["Time"] + FEATURES].astype(float)
    df["Amount"] = np.log1p(df["Amount"])
    df["Class"] = pd.to_numeric(df["Class"].astype(str)).astype(int)
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


@dataclass
class Fold:
    """One rolling-origin fold. X arrays are scaled with train-window statistics only."""
    index: int
    bounds: tuple
    X: dict = field(default_factory=dict)     # split -> (n, d) float32
    y: dict = field(default_factory=dict)     # split -> (n,) int
    time: dict = field(default_factory=dict)  # split -> (n,) seconds
    train_end_time: float = 0.0

    @property
    def name(self):
        return f"fold{self.index + 1}"

    @property
    def hours(self):
        return {s: np.floor(t / 3600.0).astype(int) for s, t in self.time.items()}

    def normals(self, split):
        return self.X[split][self.y[split] == 0]

    def frauds(self, split):
        return self.X[split][self.y[split] == 1]

    def summary(self):
        rows = []
        for s in SPLITS:
            t = self.time[s]
            rows.append({
                "fold": self.name, "split": s, "n": int(len(self.y[s])),
                "n_fraud": int(self.y[s].sum()), "fraud_rate": float(self.y[s].mean()),
                "start_hour": float(t.min() / 3600), "end_hour": float(t.max() / 3600),
            })
        return rows


def _boundary(times, pos):
    """Move a row boundary forward so that transactions with the same timestamp stay together."""
    n = len(times)
    pos = min(max(int(round(pos)), 1), n)
    while 0 < pos < n and times[pos] == times[pos - 1]:
        pos += 1
    return pos


def make_fold(df, index, bounds, max_train_normal=None, seed=0):
    times = df["Time"].to_numpy()
    n = len(df)
    a = _boundary(times, bounds[0] * n)
    b = _boundary(times, bounds[1] * n)
    c = _boundary(times, bounds[2] * n)
    idx = {"train": np.arange(0, a), "val": np.arange(a, b), "test": np.arange(b, c)}

    if max_train_normal is not None:
        tr = idx["train"]
        normal = tr[df["Class"].to_numpy()[tr] == 0]
        if len(normal) > max_train_normal:
            rng = np.random.default_rng(seed)
            keep = rng.choice(normal, size=max_train_normal, replace=False)
            idx["train"] = np.sort(np.concatenate([keep, tr[df["Class"].to_numpy()[tr] == 1]]))

    X_all = df[FEATURES].to_numpy()
    scaler = StandardScaler().fit(X_all[idx["train"]])
    fold = Fold(index=index, bounds=tuple(bounds), train_end_time=float(times[a - 1]))
    for s in SPLITS:
        fold.X[s] = scaler.transform(X_all[idx[s]]).astype(np.float32)
        fold.y[s] = df["Class"].to_numpy()[idx[s]].astype(int)
        fold.time[s] = times[idx[s]]
    return fold


def make_folds(df, cfg):
    fold_bounds = cfg["data"]["folds"]
    run = cfg.get("run_folds")
    indices = range(len(fold_bounds)) if run is None else run
    return [make_fold(df, i, fold_bounds[i], cfg["data"]["max_train_normal"]) for i in indices]


def drop_rows(fold, drop):
    """Copy of `fold` without the rows marked in drop[split] (bool masks). The scaler is unchanged."""
    out = Fold(index=fold.index, bounds=fold.bounds, train_end_time=fold.train_end_time)
    for s in SPLITS:
        keep = ~drop[s] if s in drop else np.ones(len(fold.y[s]), dtype=bool)
        out.X[s], out.y[s], out.time[s] = fold.X[s][keep], fold.y[s][keep], fold.time[s][keep]
    return out
