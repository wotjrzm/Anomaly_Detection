"""
Baselines (PROJECT_PLAN.md section 6). Every function returns {"val": scores, "test": scores, "params": {...}}
with higher score = more anomalous. Hyper-parameters are chosen on val AUPRC only.

| group           | model                | fraud labels |
| unsupervised    | Isolation Forest     | no  (train normals only) |
| unsupervised    | ECOD (pyod)          | no  (train normals only) |
| semi-supervised | Deep SAD             | yes |
| supervised      | Logistic Regression  | yes |
| supervised      | LightGBM             | yes |
| combination     | LightGBM + our 2 scores as extra features | yes |

(The "VAE reconstruction only" baseline is the warm-up model, produced by src.train.train_ours.)
"""
import copy
import inspect
import itertools

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.models.vae import mlp
from src.train import iterate_batches
from src.utils import seed_everything


def _val_auprc(y, s):
    return float(average_precision_score(y, s))


# ---------------------------------------------------------------- unsupervised
def isolation_forest(fold, cfg, seed):
    model = IsolationForest(n_estimators=cfg["baselines"]["iforest"]["n_estimators"], random_state=seed, n_jobs=-1)
    model.fit(fold.normals("train"))
    return {s: -model.score_samples(fold.X[s]) for s in ("val", "test")} | {"params": {}}


def ecod(fold, cfg, seed):
    from pyod.models.ecod import ECOD  # deterministic, no hyper-parameters
    model = ECOD().fit(fold.normals("train"))
    return {s: model.decision_function(fold.X[s]) for s in ("val", "test")} | {"params": {}}


# ---------------------------------------------------------------- supervised
def _logreg(c):
    # scikit-learn >= 1.10 deprecates C in favour of alpha = 1 / C
    probe = LogisticRegression()
    if "alpha" in probe.get_params():
        return LogisticRegression(alpha=1.0 / c, max_iter=2000, class_weight="balanced")
    return LogisticRegression(C=c, max_iter=2000, class_weight="balanced")


def logistic_regression(fold, cfg, seed):
    best = None
    for c in cfg["baselines"]["logreg"]["C"]:
        model = _logreg(c).fit(fold.X["train"], fold.y["train"])
        auprc = _val_auprc(fold.y["val"], model.decision_function(fold.X["val"]))
        if best is None or auprc > best[0]:
            best = (auprc, c, model)
    _, c, model = best
    return {s: model.decision_function(fold.X[s]) for s in ("val", "test")} | {"params": {"C": c}}


def lightgbm(fold, cfg, seed, extra=None):
    """
    Grid over num_leaves x min_child_samples; number of trees by early stopping on val AUPRC.
    `extra`: optional {split: (n, f) array} appended to the features (combination model).
    Scores are raw margins (no sigmoid saturation ties).
    """
    import lightgbm as lgb
    p = cfg["baselines"]["lightgbm"]
    X = {s: fold.X[s] if extra is None else np.hstack([fold.X[s], extra[s]]) for s in ("train", "val", "test")}
    best = None
    grid = p["grid"]
    for num_leaves, min_child in itertools.product(grid["num_leaves"], grid["min_child_samples"]):
        model = lgb.LGBMClassifier(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=num_leaves,
            min_child_samples=min_child, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=seed, verbose=-1, metric="average_precision")
        # lightgbm >= 4.7 renames eval_set to eval_X / eval_y
        if "eval_X" in inspect.signature(model.fit).parameters:
            eval_kwargs = {"eval_X": (X["val"],), "eval_y": (fold.y["val"],)}
        else:
            eval_kwargs = {"eval_set": [(X["val"], fold.y["val"])]}
        model.fit(X["train"], fold.y["train"], **eval_kwargs,
                  callbacks=[lgb.early_stopping(p["early_stopping_rounds"], first_metric_only=True, verbose=False)])
        auprc = _val_auprc(fold.y["val"], model.predict(X["val"], raw_score=True))
        if best is None or auprc > best[0]:
            best = (auprc, {"num_leaves": num_leaves, "min_child_samples": min_child,
                            "n_trees": int(model.best_iteration_ or p["n_estimators"])}, model)
    _, params, model = best
    return {s: model.predict(X[s], raw_score=True) for s in ("val", "test")} | {"params": params}


# ---------------------------------------------------------------- semi-supervised: Deep SAD
class _BiasFreeAE(torch.nn.Module):
    """Deep SAD needs a bias-free network so the hypersphere cannot collapse to a constant."""

    def __init__(self, input_dim, hidden_dims, latent_dim):
        super().__init__()
        self.encoder = mlp([input_dim] + list(hidden_dims) + [latent_dim], bias=False, last_activation=False)
        self.decoder = mlp([latent_dim] + list(hidden_dims)[::-1] + [input_dim], bias=False, last_activation=False)


def deep_sad(fold, cfg, seed, device):
    """
    Ruff et al., "Deep Semi-Supervised Anomaly Detection", ICLR 2020.
    Pre-train an autoencoder on train normals, fix c = mean embedding, then minimise
    ||phi(x) - c||^2 for normals and eta * (||phi(x) - c||^2)^-1 for labelled frauds.
    Same encoder sizes, batch composition, epochs and early stopping as our model.
    """
    tcfg, p = cfg["train"], cfg["baselines"]["deep_sad"]
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    Xn = torch.as_tensor(fold.normals("train"), device=device)
    Xf = torch.as_tensor(fold.frauds("train"), device=device)
    net = _BiasFreeAE(Xn.shape[1], cfg["model"]["hidden_dims"], cfg["model"]["latent_dim"]).to(device)

    # autoencoder pre-training on normals
    opt = torch.optim.Adam(net.parameters(), lr=tcfg["lr"], weight_decay=1e-6)
    for _ in range(p["pretrain_epochs"]):
        for x, _ in iterate_batches(Xn, None, tcfg["batch_size"], 0, gen):
            loss = (net.decoder(net.encoder(x)) - x).pow(2).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def embed(X):
        net.eval()
        return torch.cat([net.encoder(torch.as_tensor(X[i:i + tcfg["eval_batch_size"]], device=device))
                          for i in range(0, len(X), tcfg["eval_batch_size"])])

    c = embed(fold.normals("train")).mean(dim=0)
    eps = 0.1
    c[(c.abs() < eps) & (c < 0)] = -eps
    c[(c.abs() < eps) & (c >= 0)] = eps

    def score(X):
        return (embed(X) - c).pow(2).sum(dim=1).double().cpu().numpy()

    opt = torch.optim.Adam(net.encoder.parameters(), lr=tcfg["lr"], weight_decay=1e-6)
    best, bad = (-np.inf, None, 0), 0
    for epoch in range(1, tcfg["max_epochs"] + 1):
        net.train()
        for x, y in iterate_batches(Xn, Xf, tcfg["batch_size"], tcfg["frauds_per_batch"], gen, tcfg["aug_mask_ratio"]):
            d2 = (net.encoder(x) - c).pow(2).sum(dim=1)
            loss = torch.where(y == 0, d2, p["eta"] / (d2 + 1e-6)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        auprc = _val_auprc(fold.y["val"], score(fold.X["val"]))
        if auprc > best[0]:
            best, bad = (auprc, copy.deepcopy(net.state_dict()), epoch), 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    net.load_state_dict(best[1])
    return {s: score(fold.X[s]) for s in ("val", "test")} | {"params": {"epoch": best[2]}}
