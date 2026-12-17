"""
Training of the proposed model (PROJECT_PLAN.md section 3.3).

1. warm-up : normal-only reconstruction + KL
2. center c and margin m from the warm-up model (train normals), then frozen
3. main   : + center-based contrastive loss, `frauds_per_batch` labelled train frauds per batch,
            early stopping on the val AUPRC of the hybrid score (w re-selected on val every epoch)
4. scores : Ledoit-Wolf latent Gaussian on train normals, standardisation on val normals
"""
import copy
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch

from src.models.losses import total_loss
from src.models.vae import build_vae
from src.scoring import ScoreModel, encode_and_reconstruct, fit_score_model, select_dist_weight
from src.utils import seed_everything


def iterate_batches(X_normal, X_fraud, batch_size, frauds_per_batch, gen, mask_ratio=0.0):
    """
    One pass over the train normals. Each batch gets `frauds_per_batch` train frauds drawn without
    replacement within the batch (frauds repeat across batches). Yields (x, labels) on X_normal's device.
    """
    device = X_normal.device
    perm = torch.randperm(len(X_normal), generator=gen).to(device)
    use_frauds = frauds_per_batch > 0 and X_fraud is not None and len(X_fraud) > 0
    for start in range(0, len(X_normal), batch_size):
        x = X_normal[perm[start:start + batch_size]]
        y = torch.zeros(len(x), dtype=torch.long, device=device)
        if use_frauds:
            fidx = torch.randperm(len(X_fraud), generator=gen)[:frauds_per_batch].to(device)
            xf = X_fraud[fidx]
            if mask_ratio > 0:
                mask = (torch.rand(xf.shape, generator=gen) < mask_ratio).to(device)
                xf = xf.masked_fill(mask, 0.0)  # 0 = train mean after scaling
            x = torch.cat([x, xf])
            y = torch.cat([y, torch.ones(len(xf), dtype=torch.long, device=device)])
        yield x, y


def run_epoch(model, optimizer, X_normal, X_fraud, tcfg, gen, contrast_weight=0.0, center=None, margin=None):
    model.train()
    fpb = tcfg["frauds_per_batch"] if contrast_weight > 0 else 0
    sums, n = defaultdict(float), 0
    for x, y in iterate_batches(X_normal, X_fraud, tcfg["batch_size"], fpb, gen, tcfg["aug_mask_ratio"]):
        recon_x, mu, logvar = model(x)
        loss, parts = total_loss(recon_x, x, mu, logvar, y, tcfg["kl_weight"], contrast_weight, center, margin)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for k, v in parts.items():
            sums[k] += v
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def center_and_margin(model, X_train_normal, device, percentile, k, batch_size=8192):
    mu, _ = encode_and_reconstruct(model, X_train_normal, device, batch_size)
    center = mu.mean(axis=0)
    dist = np.linalg.norm(mu - center, axis=1)
    return center, float(k * np.percentile(dist, percentile))


@dataclass
class OursResult:
    model: torch.nn.Module
    score_model: ScoreModel
    dist_weight: float
    val_auprc_by_weight: dict
    center: np.ndarray
    margin: float
    best_epoch: int
    history: list = field(default_factory=list)
    components: dict = field(default_factory=dict)     # split -> {"recon", "dist"} (standardised)
    warmup_recon: dict = field(default_factory=dict)   # split -> raw recon error of the warm-up model


def train_ours(fold, cfg, seed, device, model_overrides=None, train_overrides=None,
               component_splits=("val", "test"), log=print):
    mcfg = {**cfg["model"], **(model_overrides or {})}
    tcfg = {**cfg["train"], **(train_overrides or {})}
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    ebs = tcfg["eval_batch_size"]

    X_tr_n, X_va_n = fold.normals("train"), fold.normals("val")
    Xn = torch.as_tensor(X_tr_n, device=device)
    Xf = torch.as_tensor(fold.frauds("train"), device=device)
    model = build_vae(Xn.shape[1], mcfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    history = []

    # 1. warm-up
    for epoch in range(1, tcfg["warmup_epochs"] + 1):
        parts = run_epoch(model, optimizer, Xn, Xf, tcfg, gen)
        history.append({"stage": "warmup", "epoch": epoch, **parts})
    warmup_recon = {s: encode_and_reconstruct(model, fold.X[s], device, ebs)[1] for s in ("val", "test")}

    # 2. center and margin (frozen afterwards)
    center_np, margin = center_and_margin(model, X_tr_n, device, tcfg["margin_percentile"], tcfg["margin_k"], ebs)
    center = torch.as_tensor(center_np, dtype=torch.float32, device=device)
    lam = tcfg["contrast_weight"]

    # 3. main stage with early stopping on val AUPRC of the hybrid score
    best = {"auprc": -np.inf, "epoch": 0}
    bad = 0
    for epoch in range(1, tcfg["max_epochs"] + 1):
        parts = run_epoch(model, optimizer, Xn, Xf, tcfg, gen, lam, center, margin)
        sm = fit_score_model(model, X_tr_n, X_va_n, device, ebs)
        w, auprcs = select_dist_weight(sm.components(model, fold.X["val"], device, ebs), fold.y["val"],
                                       cfg["scoring"]["dist_weight_candidates"])
        history.append({"stage": "main", "epoch": epoch, **parts, "dist_weight": w, "val_auprc": auprcs[w],
                        "val_auprc_recon": auprcs.get(0.0, float("nan")),
                        "latent_trace": float(np.trace(np.linalg.inv(sm.precision)))})
        log(f"    epoch {epoch:2d}  loss {parts['recon']:.3f}/{parts['kl']:.3f}"
            f"  val AUPRC {auprcs[w]:.4f} (w={w})")
        if auprcs[w] > best["auprc"]:
            best = {"auprc": auprcs[w], "epoch": epoch, "state": copy.deepcopy(model.state_dict()),
                    "w": w, "auprcs": auprcs, "sm": sm}
            bad = 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break

    model.load_state_dict(best["state"])
    sm = best["sm"]
    components = {s: sm.components(model, fold.X[s], device, ebs) for s in component_splits}
    return OursResult(model=model, score_model=sm, dist_weight=best["w"], val_auprc_by_weight=best["auprcs"],
                      center=center_np, margin=margin, best_epoch=best["epoch"], history=history,
                      components=components, warmup_recon=warmup_recon)


def warmup_recon_curve(fold, cfg, seed, device, hidden_dims, latent_dim, checkpoints):
    """E1: train the warm-up VAE only and return raw recon errors on val/test at each checkpoint epoch."""
    tcfg = cfg["train"]
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    Xn = torch.as_tensor(fold.normals("train"), device=device)
    model = build_vae(Xn.shape[1], cfg["model"], hidden_dims=hidden_dims, latent_dim=latent_dim,
                      encoder="mlp").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    out = {}
    for epoch in range(1, max(checkpoints) + 1):
        run_epoch(model, optimizer, Xn, None, tcfg, gen)
        if epoch in checkpoints:
            out[epoch] = {s: encode_and_reconstruct(model, fold.X[s], device, tcfg["eval_batch_size"])[1]
                          for s in ("val", "test")}
    return out
