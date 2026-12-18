"""
Anomaly scores of the VAE (PROJECT_PLAN.md section 3.3, steps 4-5).

- recon: mean absolute reconstruction error of decode(mu) (deterministic)
- dist : Mahalanobis distance of mu from the train-normal latent Gaussian (Ledoit-Wolf covariance)
- both are standardised with val-normal mean/std, then hybrid = z_recon + w * z_dist,
  with w chosen on val AUPRC.
"""
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score


@torch.no_grad()
def encode_and_reconstruct(model, X, device, batch_size=8192):
    """Returns (mu (n, latent) float64, recon_error (n,) float64)."""
    model.eval()
    mus, errs = [], []
    for start in range(0, len(X), batch_size):
        x = torch.as_tensor(X[start:start + batch_size], device=device)
        mu, _ = model.encode(x)
        errs.append(torch.abs(x - model.decode(mu)).mean(dim=1).double().cpu().numpy())
        mus.append(mu.double().cpu().numpy())
    return np.concatenate(mus), np.concatenate(errs)


def mahalanobis(mu, location, precision):
    diff = mu - location
    return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", diff, precision, diff), 0, None))


@dataclass
class ScoreModel:
    """Everything needed to turn a trained VAE into standardised anomaly scores."""
    location: np.ndarray
    precision: np.ndarray
    recon_mean: float
    recon_std: float
    dist_mean: float
    dist_std: float

    def raw(self, model, X, device, batch_size=8192):
        mu, recon = encode_and_reconstruct(model, X, device, batch_size)
        return {"recon": recon, "dist": mahalanobis(mu, self.location, self.precision)}

    def standardize(self, raw):
        return {"recon": (raw["recon"] - self.recon_mean) / self.recon_std,
                "dist": (raw["dist"] - self.dist_mean) / self.dist_std}

    def components(self, model, X, device, batch_size=8192):
        return self.standardize(self.raw(model, X, device, batch_size))


def fit_score_model(model, X_train_normal, X_val_normal, device, batch_size=8192):
    mu_train, _ = encode_and_reconstruct(model, X_train_normal, device, batch_size)
    lw = LedoitWolf().fit(mu_train)
    mu_val, recon_val = encode_and_reconstruct(model, X_val_normal, device, batch_size)
    dist_val = mahalanobis(mu_val, lw.location_, lw.precision_)
    return ScoreModel(
        location=lw.location_, precision=lw.precision_,
        recon_mean=float(recon_val.mean()), recon_std=float(max(recon_val.std(), 1e-12)),
        dist_mean=float(dist_val.mean()), dist_std=float(max(dist_val.std(), 1e-12)),
    )


def hybrid(components, w):
    return components["recon"] + w * components["dist"]


def select_dist_weight(val_components, y_val, candidates):
    """Returns (best w, {w: val AUPRC})."""
    auprc = {float(w): float(average_precision_score(y_val, hybrid(val_components, w))) for w in candidates}
    return max(auprc, key=auprc.get), auprc
