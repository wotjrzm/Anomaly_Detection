"""
Loss (PROJECT_PLAN.md section 3.2):

    L = mean_{i in N} ||x_i - x_hat_i||_1 + beta * mean_{i in N} KL_i
        + lambda * [ mean_{i in N} ||mu_i - c||^2 + mean_{j in F} max(0, m - ||mu_j - c||)^2 ]

N = normal rows of the batch, F = labelled fraud rows. Frauds never enter the reconstruction or KL
terms: they only mark where the normal region must end. A fraud already outside the margin adds no
loss, so repeated frauds are not memorised.
"""
import torch


def normal_recon_kl(recon_x, x, mu, logvar, normal):
    if normal.sum() == 0:
        zero = x.new_zeros(())
        return zero, zero
    recon = torch.abs(x[normal] - recon_x[normal]).sum(dim=1).mean()
    kl = (-0.5 * (1 + logvar[normal] - mu[normal].pow(2) - logvar[normal].exp()).sum(dim=1)).mean()
    return recon, kl


def center_contrastive(mu, normal, center, margin):
    dist = torch.linalg.norm(mu - center, dim=1)
    pull = dist[normal].pow(2).mean() if normal.any() else mu.new_zeros(())
    fraud = ~normal
    push = torch.clamp(margin - dist[fraud], min=0).pow(2).mean() if fraud.any() else mu.new_zeros(())
    return pull, push


def total_loss(recon_x, x, mu, logvar, labels, kl_weight, contrast_weight=0.0, center=None, margin=None):
    normal = labels == 0
    recon, kl = normal_recon_kl(recon_x, x, mu, logvar, normal)
    loss = recon + kl_weight * kl
    parts = {"recon": recon.item(), "kl": kl.item()}
    if contrast_weight > 0 and center is not None:
        pull, push = center_contrastive(mu, normal, center, margin)
        loss = loss + contrast_weight * (pull + push)
        parts.update(pull=pull.item(), push=push.item())
    return loss, parts
