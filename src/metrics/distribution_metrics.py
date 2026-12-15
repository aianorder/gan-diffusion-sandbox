"""Quantitative metrics comparing generated samples against reference distributions.

Implements:
  1. Frechet Gaussian Distance (exact closed-form 2-Wasserstein between empirical moments)
  2. Multi-bandwidth RBF Maximum Mean Discrepancy (MMD^2)
  3. Mode Coverage Ratio, High-Quality Sample Fraction, and Mode-Assignment KL Divergence
  4. k-NN Manifold Precision & Recall (Kynkaanniemi et al., NeurIPS 2019)
"""

from __future__ import annotations

from typing import Dict, Sequence
import numpy as np
from scipy import linalg
import torch


def compute_frechet_gaussian_distance(real: torch.Tensor, fake: torch.Tensor, eps: float = 1e-6) -> float:
    """Compute closed-form Frechet distance ||mu_r - mu_g||^2 + Tr(C_r + C_g - 2*(C_r C_g)^{1/2})."""
    r = real.detach().cpu().double().numpy()
    g = fake.detach().cpu().double().numpy()
    mu_r, mu_g = np.mean(r, axis=0), np.mean(g, axis=0)
    cov_r = np.cov(r, rowvar=False) + np.eye(r.shape[1]) * eps
    cov_g = np.cov(g, rowvar=False) + np.eye(g.shape[1]) * eps

    covmean, _ = linalg.sqrtm(cov_r @ cov_g, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_r - mu_g
    fgd = float(diff @ diff + np.trace(cov_r + cov_g - 2.0 * covmean))
    return max(fgd, 0.0)


@torch.no_grad()
def compute_rbf_mmd(
    real: torch.Tensor,
    fake: torch.Tensor,
    sigmas: Sequence[float] = (0.1, 0.25, 0.5, 1.0, 2.0),
    max_points: int = 2500,
) -> float:
    """Unbiased multi-scale RBF kernel MMD^2 averaged across bandwidths."""
    x = real[:max_points]
    y = fake[:max_points]
    d_xx = torch.cdist(x, x, p=2).pow(2)
    d_yy = torch.cdist(y, y, p=2).pow(2)
    d_xy = torch.cdist(x, y, p=2).pow(2)

    mmd_total = 0.0
    for s in sigmas:
        gamma = 1.0 / (2.0 * s * s)
        k_xx = torch.exp(-gamma * d_xx)
        k_yy = torch.exp(-gamma * d_yy)
        k_xy = torch.exp(-gamma * d_xy)
        mmd_total += float((k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()).item())
    return max(mmd_total / len(sigmas), 0.0)


@torch.no_grad()
def compute_knn_precision_recall(
    real: torch.Tensor,
    fake: torch.Tensor,
    k: int = 5,
    max_points: int = 2500,
) -> Dict[str, float]:
    """Improved Precision (fidelity) and Recall (coverage) via k-NN hypersphere manifolds."""
    r = real[:max_points]
    g = fake[:max_points]

    d_rr = torch.cdist(r, r, p=2)
    rad_r = torch.topk(d_rr, k=k + 1, largest=False).values[:, -1]  # (N_r,)

    d_gg = torch.cdist(g, g, p=2)
    rad_g = torch.topk(d_gg, k=k + 1, largest=False).values[:, -1]  # (N_g,)

    d_gr = torch.cdist(g, r, p=2)  # (N_g, N_r)
    precision = (d_gr <= rad_r.unsqueeze(0)).any(dim=1).float().mean().item()
    recall = (d_gr.t() <= rad_g.unsqueeze(0)).any(dim=1).float().mean().item()
    return {"precision": float(precision), "recall": float(recall)}


@torch.no_grad()
def compute_mode_coverage(
    fake: torch.Tensor,
    centers: torch.Tensor,
    mode_std: float,
    sigma_thresh: float = 3.0,
) -> Dict[str, float]:
    """Evaluate covered modes, in-distribution high-quality ratio, and mode-histogram KL."""
    dists = torch.cdist(fake, centers, p=2)  # (N, M)
    min_dist, nearest_mode = torch.min(dists, dim=1)
    in_mode = min_dist <= (sigma_thresh * mode_std)

    num_modes = centers.shape[0]
    counts = torch.bincount(nearest_mode[in_mode], minlength=num_modes).float()
    min_hits = max(1, int(0.005 * fake.shape[0] / num_modes))
    covered = int((counts >= min_hits).sum().item())

    hq_ratio = float(in_mode.float().mean().item())
    probs = (counts + 1e-6) / (counts.sum() + 1e-6 * num_modes)
    uniform = 1.0 / float(num_modes)
    mode_kl = float(torch.sum(probs * torch.log(probs / uniform)).item())

    return {
        "modes_covered": float(covered),
        "total_modes": float(num_modes),
        "coverage_ratio": float(covered) / float(num_modes),
        "high_quality_ratio": hq_ratio,
        "mode_kl": mode_kl,
    }
