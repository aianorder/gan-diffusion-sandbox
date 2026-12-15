#!/usr/bin/env python3
"""Evaluate GAN and Diffusion checkpoints side-by-side on FGD, MMD, Precision/Recall, and Mode Coverage."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic_manifolds import get_mode_centers, sample_real_distribution
from src.metrics.distribution_metrics import (
    compute_frechet_gaussian_distance,
    compute_knn_precision_recall,
    compute_mode_coverage,
    compute_rbf_mmd,
)
from src.models.diffusion_ddpm_ddim import DenoisingDiffusionModel
from src.models.gan_generators import ResMLPGenerator


def _report_row(label: str, real: torch.Tensor, fake: torch.Tensor, centers, mode_std: float) -> None:
    fgd = compute_frechet_gaussian_distance(real, fake)
    mmd = compute_rbf_mmd(real, fake)
    pr = compute_knn_precision_recall(real, fake, k=5)
    line = f"  {label:20s} | FGD={fgd:7.4f} | MMD^2={mmd:7.5f} | Prec={pr['precision']:.3f} | Rec={pr['recall']:.3f}"
    if centers is not None:
        mc = compute_mode_coverage(fake, centers, mode_std)
        line += f" | Modes={int(mc['modes_covered']):2d}/{int(mc['total_modes']):2d} | HQ={mc['high_quality_ratio']:.3f} | KL={mc['mode_kl']:.4f}"
    print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained GAN and Diffusion checkpoints.")
    parser.add_argument("--dataset", type=str, default="25grid", choices=["8gaussians", "25grid", "swissroll", "checkerboard"])
    parser.add_argument("--gan-ckpt", type=Path, default=None)
    parser.add_argument("--diff-ckpt", type=Path, default=None)
    parser.add_argument("--ddim-steps", type=int, nargs="+", default=[4, 8, 16, 50])
    parser.add_argument("--num-samples", type=int, default=5000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = sample_real_distribution(args.dataset, args.num_samples, device=device)
    centers, mode_std = get_mode_centers(args.dataset, device=device)

    print(f"[eval] dataset={args.dataset} | eval_samples={args.num_samples}")

    if args.gan_ckpt is not None and args.gan_ckpt.exists():
        g_ckpt = torch.load(args.gan_ckpt, map_location=device)
        gen = ResMLPGenerator(
            latent_dim=int(g_ckpt.get("latent_dim", 32)),
            data_dim=2,
            hidden_dim=int(g_ckpt.get("hidden_dim", 256)),
        ).to(device).eval()
        gen.load_state_dict(g_ckpt["state_dict"])
        fake_gan = gen.sample(args.num_samples, device)
        _report_row(f"GAN ({g_ckpt.get('objective', 'ckpt')}, 1 NFE)", real, fake_gan, centers, mode_std)

    if args.diff_ckpt is not None and args.diff_ckpt.exists():
        d_ckpt = torch.load(args.diff_ckpt, map_location=device)
        diff = DenoisingDiffusionModel(
            data_dim=2,
            hidden_dim=int(d_ckpt.get("hidden_dim", 256)),
            num_timesteps=int(d_ckpt.get("timesteps", 100)),
            schedule=str(d_ckpt.get("schedule", "cosine")),
        ).to(device).eval()
        diff.load_state_dict(d_ckpt["state_dict"])

        for s in args.ddim_steps:
            fake_ddim = diff.sample_ddim(args.num_samples, device, steps=s, eta=0.0)
            _report_row(f"DDIM ({s:2d} NFE, eta=0)", real, fake_ddim, centers, mode_std)
        fake_ddpm = diff.sample_ddpm(args.num_samples, device)
        _report_row(f"DDPM ({diff.num_timesteps} NFE)", real, fake_ddpm, centers, mode_std)


if __name__ == "__main__":
    main()
