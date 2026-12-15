"""Multimodal benchmark distributions with exact mode centers for mode-collapse diagnostics."""

from __future__ import annotations

import math
from typing import Optional, Tuple
import torch


def get_mode_centers(name: str, device: torch.device | str = "cpu") -> Tuple[Optional[torch.Tensor], float]:
    """Return (centers, mode_std) for mixture-of-Gaussians benchmarks, or (None, 0.0) for continuous manifolds."""
    if name == "8gaussians":
        radius = 2.0
        angles = [i * (2.0 * math.pi / 8.0) for i in range(8)]
        centers = torch.tensor([[radius * math.cos(a), radius * math.sin(a)] for a in angles], device=device)
        return centers, 0.12
    if name == "25grid":
        coords = torch.linspace(-2.0, 2.0, steps=5, device=device)
        gx, gy = torch.meshgrid(coords, coords, indexing="ij")
        centers = torch.stack([gx.flatten(), gy.flatten()], dim=-1)
        return centers, 0.08
    return None, 0.0


def sample_real_distribution(
    name: str,
    n_samples: int,
    device: torch.device | str = "cpu",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Draw `n_samples` 2D points from a named multimodal benchmark distribution."""
    if name in ("8gaussians", "25grid"):
        centers, std = get_mode_centers(name, device=device)
        assert centers is not None
        idx = torch.randint(0, centers.shape[0], (n_samples,), generator=generator, device=device)
        noise = torch.randn((n_samples, 2), generator=generator, device=device) * std
        return centers[idx] + noise

    if name == "swissroll":
        u = torch.rand((n_samples,), generator=generator, device=device)
        t = 1.5 * math.pi * (1.0 + 2.0 * u)
        x = t * torch.cos(t) / 6.5
        y = t * torch.sin(t) / 6.5
        noise = 0.04 * torch.randn((n_samples, 2), generator=generator, device=device)
        return torch.stack([x, y], dim=-1) + noise

    if name == "checkerboard":
        x1 = torch.rand((n_samples,), generator=generator, device=device) * 4.0 - 2.0
        r = torch.rand((n_samples,), generator=generator, device=device)
        parity = torch.floor(x1) % 2
        x2 = r - torch.randint(0, 2, (n_samples,), generator=generator, device=device).float() * 2.0 + parity
        return torch.stack([x1, x2], dim=-1)

    raise ValueError(f"Unknown dataset name: {name!r}")
