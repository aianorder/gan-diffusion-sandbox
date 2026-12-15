"""Residual MLP Generator and WGAN-GP / Spectral-Norm Discriminator architectures."""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class ResLinearBlock(nn.Module):
    def __init__(self, dim: int, use_sn: bool = False, use_norm: bool = True) -> None:
        super().__init__()
        lin1 = spectral_norm(nn.Linear(dim, dim)) if use_sn else nn.Linear(dim, dim)
        lin2 = spectral_norm(nn.Linear(dim, dim)) if use_sn else nn.Linear(dim, dim)
        norm1 = nn.LayerNorm(dim) if (use_norm and not use_sn) else nn.Identity()
        norm2 = nn.LayerNorm(dim) if (use_norm and not use_sn) else nn.Identity()
        self.net = nn.Sequential(norm1, nn.SiLU(), lin1, norm2, nn.SiLU(), lin2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * self.net(x)


class ResMLPGenerator(nn.Module):
    def __init__(self, latent_dim: int = 32, data_dim: int = 2, hidden_dim: int = 256, num_blocks: int = 3) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResLinearBlock(hidden_dim, use_sn=False, use_norm=True) for _ in range(num_blocks)])
        self.out_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, data_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)

    @torch.no_grad()
    def sample(self, n_samples: int, device: torch.device | str) -> torch.Tensor:
        z = torch.randn((n_samples, self.latent_dim), device=device)
        return self.forward(z)


class ResMLPDiscriminator(nn.Module):
    def __init__(self, data_dim: int = 2, hidden_dim: int = 256, num_blocks: int = 3, use_spectral_norm: bool = False) -> None:
        super().__init__()
        in_layer = spectral_norm(nn.Linear(data_dim, hidden_dim)) if use_spectral_norm else nn.Linear(data_dim, hidden_dim)
        out_layer = spectral_norm(nn.Linear(hidden_dim, 1)) if use_spectral_norm else nn.Linear(hidden_dim, 1)
        # Avoid batch/layer norm when using WGAN-GP gradient penalty or Spectral Norm
        self.in_proj = in_layer
        self.blocks = nn.ModuleList(
            [ResLinearBlock(hidden_dim, use_sn=use_spectral_norm, use_norm=False) for _ in range(num_blocks)]
        )
        self.out_proj = nn.Sequential(nn.SiLU(), out_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h).squeeze(-1)


def compute_wgan_gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """Two-sided 1-Lipschitz gradient penalty E[(||grad_x D(x_hat)||_2 - 1)^2] (Gulrajani et al., 2017)."""
    alpha = torch.rand((real.size(0), 1), device=real.device)
    interp = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    d_interp = critic(interp)
    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norm = grads.norm(2, dim=-1)
    return ((grad_norm - 1.0) ** 2).mean()


class EMAShadow:
    """Exponential moving average parameter tracker for stable generator / denoiser evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(self.decay).add_(m_param.data, alpha=1.0 - self.decay)
