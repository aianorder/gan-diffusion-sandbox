"""Time-conditioned FiLM Residual Denoiser with DDPM and strided DDIM samplers."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMResBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.lin1 = nn.Linear(dim, dim)
        self.film = nn.Linear(cond_dim, dim * 2)
        self.norm2 = nn.LayerNorm(dim)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.lin1(F.silu(self.norm1(x)))
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta
        h = self.lin2(F.silu(self.norm2(h)))
        return x + h


def build_noise_schedule(num_timesteps: int, schedule: str = "cosine") -> dict[str, torch.Tensor]:
    if schedule == "linear":
        scale = 1000.0 / float(num_timesteps)
        betas = torch.linspace(scale * 1e-4, min(scale * 0.02, 0.999), num_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
    elif schedule == "cosine":
        s = 0.008
        steps = torch.arange(num_timesteps + 1, dtype=torch.float32) / float(num_timesteps)
        f = torch.cos(((steps + s) / (1.0 + s)) * (math.pi * 0.5)) ** 2
        alpha_bar_full = f / f[0]
        betas = torch.clamp(1.0 - (alpha_bar_full[1:] / alpha_bar_full[:-1]), 1e-4, 0.999)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
    else:
        raise ValueError(f"Unknown schedule: {schedule!r}")
    return {"betas": betas, "alphas": alphas, "alpha_bar": alpha_bar}


class DenoisingDiffusionModel(nn.Module):
    """Epsilon-prediction diffusion model supporting full-step DDPM and strided DDIM sampling."""

    def __init__(
        self,
        data_dim: int = 2,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        time_embed_dim: int = 128,
        num_timesteps: int = 100,
        schedule: str = "cosine",
    ) -> None:
        super().__init__()
        self.data_dim = data_dim
        self.num_timesteps = num_timesteps
        self.schedule_name = schedule

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.in_proj = nn.Linear(data_dim, hidden_dim)
        self.blocks = nn.ModuleList([FiLMResBlock(hidden_dim, hidden_dim) for _ in range(num_blocks)])
        self.out_proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, data_dim))

        sched = build_noise_schedule(num_timesteps, schedule)
        self.register_buffer("betas", sched["betas"])
        self.register_buffer("alphas", sched["alphas"])
        self.register_buffer("alpha_bar", sched["alpha_bar"])

    def predict_eps(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(t)
        h = self.in_proj(x_t)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(h)

    def compute_loss(self, x0: torch.Tensor) -> torch.Tensor:
        b = x0.size(0)
        t = torch.randint(0, self.num_timesteps, (b,), device=x0.device)
        ab = self.alpha_bar[t].unsqueeze(-1)
        eps = torch.randn_like(x0)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
        eps_pred = self.predict_eps(x_t, t)
        return F.mse_loss(eps_pred, eps)

    @torch.no_grad()
    def sample_ddpm(self, n_samples: int, device: torch.device | str) -> torch.Tensor:
        """Full T-step ancestral DDPM reverse sampling."""
        x = torch.randn((n_samples, self.data_dim), device=device)
        for t_idx in reversed(range(self.num_timesteps)):
            t_batch = torch.full((n_samples,), t_idx, device=device, dtype=torch.long)
            eps = self.predict_eps(x, t_batch)
            alpha_t = self.alphas[t_idx]
            ab_t = self.alpha_bar[t_idx]
            beta_t = self.betas[t_idx]
            mean = (x - ((1.0 - alpha_t) / torch.sqrt(1.0 - ab_t)) * eps) / torch.sqrt(alpha_t)
            if t_idx > 0:
                ab_prev = self.alpha_bar[t_idx - 1]
                post_var = beta_t * (1.0 - ab_prev) / (1.0 - ab_t)
                x = mean + torch.sqrt(torch.clamp(post_var, min=1e-8)) * torch.randn_like(x)
            else:
                x = mean
        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        n_samples: int,
        device: torch.device | str,
        steps: int = 16,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Strided DDIM sampler allowing few-NFE deterministic (`eta=0`) or stochastic (`eta>0`) generation."""
        x = torch.randn((n_samples, self.data_dim), device=device)
        seq = torch.linspace(self.num_timesteps - 1, 0, steps=min(steps, self.num_timesteps), device=device).long()

        for i, t_idx in enumerate(seq):
            t_batch = torch.full((n_samples,), int(t_idx.item()), device=device, dtype=torch.long)
            ab_t = self.alpha_bar[t_idx]
            eps = self.predict_eps(x, t_batch)
            x0_pred = torch.clamp((x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t), -4.5, 4.5)
            eps = (x - torch.sqrt(ab_t) * x0_pred) / torch.sqrt(1.0 - ab_t)

            if i == len(seq) - 1:
                x = x0_pred
            else:
                ab_prev = self.alpha_bar[seq[i + 1]]
                sigma = eta * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_t) * (1.0 - ab_t / ab_prev))
                dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma**2, min=0.0)) * eps
                x = torch.sqrt(ab_prev) * x0_pred + dir_xt
                if eta > 0.0:
                    x = x + sigma * torch.randn_like(x)
        return x
