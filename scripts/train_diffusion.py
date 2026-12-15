#!/usr/bin/env python3
"""Train a Cosine or Linear Schedule Denoising Diffusion Model (DDPM / DDIM)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic_manifolds import sample_real_distribution
from src.models.diffusion_ddpm_ddim import DenoisingDiffusionModel
from src.models.gan_generators import EMAShadow


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Denoising Diffusion Model on multimodal benchmarks.")
    parser.add_argument("--dataset", type=str, default="25grid", choices=["8gaussians", "25grid", "swissroll", "checkerboard"])
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--train-size", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/diff_latest.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = sample_real_distribution(args.dataset, args.train_size, device=device)

    model = DenoisingDiffusionModel(
        data_dim=2,
        hidden_dim=args.hidden_dim,
        num_timesteps=args.timesteps,
        schedule=args.schedule,
    ).to(device)
    ema = EMAShadow(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, pool.size(0), (args.batch_size,), device=device)
        x0 = pool[idx]
        loss = model.compute_loss(x0)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema.update(model)

        if step == 1 or step % 500 == 0 or step == args.steps:
            print(f"[diffusion:{args.schedule}] step {step:04d}/{args.steps:04d} | mse_loss={float(loss.item()):.5f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dataset": args.dataset,
            "schedule": args.schedule,
            "timesteps": args.timesteps,
            "hidden_dim": args.hidden_dim,
            "state_dict": ema.shadow.state_dict(),
        },
        args.out,
    )
    print(f"[diffusion] saved EMA denoiser checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
