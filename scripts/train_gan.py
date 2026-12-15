#!/usr/bin/env python3
"""Train a ResMLP Generator under Non-Saturating GAN, Spectral-Norm Hinge GAN, or WGAN-GP."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.synthetic_manifolds import sample_real_distribution
from src.models.gan_generators import EMAShadow, ResMLPDiscriminator, ResMLPGenerator, compute_wgan_gradient_penalty


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GAN variants on multimodal benchmark distributions.")
    parser.add_argument("--dataset", type=str, default="25grid", choices=["8gaussians", "25grid", "swissroll", "checkerboard"])
    parser.add_argument("--objective", type=str, default="wgan_gp", choices=["ns_gan", "hinge_sn", "wgan_gp"])
    parser.add_argument("--train-size", type=int, default=20000, help="Finite training pool size (for small-data studies).")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--n-critic", type=int, default=5)
    parser.add_argument("--gp-lambda", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/gan_latest.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = sample_real_distribution(args.dataset, args.train_size, device=device)

    use_sn = args.objective == "hinge_sn"
    gen = ResMLPGenerator(latent_dim=args.latent_dim, data_dim=2, hidden_dim=args.hidden_dim).to(device)
    disc = ResMLPDiscriminator(data_dim=2, hidden_dim=args.hidden_dim, use_spectral_norm=use_sn).to(device)
    ema = EMAShadow(gen, decay=0.999)

    opt_g = torch.optim.Adam(gen.parameters(), lr=1e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.9))
    n_critic = 1 if args.objective == "ns_gan" else args.n_critic

    for step in range(1, args.steps + 1):
        d_loss_val = 0.0
        for _ in range(n_critic):
            idx = torch.randint(0, pool.size(0), (args.batch_size,), device=device)
            real = pool[idx]
            z = torch.randn((args.batch_size, args.latent_dim), device=device)
            fake = gen(z).detach()

            d_real = disc(real)
            d_fake = disc(fake)

            if args.objective == "wgan_gp":
                gp = compute_wgan_gradient_penalty(disc, real, fake)
                d_loss = d_fake.mean() - d_real.mean() + args.gp_lambda * gp
            elif args.objective == "hinge_sn":
                d_loss = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
            else:
                d_loss = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()
            d_loss_val = float(d_loss.item())

        z = torch.randn((args.batch_size, args.latent_dim), device=device)
        fake_g = gen(z)
        d_fake_g = disc(fake_g)
        if args.objective in ("wgan_gp", "hinge_sn"):
            g_loss = -d_fake_g.mean()
        else:
            g_loss = F.softplus(-d_fake_g).mean()

        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()
        ema.update(gen)

        if step == 1 or step % 500 == 0 or step == args.steps:
            print(f"[gan:{args.objective}] step {step:04d}/{args.steps:04d} | d_loss={d_loss_val:+.4f} | g_loss={float(g_loss.item()):+.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "dataset": args.dataset,
            "objective": args.objective,
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "state_dict": ema.shadow.state_dict(),
        },
        args.out,
    )
    print(f"[gan] saved EMA generator checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
