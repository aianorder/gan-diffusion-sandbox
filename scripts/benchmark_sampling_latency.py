#!/usr/bin/env python3
"""Profile wall-clock sampling latency & throughput for 1-NFE GAN vs. multi-NFE DDIM / DDPM."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.diffusion_ddpm_ddim import DenoisingDiffusionModel
from src.models.gan_generators import ResMLPGenerator


def _time_fn(fn, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / float(iters)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 1-NFE GAN vs. multi-step DDIM/DDPM sampling speed.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gan = ResMLPGenerator(latent_dim=32, data_dim=2, hidden_dim=args.hidden_dim).to(device).eval()
    diff = DenoisingDiffusionModel(data_dim=2, hidden_dim=args.hidden_dim, num_timesteps=100).to(device).eval()

    print(f"[latency] device={device} | batch_size={args.batch_size}")
    t_gan = _time_fn(lambda: gan.sample(args.batch_size, device), device, args.warmup, args.iters)
    print(f"  GAN (1 NFE)         : {t_gan * 1e3:7.3f} ms/batch ({args.batch_size / t_gan:10,.0f} samples/s)")

    for steps in (4, 8, 16, 50):
        t_ddim = _time_fn(lambda s=steps: diff.sample_ddim(args.batch_size, device, steps=s), device, args.warmup, args.iters)
        print(f"  DDIM ({steps:2d} NFE)       : {t_ddim * 1e3:7.3f} ms/batch ({args.batch_size / t_ddim:10,.0f} samples/s) | {t_ddim / t_gan:5.1f}x GAN time")

    t_ddpm = _time_fn(lambda: diff.sample_ddpm(args.batch_size, device), device, max(3, args.warmup // 3), max(10, args.iters // 3))
    print(f"  DDPM (100 NFE)      : {t_ddpm * 1e3:7.3f} ms/batch ({args.batch_size / t_ddpm:10,.0f} samples/s) | {t_ddpm / t_gan:5.1f}x GAN time")


if __name__ == "__main__":
    main()
