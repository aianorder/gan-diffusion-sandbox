# gan-diffusion-sandbox

Controlled comparison scripts and experiment notes evaluating **Generative Adversarial Networks (WGAN-GP / Spectral-Norm Hinge GAN)** against **Denoising Diffusion Models (DDPM / strided DDIM)** across multimodal coverage, sample fidelity, small-data stability, and sampling latency (NFE).

## Overview

While single-number benchmark tables on large image datasets summarize asymptotic visual quality, many day-to-day generative modeling trade-offs appear more clearly under controlled settings:

- **Mode Coverage vs. Mode Dropping**: Comparing adversarial objectives (vanilla non-saturating GAN, WGAN-GP, Spectral-Normalized Hinge GAN) against score/noise-prediction objectives on disconnected multimodal manifolds (`8gaussians`, `25grid`, `swissroll`, `checkerboard`).
- **Sampling Latency & NFE Trade-Offs**: Measuring wall-clock throughput and distribution fidelity between 1-NFE GAN generators and strided DDIM samplers (`2, 4, 8, 16, 50, 100` steps).
- **Low-Sample Overfitting**: Observing discriminator memorization and gradient collapse when training dataset size drops from `50,000` down to `500` examples.

## Repository Layout

```text
gan-diffusion-sandbox/
├── configs/
│   ├── default_training.yaml                # Architecture, optimizer, noise-schedule, and EMA configs
│   └── eval_protocol.yaml                   # Metric thresholds, NFE sweep list, and sample counts
├── src/
│   ├── data/
│   │   └── synthetic_manifolds.py           # Multimodal 2D & structured vector benchmark distributions
│   ├── metrics/
│   │   └── distribution_metrics.py          # Frechet Gaussian Distance, RBF-MMD, Mode Coverage/KL, P&R
│   └── models/
│       ├── gan_generators.py                # ResMLP Generator + Spectral-Norm / WGAN-GP Discriminator
│       └── diffusion_ddpm_ddim.py           # Time-conditioned FiLM ResNet + DDPM / strided DDIM sampler
├── scripts/
│   ├── train_gan.py                         # Train WGAN-GP or SN-Hinge GAN with EMA generator tracking
│   ├── train_diffusion.py                   # Train DDPM (linear or cosine schedule) with EMA weights
│   ├── benchmark_sampling_latency.py        # Throughput & ms/batch profiler across NFE settings
│   └── eval_comparison.py                   # Side-by-side distribution evaluation across saved checkpoints
├── docs/
│   ├── repository_structure.md              # Module walkthrough and data-flow diagram
│   ├── gan_stabilization_notes.md           # Gradient penalties, Lipschitz control, TTUR, and EMA
│   ├── diffusion_schedules_and_samplers.md  # Cosine vs. linear alpha_bar and DDIM step striding
│   ├── evaluation_metrics.md                # Precision/Recall decoupling, MMD, and mode-drop diagnostics
│   └── training_dynamics_and_compute.md     # Minimax oscillation vs. MSE denoising variance & NFE cost
├── experiments/
│   ├── exp01_multimodal_mode_coverage.md
│   ├── exp02_nfe_vs_sample_quality.md
│   └── exp03_small_data_overfitting.md
└── appendix/
    ├── README.md
    ├── comparison_background.md             # Background & motivation (Generative Learning Trilemma, etc.)
    └── related_literature_notes.md          # Annotated reference list of key GAN & Diffusion papers
```

## Quick Start

```bash
# 1. Train a Spectral-Norm Hinge GAN or WGAN-GP on the 25-mode Gaussian grid
python3 scripts/train_gan.py --dataset 25grid --objective wgan_gp --steps 4000 --out checkpoints/gan_25grid.pt

# 2. Train a Cosine-Schedule Diffusion Model on the same distribution
python3 scripts/train_diffusion.py --dataset 25grid --schedule cosine --steps 4000 --out checkpoints/diff_25grid.pt

# 3. Compare mode coverage, MMD, Frechet distance, and Precision/Recall
python3 scripts/eval_comparison.py --dataset 25grid \
    --gan-ckpt checkpoints/gan_25grid.pt \
    --diff-ckpt checkpoints/diff_25grid.pt \
    --ddim-steps 4 8 16 50

# 4. Profile inference latency (1-NFE GAN vs. multi-step DDIM/DDPM)
python3 scripts/benchmark_sampling_latency.py --batch-size 512
```

## Documentation

- [`docs/repository_structure.md`](docs/repository_structure.md) walks through every module and CLI entrypoint.
- [`docs/gan_stabilization_notes.md`](docs/gan_stabilization_notes.md) and [`docs/diffusion_schedules_and_samplers.md`](docs/diffusion_schedules_and_samplers.md) summarize implementation choices.
- [`experiments/`](experiments/) records empirical findings, and [`appendix/`](appendix/) collects background context and literature notes.

## License

MIT
