# Repository Structure & Module Walkthrough

This document explains how `gan-diffusion-sandbox` organizes model implementations, synthetic benchmark distributions, evaluation metrics, and CLI training/benchmarking scripts.

## Directory Layout

| Directory | Role |
| --- | --- |
| `configs/` | YAML files specifying optimizer schedules, Lipschitz regularization settings, diffusion $\bar{\alpha}_t$ curves, and evaluation protocol parameters. |
| `src/data/` | Multimodal benchmark generators (`8gaussians`, `25grid`, `swissroll`, `checkerboard`) with ground-truth mode coordinates for exact coverage auditing. |
| `src/models/` | Matched-capacity Residual MLP architectures for GAN (`ResMLPGenerator`, `ResMLPDiscriminator`, `EMAShadow`) and Diffusion (`DenoisingDiffusionModel`). |
| `src/metrics/` | Quantitative evaluation suite: closed-form Frechet Gaussian Distance (FGD), multi-scale RBF MMD, k-NN Precision & Recall, and Mode Coverage / KL. |
| `scripts/` | Command-line scripts for training GANs, training DDPMs, profiling NFE wall-clock latency, and running unified side-by-side distribution checks. |
| `docs/` | Technical notes on GAN stabilization, noise schedules and DDIM striding, metric diagnostics, and training dynamics. |
| `experiments/` | Empirical write-ups from multimodal mode-collapse tests, NFE-latency sweeps, and small-dataset overfitting trials. |
| `appendix/` | Background motivation for comparing GANs and Diffusion models alongside an annotated reading list of foundational and recent papers. |

---

## Training & Evaluation Pipeline

```mermaid
flowchart LR
    A["Benchmark Sampler<br>(src/data/synthetic_manifolds.py)"] --> B["GAN Trainer<br>(scripts/train_gan.py)"]
    A --> C["Diffusion Trainer<br>(scripts/train_diffusion.py)"]
    B --> D["EMA Generator (.pt)"]
    C --> E["EMA Denoiser (.pt)"]
    D --> F["Unified Evaluator<br>(scripts/eval_comparison.py)"]
    E --> F
    F --> G["FGD / RBF-MMD / k-NN P&R / Mode KL"]
    D --> H["Latency Profiler<br>(scripts/benchmark_sampling_latency.py)"]
    E --> H
```

---

## Architectural Parity Principle

A common pitfall when comparing GANs against Diffusion models is confounding the **training objective** with **backbone capacity**. In `src/models/`:

- Both `ResMLPGenerator` and `DenoisingDiffusionModel` use the same hidden width (`hidden_dim = 256`), residual depth (`num_blocks = 3`), SiLU activations, LayerNorm pre-normalization, and Exponential Moving Average (`decay = 0.999`) parameter tracking (`EMAShadow`).
- The Diffusion network adds only lightweight sinusoidal time embeddings and per-block FiLM scale/shift projections so parameter counts stay within ~15% of the GAN generator.
