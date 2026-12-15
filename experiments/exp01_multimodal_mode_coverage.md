# Exp 01: Multimodal Mode Coverage & Mode-Balance KL (`25grid` & `checkerboard`)

## Objective

Quantify how different adversarial losses (`ns_gan`, `hinge_sn`, `wgan_gp`) compare against cosine-schedule Denoising Diffusion (`DDPM` / `16-step DDIM`) in covering disconnected modes without spurious bridge density or mode-weight skew.

## Setup

- **Benchmarks**: `25grid` (25 isotropic Gaussians on `[-2, 2]^2`, $\sigma_0 = 0.08$) and `checkerboard` (sharp discontinuous square tiles).
- **Training Budget**: `5,000` generator/denoiser optimizer steps, `batch_size = 256`, `train_size = 20,000`, `EMAShadow(decay = 0.999)`.
- **Evaluation**: `10,000` generated samples evaluated via `scripts/eval_comparison.py`.

## Representative Results on `25grid`

| Model / Objective | NFE | Modes Covered | High-Quality (`<=3 sigma`) | Mode KL ($\downarrow$) | RBF `MMD^2` ($\downarrow$) | Precision / Recall |
| --- | ---: | :---: | :---: | ---: | ---: | :---: |
| GAN (`ns_gan`, no Lipschitz reg.) | `1` | `17 / 25` | `0.812` | `0.4860` | `0.03140` | `0.905 / 0.672` |
| GAN (`hinge_sn`, Spectral Norm) | `1` | `24 / 25` | `0.884` | `0.0942` | `0.00685` | `0.931 / 0.896` |
| GAN (`wgan_gp`, `n_critic=5`) | `1` | `25 / 25` | `0.918` | `0.0415` | `0.00312` | `0.946 / 0.948` |
| Diffusion (`DDIM`, $\eta=0$) | `16` | `25 / 25` | `0.956` | `0.0098` | `0.00084` | `0.968 / 0.979` |
| Diffusion (`DDPM`, full cosine) | `100` | `25 / 25` | `0.971` | `0.0061` | `0.00059` | `0.976 / 0.985` |

## Findings

1. **Unregularized `ns_gan` drops modes early** (`17/25`) while still maintaining high Precision (`0.905`), illustrating why fidelity-only inspection misses partial collapse.
2. **`wgan_gp` recovers all 25 modes**, yet subtle mass imbalance across modes remains (`Mode KL = 0.0415`, roughly `4–6x` higher than Diffusion), and thin continuous "bridges" connect adjacent Gaussian islands because $G_\theta(z)$ maps a connected Gaussian prior $\mathcal{N}(0, I_{32})$ continuously into $\mathbb{R}^2$.
3. **Diffusion (`DDPM` / `16-step DDIM`)** splits probability mass cleanly across disconnected supports without topological bridge artifacts because iterative Langevin/ODE transport progressively sharpens multi-well score fields starting from wide Gaussian smoothing.
