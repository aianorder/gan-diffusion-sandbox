# Exp 03: Small-Data Regime (`N = 500` to `20,000`) & Discriminator Memorization

## Objective

Test how shrinking the finite training pool (`--train-size 20000`, `2000`, `500` on `swissroll` and `25grid`) affects adversarial training versus denoising score matching when network capacity (`hidden_dim = 256`) is held constant.

## Observations

| Training Pool Size (`--train-size`) | `hinge_sn` GAN (`MMD^2` on held-out test) | `wgan_gp` GAN (`MMD^2` on held-out test) | Cosine Diffusion `16-NFE DDIM` (`MMD^2` on held-out test) | Behavioral Notes |
| ---: | ---: | ---: | ---: | --- |
| `20,000` | `0.00685` | `0.00312` | `0.00084` | All three converge smoothly |
| `2,000` | `0.01490` | `0.00640` | `0.00135` | `hinge_sn` critic accuracy rises >92% after step 2,500 |
| `500` | `0.04920` | `0.01580` | `0.00290` | `hinge_sn` diverges late; `wgan_gp` memorizes spike clusters; Diffusion remains smooth |

## Analysis

- **Discriminator Overfitting**: With only `500` training examples, a 3-block discriminator quickly memorizes exact empirical point positions ($D(x_{\text{train}}) \gg D(x_{\text{val}})$). Once the discriminator landscape turns into isolated spikes around the 500 memorized samples, generator gradients become erratic (`hinge_sn` degrades after ~2,000 steps unless early-stopped or regularized with stronger augmentation / R1 / GP).
- **Implicit Gaussian Smoothing in Diffusion**: Adding forward noise $\sqrt{1 - \bar{\alpha}_t}\,\epsilon$ across continuous SNR scales acts as built-in multi-scale kernel density smoothing during training. While very small $t$ can eventually memorize discrete points if over-trained for tens of thousands of steps, held-out test `MMD^2` degrades much more gracefully (`0.00290` at `N = 500`) without sudden training collapse.
