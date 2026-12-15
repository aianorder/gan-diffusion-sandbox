# GAN Stabilization Notes

Adversarial training optimizes a saddle-point game $\min_G \max_D V(D, G)$ rather than a stationary scalar loss, making hyperparameters and Lipschitz constraints decisive for preventing mode collapse or vanishing generator gradients.

## 1. Objectives Supported in `scripts/train_gan.py`

### Non-Saturating Logistic Loss (`--objective ns_gan`)
Replaces $\min_G \log(1 - D(G(z)))$ with $\min_G -\log D(G(z))$ (`F.softplus(-d_fake_g)`). While it fixes early gradient saturation when $D$ easily separates real and fake samples, unconstrained $D$ gradients on disconnected modes (`25grid`) frequently exhibit cyclic mode hopping or drop outer corner modes.

### Spectral-Normalized Hinge Loss (`--objective hinge_sn`)
Applies Spectral Normalization (`torch.nn.utils.spectral_norm`, Miyato et al. 2018) to every linear layer in `ResMLPDiscriminator` so the global Lipschitz constant of $D$ is bounded by product of spectral norms ($\sigma(W) = 1$), paired with margin hinge updates:
$$\mathcal{L}_D = \mathbb{E}_{x \sim p_{\text{data}}}[\max(0, 1 - D(x))] + \mathbb{E}_{z \sim \mathcal{N}(0, I)}[\max(0, 1 + D(G(z)))]$$
$$\mathcal{L}_G = -\mathbb{E}_{z \sim \mathcal{N}(0, I)}[D(G(z))]$$
Cheap to compute (1 forward/backward pass per critic step, no second-order `autograd.grad` overhead) and markedly more stable than `ns_gan`.

### Wasserstein GAN with Gradient Penalty (`--objective wgan_gp`)
Enforces soft 1-Lipschitz continuity along straight lines $\hat{x} = \alpha x + (1 - \alpha) G(z)$ between real and generated pairs (`compute_wgan_gradient_penalty`, Gulrajani et al. 2017):
$$\mathcal{L}_D = \mathbb{E}[D(G(z))] - \mathbb{E}[D(x)] + \lambda_{\text{GP}} \mathbb{E}_{\hat{x}}\!\left[\left(\lVert \nabla_{\hat{x}} D(\hat{x}) \rVert_2 - 1\right)^2\right]$$
With `n_critic = 5` and $\lambda_{\text{GP}} = 10$, `wgan_gp` provides informative transport gradients even across wide zero-density gaps between mixture modes, at roughly `3–4x` higher wall-clock training cost per generator step.

---

## 2. Two Time-Scale Update Rule (TTUR) & EMA Weights

- **Reduced Momentum ($\beta_1 = 0.5, \beta_2 = 0.9$)** and **TTUR (`lr_g = 1e-4`, `lr_d = 2e-4`)** dampen rotational oscillations around minimax equilibria.
- **Generator EMA (`decay = 0.999`)**: Even when a WGAN-GP generator orbits an equilibrium in parameter space, averaging iterates via `EMAShadow` substantially reduces mode-proportion variance (`mode_kl`) at evaluation time.
