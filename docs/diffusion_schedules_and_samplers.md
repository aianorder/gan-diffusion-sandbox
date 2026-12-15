# Diffusion Noise Schedules & Fast DDIM Samplers

This note summarizes the forward corruption schedules and reverse samplers implemented in `src/models/diffusion_ddpm_ddim.py`.

## 1. Linear vs. Cosine $\bar{\alpha}_t$ Schedules

Given clean data $x_0 \sim p_{\text{data}}$, the forward Gaussian Markov chain satisfies:
$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\, \sqrt{\bar{\alpha}_t}\,x_0,\, (1 - \bar{\alpha}_t)\mathbf{I}\right), \quad \bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$$

- **Linear $\beta_t$ Schedule (`--schedule linear`)**: Scales $\beta_t$ linearly between $10^{-4} \cdot (1000/T)$ and $0.02 \cdot (1000/T)$. On compact or low-dimensional manifolds, $\bar{\alpha}_t$ decays rapidly in the final quarter of steps, spending excessive capacity on nearly pure white noise.
- **Cosine Schedule (`--schedule cosine`, Nichol & Dhariwal 2021)**:
  $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \quad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot \frac{\pi}{2}\right), \quad s = 0.008$$
  Provides a smooth, nearly linear decay of log-SNR across the middle timesteps, preserving fine mode boundaries on sharp distributions like `checkerboard` and `25grid`.

---

## 2. Full Ancestral DDPM vs. Strided DDIM

### Ancestral DDPM (`sample_ddpm`)
Iterates through every discrete timestep $t = T-1, \dots, 0$, injecting calibrated posterior Gaussian noise $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ at each step ($t > 0$). Accurate mode proportions, but fixed at `NFE = T`.

### Non-Markovian Strided DDIM (`sample_ddim`, Song et al. 2021)
Evaluates $\epsilon_\theta(x_{\tau_i}, \tau_i)$ along a coarse subsequence $\tau_S > \tau_{S-1} > \dots > \tau_1$:
$$\hat{x}_0 = \frac{x_{\tau_i} - \sqrt{1 - \bar{\alpha}_{\tau_i}}\,\epsilon_\theta(x_{\tau_i}, \tau_i)}{\sqrt{\bar{\alpha}_{\tau_i}}}$$
$$x_{\tau_{i-1}} = \sqrt{\bar{\alpha}_{\tau_{i-1}}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{\tau_{i-1}} - \sigma_i^2}\,\epsilon_\theta(x_{\tau_i}, \tau_i) + \sigma_i z$$
where $\sigma_i = \eta \sqrt{\frac{1 - \bar{\alpha}_{\tau_{i-1}}}{1 - \bar{\alpha}_{\tau_i}}\left(1 - \frac{\bar{\alpha}_{\tau_i}}{\bar{\alpha}_{\tau_{i-1}}}\right)}$.

- Setting $\eta = 0.0$ turns sampling into a deterministic probability-flow ODE discretization, enabling `8–16` NFE generation with minimal degradation in MMD or Precision.
- At extreme step truncation (`2–4` NFE) without distillation, curvature errors push samples slightly into low-density bridges between modes, lowering k-NN Precision before Recall drops.
