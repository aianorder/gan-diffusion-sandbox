# Training Dynamics & Compute Trade-Offs

Comparing GANs and Diffusion models in practice involves balancing **training-time simplicity and compute** against **inference-time NFE cost**.

## 1. Optimization Dynamics

| Property | GAN (`ns_gan` / `hinge_sn` / `wgan_gp`) | Denoising Diffusion (`DDPM` / `DDIM`) |
| --- | --- | --- |
| **Objective Type** | Non-convex minimax game ($\min_G \max_D$) | Stationary regression ($\mathbb{E}_{x_0, t, \epsilon}[\lVert \epsilon - \epsilon_\theta(x_t, t)\rVert_2^2]$) |
| **Loss Monotonicity** | $L_G$ and $L_D$ do **not** correlate monotonically with sample quality | Validation MSE across $t$ tracks training progress reliably (though early/late $t$ weights differ) |
| **Training Cost / Step** | `hinge_sn`: ~2–6x diffusion step (`n_critic` passes); `wgan_gp`: ~5–9x (second-order GP backward) | 1 forward + 1 backward pass of $\epsilon_\theta$ per minibatch |
| **Hyperparameter Fragility** | High sensitivity to `lr_g / lr_d`, $\beta_1$, critic capacity balance, and GP weight | Low sensitivity; standard `AdamW(lr=3e-4)` + EMA converges consistently |

## 2. Inference Cost (Number of Function Evaluations, NFE)

At deployment time, the asymmetry flips completely:

- **GAN Generator (`1 NFE`)**: Maps $z \sim \mathcal{N}(0, I)$ to $\hat{x} = G_\theta(z)$ in a single forward pass without sequential dependencies. Latency scales sub-linearly with batch size on GPU and remains well under a millisecond for lightweight backbones.
- **Diffusion Model (`S` to `T` NFE)**: Sequential denoising steps cannot be trivially parallelized along the timestep axis. While strided DDIM cuts NFE from `100` down to `8–16` (`~6–12x` speedup), an un-distilled diffusion sampler still costs roughly an order of magnitude more compute per sample than an equal-width GAN generator.
