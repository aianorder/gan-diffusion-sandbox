# Annotated Reference List: GANs, Diffusion Models, and Comparative Studies

A curated list of foundational papers, stabilization techniques, fast sampling methods, and comparative benchmarks relevant to the experiments in this repository.

---

## 1. Generative Adversarial Networks & Lipschitz Stabilization

1. **Goodfellow et al. (2014)** — *"Generative Adversarial Nets"* (NeurIPS 2014)
   - Introduces the minimax adversarial framework ($\min_G \max_D V(D, G)$), characterizes global optimality at $p_g = p_{\text{data}}$ via Jensen-Shannon divergence, and proposes the non-saturating generator heuristic (`ns_gan`).
   - Paper: https://arxiv.org/abs/1406.2661
2. **Arjovsky, Chintala, & Bottou (2017)** — *"Wasserstein GAN"* (ICML 2017)
   - Analyzes why JS and Total Variation divergences produce discontinuous or vanishing gradients on low-dimensional manifolds with disjoint support, replacing the objective with the Kantorovich-Rubinstein dual of the Earth-Mover (1-Wasserstein) distance.
   - Paper: https://arxiv.org/abs/1701.07875
3. **Gulrajani et al. (2017)** — *"Improved Training of Wasserstein GANs"* (NeurIPS 2017)
   - Replaces weight clipping with a two-sided gradient-norm penalty ($\lambda (\lVert \nabla_{\hat{x}} D(\hat{x}) \rVert_2 - 1)^2$) along random interpolations between real and fake pairs (`wgan_gp`), substantially improving multimodal convergence.
   - Paper: https://arxiv.org/abs/1704.00028
4. **Miyato et al. (2018)** — *"Spectral Normalization for Generative Adversarial Networks"* (ICLR 2018)
   - Controls the Lipschitz constant of the discriminator layer-by-layer via power-iteration spectral normalization ($\sigma(W) = 1$), achieving stable training with minimal compute overhead (`hinge_sn`).
   - Paper: https://arxiv.org/abs/1802.05957
5. **Karras et al. (2020)** — *"Training Generative Adversarial Networks with Limited Data"* (NeurIPS 2020, StyleGAN2-ADA)
   - Demonstrates how discriminator overfitting drives small-dataset GAN collapse (matching our `Exp 03` observations) and mitigates it via invertible adaptive discriminator augmentation.
   - Paper: https://arxiv.org/abs/2006.06676

---

## 2. Score-Based & Denoising Diffusion Foundations

6. **Sohl-Dickstein et al. (2015)** — *"Deep Unsupervised Learning using Nonequilibrium Thermodynamics"* (ICML 2015)
   - Establishes the thermodynamic inspiration of gradually destroying structure with a forward Markov diffusion kernel and learning the reverse generative Markov transitions.
   - Paper: https://arxiv.org/abs/1503.03585
7. **Song & Ermon (2019)** — *"Generative Modeling by Estimating Gradients of the Data Distribution"* (NeurIPS 2019, NCSN)
   - Shows that Perturbing data with multi-scale Gaussian noise resolves score-estimation inaccuracy in low-density regions and prevents mode dropping across disconnected manifolds via annealed Langevin dynamics.
   - Paper: https://arxiv.org/abs/1907.05600
8. **Ho, Jain, & Abbeel (2020)** — *"Denoising Diffusion Probabilistic Models"* (NeurIPS 2020, DDPM)
   - Connects diffusion variational bounds with multi-scale denoising score matching and shows that a simple unweighted $\epsilon$-prediction MSE objective achieves high-fidelity generation.
   - Paper: https://arxiv.org/abs/2006.11239
9. **Song, Meng, & Ermon (2021)** — *"Denoising Diffusion Implicit Models"* (ICLR 2021, DDIM)
   - Generalizes DDPM via non-Markovian forward processes sharing the same marginal $q(x_t \mid x_0)$, yielding deterministic (`eta = 0`) strided reverse trajectories that accelerate sampling by `10x–50x`.
   - Paper: https://arxiv.org/abs/2010.02502
10. **Nichol & Dhariwal (2021)** — *"Improved Denoising Diffusion Probabilistic Models"* (ICML 2021)
    - Introduces the squared-cosine $\bar{\alpha}_t$ noise schedule (`--schedule cosine`) to avoid abrupt signal destruction in early/late timesteps, particularly effective on lower-resolution and compact distributions.
    - Paper: https://arxiv.org/abs/2102.09672
11. **Song et al. (2021)** — *"Score-Based Generative Modeling through Stochastic Differential Equations"* (ICLR 2021)
    - Unifies NCSN and DDPM in continuous time via Itô SDEs and derives the deterministic probability-flow ODE for exact likelihood computation and adaptive ODE solvers.
    - Paper: https://arxiv.org/abs/2011.13456

---

## 3. Head-to-Head Comparisons & Hybrid Few-Step Bridging

12. **Dhariwal & Nichol (2021)** — *"Diffusion Models Beat GANs on Image Synthesis"* (NeurIPS 2021, ADM)
    - Conducts systematic architectural ablations and introduces classifier guidance, showing diffusion models surpassing state-of-the-art GANs (BigGAN-deep / StyleGAN2) on both FID and Recall/diversity.
    - Paper: https://arxiv.org/abs/2105.05233
13. **Xiao, Kreis, & Vahdat (2022)** — *"Tackling the Generative Learning Trilemma with Denoising Diffusion GANs"* (ICLR 2022)
    - Formulates the fidelity-speed-diversity trilemma and models large-step multimodal denoising transitions ($p_\theta(x_{t-1} \mid x_t)$) with conditional GANs to achieve `2–4 NFE` sampling without mode collapse.
    - Paper: https://arxiv.org/abs/2112.07804
14. **Salimans & Ho (2022)** — *"Progressive Distillation for Fast Sampling of Diffusion Models"* (ICLR 2022)
    - Halves the required DDIM step count iteratively by training a student denoiser to match two consecutive teacher ODE steps in one evaluation.
    - Paper: https://arxiv.org/abs/2202.00512
15. **Song et al. (2023)** — *"Consistency Models"* (ICML 2023)
    - Learns self-consistent mappings from any point along a probability-flow ODE trajectory directly to its origin $x_0$, enabling 1-step generation or multi-step quality refinement without adversarial training.
    - Paper: https://arxiv.org/abs/2303.01469

---

## 4. Distributional & Manifold Evaluation Metrics

16. **Heusel et al. (2017)** — *"GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium"* (NeurIPS 2017)
    - Introduces both TTUR (`lr_d > lr_g`) and the Frechet Inception Distance (FID / closed-form Frechet Gaussian Distance).
    - Paper: https://arxiv.org/abs/1706.08500
17. **Kynkäänniemi et al. (2019)** — *"Improved Precision and Recall Metric for Assessing Generative Models"* (NeurIPS 2019)
    - Decouples sample realism (Precision) from distribution coverage (Recall) using non-parametric $k$-NN hypersphere manifolds (`compute_knn_precision_recall`).
    - Paper: https://arxiv.org/abs/1904.06991
