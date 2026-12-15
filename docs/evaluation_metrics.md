# Evaluation Metrics & Failure-Mode Diagnostics

Single scalar scores such as FID / Frechet Gaussian Distance conflate **sample fidelity** (are generated points on the true manifold?) with **distributional diversity** (are all modes represented in accurate proportions?). `src/metrics/distribution_metrics.py` reports four complementary metrics together.

## 1. Closed-Form Frechet Gaussian Distance (`FGD`)

Computes the exact 2-Wasserstein distance between Gaussian fits $\mathcal{N}(\mu_r, \Sigma_r)$ and $\mathcal{N}(\mu_g, \Sigma_g)$:
$$\text{FGD} = \lVert \mu_r - \mu_g \rVert_2^2 + \operatorname{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right)$$
Useful as a fast moment-matching baseline, **but blind to symmetric interior mode dropping**—for instance, dropping interior modes of `25grid` while keeping outer ring modes can preserve global mean $\mu$ and covariance $\Sigma$, yielding a misleadingly small `FGD`.

## 2. Multi-Scale RBF Maximum Mean Discrepancy (`MMD^2`)

Averages kernel MMD across five bandwidths $\sigma \in \{0.1, 0.25, 0.5, 1.0, 2.0\}$:
- Small bandwidths ($\sigma = 0.1$) penalize local cluster blurriness and bridge artifacts.
- Large bandwidths ($\sigma = 1.0, 2.0$) penalize global mass shifts and missing modes.

## 3. k-NN Manifold Precision & Recall (Kynkaanniemi et al., 2019)

Constructs non-parametric support estimates by placing a Euclidean ball around each sample equal to its distance to its $k$-th nearest neighbor ($k = 5$):
- **Precision** = fraction of generated samples falling inside the union of real $k$-NN balls (*measures fidelity / absence of spurious off-manifold points*).
- **Recall** = fraction of real samples falling inside the union of generated $k$-NN balls (*measures mode and tail coverage*).

GANs typically achieve high **Precision** early in training while lagging in **Recall** when modes collapse; coarsely truncated DDIM samplers (`2–4` NFE) do the reverse—maintaining high **Recall** across all modes while losing **Precision** due to discretization drift.

## 4. Exact Mode Coverage & Mode-Assignment KL (`25grid` / `8gaussians`)

For mixture benchmarks with known centers $\{c_m\}_{m=1}^M$ and component scale $\sigma_0$:
- **High-Quality Ratio (`HQ`)**: fraction of samples within $3\sigma_0$ of any true mode center.
- **Modes Covered**: count of modes receiving at least $0.5\% / M$ of in-mode samples.
- **Mode KL**: $\operatorname{KL}(\hat{p}_{\text{mode}} \parallel \mathcal{U}_M)$, detecting subtle probability mass imbalance even when all $M$ modes are technically visited.
