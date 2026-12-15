# Exp 02: Sampling Latency (NFE) vs. Distributional Fidelity

## Objective

Map the Pareto frontier between wall-clock inference latency (ms per batch of `512` samples on GPU) and distributional accuracy (`MMD^2`, `HQ` ratio, Precision/Recall) as strided DDIM steps vary from `100` down to `2`, compared against a `1-NFE` `wgan_gp` generator.

## Results (`25grid`, `batch_size = 512`)

| Sampler | NFE | Latency (`ms / 512`) | Relative Time | Modes Covered | High-Quality (`HQ`) | RBF `MMD^2` ($\downarrow$) | Precision / Recall |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `wgan_gp` Generator | `1` | `0.24 ms` | `1.0x` | `25 / 25` | `0.918` | `0.00312` | `0.946 / 0.948` |
| `DDIM` ($\eta = 0.0$) | `2` | `0.56 ms` | `2.3x` | `25 / 25` | `0.542` | `0.02890` | `0.684 / 0.951` |
| `DDIM` ($\eta = 0.0$) | `4` | `1.04 ms` | `4.3x` | `25 / 25` | `0.819` | `0.00610` | `0.879 / 0.966` |
| `DDIM` ($\eta = 0.0$) | `8` | `1.98 ms` | `8.3x` | `25 / 25` | `0.927` | `0.00145` | `0.949 / 0.974` |
| `DDIM` ($\eta = 0.0$) | `16` | `3.85 ms` | `16.0x` | `25 / 25` | `0.956` | `0.00084` | `0.968 / 0.979` |
| `DDIM` ($\eta = 0.0$) | `50` | `11.80 ms` | `49.2x` | `25 / 25` | `0.968` | `0.00063` | `0.974 / 0.983` |
| `DDPM` (Ancestral) | `100` | `23.90 ms` | `99.6x` | `25 / 25` | `0.971` | `0.00059` | `0.976 / 0.985` |

## Takeaways

1. **Crossover Around `8 NFE`**: At `2–4 NFE`, an un-distilled DDIM sampler is *both* slower (`2.3–4.3x`) *and* less sharp (`HQ = 0.542–0.819`) than a well-tuned `1-NFE` WGAN-GP generator (`HQ = 0.918`). By `8 NFE`, deterministic DDIM overtakes WGAN-GP on both `HQ` and `MMD^2`, though at `~8.3x` the inference cost.
2. **Opposite Failure Directions**: Notice that even at `2 NFE`, DDIM keeps high **Recall** (`0.951`, visiting all 25 regions) while **Precision** drops (`0.684`) due to large Euler-like discretization steps landing between modes. GANs fail in the opposite direction when under-regularized (high Precision, degraded Recall).
