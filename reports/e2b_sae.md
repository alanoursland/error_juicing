# E2b lab report — the intervention on the 2601 SAE testbed

Date: 2026-06-10 (re-run 2026-11-28 under amendment A3 to measure ReLU sparsity
directly and evaluate a scale-invariant standardized L-BFGS linear probe
alongside the legacy unnormalized Adam probe).

Testbed: `alanoursland/implicit_em_in_neural_activations`, `encoder_study/`,
reimplemented minimally in `src/e2b_sae.py` (Linear 784→64 with bias + ReLU;
LSE + variance + decorrelation, all $\lambda = 1.0$; raw $[0,1]$ MNIST pixels;
optimal lrs: SGD 0.01, Adam 1e-3; 100 epochs; seeds `{1, 2, 3}`).

## Pre-run analysis (registered as P12) and mechanism precision

Under $a \to \alpha a$ — generated exactly by jointly scaling $(W, b)$, since
ReLU is positively homogeneous:

- The decorrelation term is scale-invariant (correlations do not change).
- The LSE term $-\sum_i \log \sum_j \exp(-\alpha a_{ij})$ has **non-negative**
  scale derivative $\partial \mathcal{L}_{\text{LSE}} / \partial \alpha = +\sum_{i,j} r_{ij} a_{ij} \ge 0$:
  it **opposes** scale growth rather than driving it, and saturates at
  $-\sum_i \log(\#\text{inactive units}_i)$ whenever $\min_j a_{ij} = 0$
  (empirically verified below: `has0 = 1.0000` on 100% of training examples).
- The variance term $-\sum_j \log(\mathrm{var}(\alpha a_j) + \epsilon)$ pays
  $-2K\log\alpha$ ($K = 64$) without bound because it penalizes small variance
  without a matching upper bound (such as $+\mathrm{var}(a)$ or a norm
  constraint).

**Important distinction from CE:** In supervised CE (E1–E4), the LSE loss
itself creates the post-separation outward radial gradient. In the 2601 SAE,
the LSE term pushes *inward* (baseline Adam's LSE is `-493`, worse than
constrained Adam's `-508`), while the unbounded $-\log \mathrm{var}(a)$
regularizer supplies the persistent $-2K\log\alpha$ outward radial payout. Both
objectives share an unpriced global scale degree of freedom, but the term
driving outward motion is different.

## Results (3-seed mean ± std)

| arm | opt | final loss | $\|(W,b)\|$ end | $\rho_{\text{disp}}$ (last 25%) | frac $\min a = 0$ | mean inactive | probe (std) | probe (raw) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | sgd | −777.4 ± 45.0 | 335.2 | 0.979 | 1.0000 | 48.7 / 64 | **0.9367 ± 0.001** | 0.9198 |
| baseline | adam | −998.2 ± 0.4 | 1476.9 | 0.944 | 1.0000 | 47.0 / 64 | **0.9341 ± 0.002** | 0.8935 |
| constrained | sgd (lr 0.01) | +85.1 ± 150.7 | 4.6 | 0.005 | 1.0000 | 52.7 / 64 | 0.8477 ± 0.065 | 0.8459 |
| constrained | sgd (lr 0.003) | −285.7 ± 26.3 | 4.6 | 0.008 | 1.0000 | 31.4 / 64 | **0.9369 ± 0.002** | 0.9355 |
| constrained | adam | −305.3 ± 0.3 | 4.6 | 0.020 | 1.0000 | 23.5 / 64 | **0.9358 ± 0.002** | 0.9348 |

**Sparsity premise verified:** Across all runs and all 60,000 training
examples, `100.0%` of examples have at least one inactive ReLU unit (mean
47.0–48.7 inactive out of 64 in baselines, 23.5–31.4 in constrained runs).

**Scale-accounting:** Adding back the predicted variance-scale payout
$\text{loss} + 2K\log(\|Wb\|_{\text{end}}/\|Wb\|_{\text{init}})$ moves
baseline Adam from `−998` to `−259 ± 1` and baseline SGD from `−777` to
`−228 ± 42` (compared to constrained floors `−305` and `−286`, with the
remaining ~45 offset accounted for by the shift in the saturated LSE and TC
terms between norm `4.6` and norm `1477`). Roughly 74% of Adam's baseline loss
depth is pure $-2K\log\alpha$ scale payout ($\alpha \approx 320\times$ vs.
SGD's $73\times$).

## Verdicts

- **P12a (anomaly reproduces) — PASS.** Baseline Adam reaches `−998.2 ± 0.4`
  against the predecessor study's `−999 ± 1`.
- **P12b (directed pursuit by both optimizers) — PASS.** $\rho_{\text{disp}}$
  exceeds `0.94` for both SGD (`0.979`) and Adam (`0.944`).
- **P12c / P7 (gap closes under constraint) — PASS after manifold LR tuning;
  FAIL at transferred lr 0.01.** With constrained SGD retuned to lr `0.003`,
  the raw Adam–SGD floor gap shrinks from `220.8` to `19.6` (**8.9%** of the
  baseline gap, well inside P7's 25% threshold).
- **P12d (probe accuracy unchanged) — PASS (and debunking an earlier
  artifact).** On the scale-invariant standardized L-BFGS probe (`probe_std`),
  all four converged models achieve identical linear-probe accuracy within
  0.3%: baseline SGD `0.9367`, baseline Adam `0.9341`, constrained SGD (0.003)
  `0.9369`, constrained Adam `0.9358`. The earlier `0.894 → 0.936` "feature
  subsidy" appearance was a **probe-scaling artifact** caused by feeding
  `1477`-norm baseline Adam activations into an unnormalized 20-epoch Adam
  probe (`probe_raw = 0.8935` vs. `probe_std = 0.9341`). Linear separability is
  scale-invariant; removing the scale DOF leaves feature quality unchanged,
  exactly as P12d predicted.

## Constrained-SGD lr sweep

`results/e2b_lr/`, 3 seeds each:

| lr (constrained SGD) | final loss | probe (std) | probe (raw) |
|---|---:|---:|---:|
| **0.003** | **−285.7 ± 26.3** | **0.9369 ± 0.002** | 0.9355 |
| 0.01 (main grid) | +85.1 ± 150.7 | 0.8477 ± 0.065 | 0.8459 |
| 0.03 | +216.7 ± 48.0 | 0.7536 ± 0.073 | 0.7530 |
| 0.1 | +191.0 ± 20.4 | 0.7974 ± 0.018 | 0.7974 |
| [constrained Adam] | −305.3 ± 0.3 | 0.9358 ± 0.002 | 0.9348 |

## Follow-up: exact endpoint norm-matched attribution & 2×2 probe ablation (`src/e2b_endpoint_rescale.py`)

Evaluated on frozen unconstrained endpoints (`results/e2b/endpoint_rescale.json`, 3-seed means over 60k examples, batch 128):

| Frozen endpoint | Eval norm | Total | LSE | Var | TC | Units var < 1e-4 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Adam | 1479 (native) | −998.85 | −493.14 | −559.22 | 53.50 | 0.00 |
| Baseline SGD | 335 (native) | −777.40 | −498.06 | −333.40 | 54.07 | 3.33 |
| Baseline Adam | 335 (SGD norm) | −809.95 | −494.27 | −369.19 | 53.50 | 0.00 |
| Baseline SGD | 1479 (Adam norm) | −956.79 | −497.42 | −513.42 | 54.07 | 3.33 |
| Baseline Adam | 4.6 (init norm) | −290.19 | −522.76 | +179.06 | 53.50 | 0.00 |
| Baseline SGD | 4.6 (init norm) | −277.66 | −518.13 | +186.40 | 54.07 | 3.33 |

- Rescaling Adam down to SGD's norm cuts the native `221.45` gap to `32.55` (**85.3%** removed without retraining); exact variance shift `+190.03` matches asymptotic `-2K log(alpha) = +190.03` identically (`0.00` dead units).
- Rescaling SGD up to Adam's norm yields `-180.02` vs `-190.03` because `3.33` units have `var < 1e-4`.
- Rescaling both to init norm `4.6` cuts the gap to `12.53` (**94.3%** removed) and lowers Adam's LSE from `-493.14` to `-522.76`.

### 2×2 linear probe ablation (3-seed means)

| arm | raw Adam | std Adam | raw L-BFGS | std L-BFGS |
|---|---:|---:|---:|---:|
| base_adam | 0.8937 | 0.9326 | 0.9334 | 0.9339 |
| base_sgd | 0.9214 | 0.9366 | 0.9365 | 0.9366 |
| cons_adam | 0.9345 | 0.9355 | 0.9352 | 0.9363 |
| cons_sgd | 0.9322 | 0.9332 | 0.9331 | 0.9339 |

Either feature standardization (`0.8937 -> 0.9326`) or L-BFGS convergence (`0.8937 -> 0.9334`) independently eliminates the entire 4% drop on `base_adam`.
