# 5. E2b — a closed-form scale payout: resolving the 2601 SAE anomaly

The predecessor paper (arXiv:2601.06478) trained a decoder-free sparse
autoencoder — a single Linear($784 \to 64$)+ReLU encoder under
LSE + variance + decorrelation losses — and reported an unexplained anomaly:
Adam descends to substantially lower loss than SGD indefinitely, at similar
feature quality. This section explains the anomaly in closed form as an
unpriced scale degree of freedom, verifies the sparsity premise directly, and
closes the gap under a joint norm constraint.

## The closed form (and how it differs from CE)

Under $a \to \alpha a$, generated exactly by jointly scaling $(W, b)$ because
ReLU is positively homogeneous:

- The decorrelation term is strictly scale-invariant.
- The LSE term $-\sum_i \log \sum_j \exp(-\alpha a_{ij})$ has **non-negative**
  scale derivative $\partial \mathcal{L}_{\mathrm{LSE}} / \partial \alpha = +\sum_{i,j} r_{ij} a_{ij} \ge 0$:
  it *opposes* scale growth, and saturates to $-\sum_i \log(\#\text{inactive units}_i)$
  whenever $\min_j a_{ij} = 0$. Measuring directly across all 60,000 training
  examples in every trained model confirms this premise holds for **100.0%**
  of examples (mean 47.0–48.7 inactive units out of 64 in baselines, 23.5–31.4
  in constrained runs).
- The variance term $-\sum_j \log(\mathrm{var}(\alpha a_j) + \epsilon)$ pays
  $-2K\log\alpha$ ($K = 64$) forever, because it penalizes small variance
  without a matching upper bound.

This reveals an important mechanistic contrast with supervised cross-entropy.
In CE (Sections 3–4), the LSE objective *itself* generates the post-separation
outward radial descent direction. In the 2601 SAE, LSE pushes inward (baseline
Adam's LSE term is $-493$, worse than constrained Adam's $-508$), while the
unbounded $-\log\mathrm{var}(a)$ regularizer creates a persistent logarithmic
outward payout. Both objectives suffer from an unpriced global scale degree of
freedom, though through different loss terms.

![Figure 3: the SAE anomaly and its removal](fig_e2b_sae.png)

**Figure 3.** Faithful minimal reimplementation (architecture, losses, raw
$[0,1]$ MNIST pixels, and optimal learning rates SGD 0.01, Adam $10^{-3}$;
100 epochs; seeds $\{1,2,3\}$, matching the predecessor study). **A.** Baseline
losses descend indefinitely while constrained arms ($\|(W,b)\|$ projected to
its init norm $4.6$ after every step) plateau immediately. **B.** Baseline
$\|(W,b)\|$ grows to $335$ (SGD) and $1477$ (Adam); constrained arms hold
$4.6$. **C.** Epoch-displacement $\rho_{\mathrm{disp}}$ on $(W,b)$ exceeds
$0.94$ for both optimizers. **D.** The diverging component is the variance
term, matching the closed form.

## Results

| arm | opt | final loss | $\|(W,b)\|$ | $\rho_{\mathrm{disp}}$ | inactive / 64 | probe (std) | probe (raw) |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | sgd | −777.4 ± 45.0 | 335 | 0.979 | 48.7 (100% $\ge 1$) | **0.9367 ± 0.001** | 0.9198 |
| baseline | adam | −998.2 ± 0.4 | 1477 | 0.944 | 47.0 (100% $\ge 1$) | **0.9341 ± 0.002** | 0.8935 |
| constrained | sgd (lr 0.003) | −285.7 ± 26.3 | 4.6 | 0.008 | 31.4 (100% $\ge 1$) | **0.9369 ± 0.002** | 0.9355 |
| constrained | adam | −305.3 ± 0.3 | 4.6 | 0.020 | 23.5 (100% $\ge 1$) | **0.9358 ± 0.002** | 0.9348 |

**The anomaly reproduces and scale-accounting closes it (P12a, P12c, P7: pass).**
Baseline Adam reaches $-998.2 \pm 0.4$ (matching the predecessor paper's
$-999 \pm 1$). Adding back the predicted variance-scale payout
$\mathrm{loss} + 2K\log(\|Wb\|_{\mathrm{end}}/\|Wb\|_{\mathrm{init}})$ moves
baseline Adam to $-259 \pm 1$ and baseline SGD to $-228 \pm 42$ (with the
remaining ~45 offset vs. constrained floors $-305$ / $-286$ accounted for by
the shift in the saturated LSE and decorrelation terms). Roughly 74% of Adam's
baseline loss depth is pure $-2K\log\alpha$ scale payout ($\alpha \approx 320\times$
vs. SGD's $73\times$; SGD's higher seed variance $\pm 45$ reflects
noise-limited scale climb at fixed lr 0.01).

Under the joint norm constraint, re-tuning SGD's learning rate for the
fixed-norm manifold (lr $0.003$; transferring the unconstrained-optimal $0.01$
stalls at $+85 \pm 151$, and larger rates $0.03\text{–}0.1$ worsen further
because large steps followed by spherical projection inject noise) reduces the
raw Adam–SGD final-loss gap from $220.8$ to $19.6$ — **8.9% of the baseline
gap**, passing P7's 25% criterion on its intended testbed.

**Feature quality is unchanged — and requires a scale-invariant probe (P12d: pass).**
Evaluated with a z-score-standardized L-BFGS multinomial logistic probe
(`probe (std)`), all four converged models achieve statistically
indistinguishable accuracy: baseline SGD $0.9367$, baseline Adam $0.9341$,
constrained SGD $0.9369$, and constrained Adam $0.9358$. Notably, an
unnormalized 20-epoch Adam probe (`probe (raw)`) drops baseline Adam to
$0.8935$ purely because $320\times$-scaled activations saturate the probe's
initial softmax — a cautionary measurement lesson that linear-probe comparisons
across scale-unconstrained models must standardize features. Removing the scale
degree of freedom neither taxes nor artificially boosts feature quality; the
2601 optimizer anomaly was entirely scale.

**Both optimizers advect under persistent radial payout (P12b: pass).**
$\rho_{\mathrm{disp}} > 0.94$ for both SGD ($0.979$) and Adam ($0.944$).
When the objective supplies a persistent radial payout, both optimizers climb
it directionally.
