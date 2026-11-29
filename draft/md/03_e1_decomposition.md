# 3. E1 — the decomposition measured

![Figure 1: estimator hierarchy and direction-drift decay](fig_e1_thesis.png)

**Figure 1.** MNIST, 784→256 MLP with bias-free linear head, plain SGD
(lr 0.1), 150 epochs, 3 seeds. **A.** The radial fraction $\rho_{\mathrm{global}}$
under three estimators, with train error overlaid (red, log scale, right axis):
epoch displacement (blue) climbs from 0.31 to ~0.85; the full-batch gradient
(orange) rises late and noisily to 0.3–0.5; the per-step minibatch estimator
(green) remains near the noise floor (dotted: chance $1/Kd$). The
$\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ gap (purple) stays below 0.01.
**B.** $\|W\|_F$ grows $1.83 \to 11.60$ without plateau while the windowed
direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ (red, log-log) decays as a
clean power law.

## Predictions

Registered before the run (P1–P5): $\|W\|_F$ grows without bound;
$\rho_{\mathrm{global}}$ stays bounded away from 1 pre-separation and inflects
upward aligned with zero train error; direction drift decays toward zero
consistent with logarithmic direction convergence; mean late-quarter
$\rho_{\mathrm{global}} > 0.5$; and $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$
everywhere.

## Results

**Norm grows while direction drift decays (P1, P3: pass).** $\|W\|_F$ grows
$6.3\times$ ($1.83 \to 11.60$) with no plateau ($3.05 \pm 0.01\%$ relative
growth over the final quarter; falsification threshold $< 1\%$), and
post-separation $\|W\|_F$ is tightly linear in $\log t$ ($R^2 = 0.9977$). Test
accuracy remains flat at $98.26 \pm 0.04\%$ throughout, while training
responsibility entropy collapses from $0.256$ to $0.0022$ nats. The windowed
direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ decays by three orders of
magnitude ($0.55 \to 0.0005$) with late-half log-log slope
$-0.98 / -0.98 / -1.05$ across seeds 0/1/2. (On this finite window, the
asymptotic $k/(t \log^2 t)$ derivative of $1/\log t$ has a slightly steeper
local log-log slope of $-1.19$ in steps or $-1.43$ in epochs; the direction
continues to refine slowly rather than literally freezing, consistent with
logarithmic convergence.) We treat this agreement as instrument validation
against Soudry et al. (2018), not as a novel finding.

**Late travel is overwhelmingly radial (P4: split verdict).** Mean
$\rho_{\mathrm{global}}$ over the final quarter (3-seed mean ± std), by
estimator:

- Epoch displacement $\rho_{\mathrm{disp}}$: **$0.846 \pm 0.006$** (pass vs. 0.5).
- Full-batch gradient $\rho_{\mathrm{full}}$: $0.321 \pm 0.027$ (fail vs. 0.5).
- Per-step minibatch $\rho_{\mathrm{step}}$: $0.00156 \pm 0.00004$ ($\approx 4\times$ chance $1/2560 = 0.00039$).

At epoch 150, realized parameter motion is 85% radial while instantaneous
expected loss reduction is about one-third radial: tangential gradients remain
nonzero due to slow logarithmic convergence, but oscillate and largely cancel
within each epoch. The estimator hierarchy (Section 2.4) emerged from this run
via amendment A1; the noise-floor reading of the originally registered per-step
estimator is retained as the contrast.

**No separation-aligned inflection (P2: fail).** $\rho_{\mathrm{disp}}$ rises
smoothly from epoch 0 ($0.31 \to 0.68$ by epoch 10) with no inflection at the
zero-train-error epoch (epochs 31/34/37 across seeds). The registered
prediction assumed a binary separation switch; the Euler identity of Section
2.2 is instead governed by the aggregate scalar
$\sum_i (\sum_k p_{ik} z_{ik} - z_{i,y_i})$. Because the MLP exceeds ~95% train
accuracy within the first epoch, that sum is already strongly negative from the
start — which makes the instrument useful *before* full separation, while
leaving a test of the inflection on a late-separating task open (Section 9).

**Nesting and the gap (P5: pass).** $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$
holds at every one of ~210k logged comparisons with zero violations. The gap
$\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ is nonzero but tiny:
$0.0057 \pm 0.0003$ (displacement) and $0.0313 \pm 0.0009$ (full-batch).
Per-component scale drift exists, but global scale dominates by an order of
magnitude — anticipating both E2's equivalence of row and global constraints and
the empirical adequacy of single-scalar post-hoc temperature scaling.

The biased-head sensitivity run (joint $(W, b)$ projection, seed 0) reproduces
every qualitative and quantitative pattern ($\rho_{\mathrm{disp}} = 0.866$,
$\|W\|_F \to 11.60$, gap $0.0059$, per-step $\rho_{\mathrm{joint}}$ at the
noise floor). Per-seed curves appear in the supplement (`fig_e1_estimators.png`).
