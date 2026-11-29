# E2 lab report — the intervention

Date: 2026-06-10 (re-run 2026-11-28 under amendment A3 to log `body_norm` and
signed calibration diagnostics `conf - acc` and held-out $T^*$).

## Setup

- Same MNIST MLP as E1 (784→256→bias-free head). 80 epochs, seeds {0, 1, 2},
  SGD lr 0.1 and Adam lr 1e-3. Four arms:
  - **baseline** — unconstrained (init $\|W\|_F = 1.83$, init $\|(W_1, b_1)\|_F = 9.23$);
  - **global** — $\|W\|_F$ of the head projected to $\sqrt{10} \approx 3.162$
    after every step (fixed global temperature; note this rescales the head by
    $1.73\times$ at initialization);
  - **row** — head rows projected to unit norm after every step ($\|W\|_F = \sqrt{10}$);
  - **full** — row constraint on the head **plus** the body layer's $(W_1, b_1)$
    jointly projected to its init norm ($9.23$). Added by amendment A2 after
    the first grid exposed body leakage.
- All constraints are post-step projections, not weight-norm
  reparametrization: the radial DOF is removed from the iterate without
  changing the gradient geometry.
- Signed calibration diagnostics: `conf - acc` (mean softmax confidence minus
  test accuracy; positive = overconfident, negative = underconfident) and
  post-hoc optimal temperature $T^*$ fit on a 5k validation half of the MNIST
  test set (`T*_val`).
- Metrics: `results/e2/*.json` (24 runs); figure regenerates via `src/fig_e2.py`.

## Results (3-seed mean ± std)

| arm      | opt  | final train loss | test acc       | test ECE       | conf − acc | $T^*_{\text{val}}$ | $\|(W_1,b_1)\|$ end |
|----------|------|------------------|----------------|----------------|-----------:|-------------------:|--------------------:|
| baseline | sgd  | 0.0007 ± 0.0000  | 0.9823 ± 0.0004 | 0.0094 ± 0.0006 |    +0.0092 |               1.77 |               14.71 |
| baseline | adam | 0.0049 ± 0.0013  | 0.9803 ± 0.0008 | 0.0163 ± 0.0010 |    +0.0163 |               4.37 |               64.90 |
| global   | sgd  | 0.0129 ± 0.0004  | 0.9824 ± 0.0011 | **0.0034 ± 0.0005** | **+0.0002** |          **1.03** |               21.05 |
| global   | adam | 0.0001 ± 0.0000  | 0.9841 ± 0.0001 | 0.0102 ± 0.0001 |    +0.0101 |               2.10 |           **75.18** |
| row      | sgd  | 0.0133 ± 0.0004  | 0.9823 ± 0.0009 | **0.0035 ± 0.0006** | **+0.0002** |          **1.03** |               21.13 |
| row      | adam | 0.0001 ± 0.0000  | 0.9840 ± 0.0005 | 0.0103 ± 0.0005 |    +0.0101 |               2.05 |           **76.41** |
| full     | sgd  | 0.0519 ± 0.0009  | 0.9793 ± 0.0011 | 0.0166 ± 0.0011 | **−0.0163** |          **0.75** |                9.23 |
| full     | adam | 0.0874 ± 0.0025  | 0.9714 ± 0.0018 | 0.0201 ± 0.0023 | **−0.0195** |          **0.77** |                9.23 |

Constraint sanity: baseline head norm grows $1.83 \to 10.83$ (SGD) / $11.73$
(Adam); all constrained arms hold $\|W\|_F = 3.162$ exactly (figure panel D),
and `full` holds $\|(W_1, b_1)\|_F = 9.23$ exactly.

## Results against registered predictions

**P6 (structural floor / accuracy unchanged / ECE −30%) — PASS for SGD with
head constraints; split across the remaining arms.**

- *SGD + row/global*: train loss plateaus at ~0.013 (18× above baseline), test
  accuracy is unchanged (Δ < 0.01%), and ECE drops **63–64%** to 0.0034–0.0035,
  landing essentially at zero signed miscalibration (`conf − acc = +0.0002`,
  $T^* = 1.03$).
- *Adam + row/global*: **no floor** — Adam reaches 0.0001, 50× lower than its
  own unconstrained baseline, by driving the unconstrained body norm from 9.23
  to **75.2–76.4** (vs. 64.9 in baseline Adam and 21.1 in constrained SGD).
  Test predictions remain overconfident (`conf − acc = +0.0101`, $T^* = 2.05\text{–}2.10$).
- *full*: a genuine floor for both optimizers (0.052 / 0.087), but accuracy
  drops (0.3% SGD, 0.9% Adam) and ECE worsens relative to baseline. Signed
  diagnostics confirm **under-confidence** across every seed:
  `conf − acc = −0.0163` ($T^* = 0.75$) for SGD and `−0.0195` ($T^* = 0.77$)
  for Adam. Note also that the `full` arm keeps the unconstrained learning
  rates without manifold-specific LR retuning (see E2b's LR-transfer caveat).

**P7 (Adam–SGD gap closes) — NOT EVALUABLE AS REGISTERED on this testbed.**
The premise (Adam reaching lower loss than SGD at baseline, as in 2601) does
not hold here: baseline SGD reaches lower train loss than baseline Adam
(0.0007 vs. 0.0049, because Adam at lr 1e-3 never reaches zero train error).
P7 moves to the SAE testbed (E2b).

**P8 (global vs per-row attribution) — ANSWERED: juicing is global.** The row
and global arms are virtually identical across every metric for both optimizers
(SGD loss 0.0129 vs. 0.0133; ECE 0.0034 vs. 0.0035; $T^* = 1.03$ vs. $1.03$;
body norm 21.05 vs. 21.13). Per-row volume freedom contributes nothing
measurable beyond global scale, consistent with E1's $\rho_{\text{row}} - \rho_{\text{global}} = 0.0057$.
