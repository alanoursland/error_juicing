# E4 lab report — fix taxonomy

Date: 2026-06-12 (audited and recomputed 2026-11-28 under amendment A3: fixed
`e4_recompute_ece.py` to fit $T^*_{\text{dep}}$ on deployed logits `z_dep` using
a 5k/5k cal-val/eval split of the CIFAR-10 test set, logged signed `conf - acc`,
and diagnosed the unsigned-$R$ metric bug and temperature-arm trajectory).

Setup: CIFAR-10, ResNet-18 (CIFAR stem, bias-free head), SGD momentum 0.9,
lr 0.1 with $\times 0.1$ drops at epochs 80/120, 160 epochs, seeds `{0, 1, 2}`.
Six arms, one regularizer at a time (`configs/e4/*.yaml`, all `wd = 0` except
`weight_decay = 5e-4`): `baseline`, `weight_decay`, `label_smoothing` (0.1),
`logitnorm` ($\tau = 0.04$), `focal` ($\gamma = 3$), and `temperature` ($T$
trained jointly on the training set for epochs 0–79, frozen for 80–159). All
arms reach train error $\le 0.07\%$. Figures regenerate via `src/fig_e4.py` and
`src/fig_e4_corrected.py`.

## Results (3-seed means)

### Table A — Training-trajectory metrics and deployed calibration (full 10k test)

| arm | legacy $R$ (ep 0→159) | $R$ (ep $\ge 40$) | $\|z_{\text{dep}}\|$ | deployed ECE | conf − acc | test acc |
|---|---:|---:|---:|---:|---:|---:|
| label_smoothing | 14.5 | 4.8 | 4.2 | 0.0692 | **−0.0549** | 0.9318 |
| weight_decay | 155.8 | 88.7 | 10.0 | **0.0278** | +0.0275 | **0.9509** |
| focal | 84.1 | 45.2 | 23.0 | 0.0296 | +0.0293 | 0.9121 |
| temperature | 554.5 | 261.6 | 39.4 | 0.0497 | +0.0496 | 0.9351 |
| baseline | 168.3 | 101.8 | 41.6 | 0.0540 | +0.0539 | 0.9300 |
| logitnorm | 48452.3 | 1264.2 | 140.6 | 0.0808 | +0.0806 | 0.9118 |

*(Note: `fig_e4.py` previously sliced `ep_R_increment[1:]`, omitting epoch 0→1;
now sums all 159 transitions cleanly. `z_dep` is $z/T_{\text{learned}}$ for
`temperature` and raw $z$ otherwise.)*

### Table B — Held-out post-hoc temperature scaling (`ece_corrected.json`)

Deterministic 50/50 split of the 10k CIFAR-10 test set: $T^*_{\text{dep}}$ is
fit by minimizing NLL of **deployed** logits `z_dep` on the 5k calibration-val
split, then evaluated on the 5k held-out eval split (zero test-set leakage).
Full-10k diagnostic removable% is also shown for reference.

| arm | ECE (5k eval) | ECE @ $T^*_{\text{dep}}$ (5k) | removable (5k / 10k) | $T^*_{\text{dep}}$ | $\log T^*_{\text{dep}}$ | sign |
|---|---:|---:|---:|---:|---:|---|
| weight_decay | 0.0273 | 0.0095 | 65% / 68% | 1.43 | +0.359 | over |
| focal | 0.0320 | 0.0149 | 54% / 63% | 1.49 | +0.398 | over |
| temperature | 0.0495 | **0.0082** | **83% / 90%** | **3.34** | **+1.206** | over |
| baseline | 0.0543 | **0.0082** | **85% / 88%** | 3.53 | +1.262 | over |
| logitnorm | 0.0810 | 0.0171 | 79% / 85% | 8.65 | +2.151 | over |
| label_smoothing | 0.0688 | **0.0213** | 69% / 69% | **0.79** | **−0.233** | **under** |

- **Spearman(ECE, $|\log T^*_{\text{dep}}|$) across all 6 arms:** `+0.429`
  (label smoothing sits on the under-confident side with a $2\times$ larger
  shape residual).
- **Spearman(ECE, $|\log T^*_{\text{dep}}|$) across all 5 overconfident arms:**
  **`+1.000`** (strictly monotone!).

## Results against registered predictions

- **P10 (monotone Spearman $\ge 0.8$ between ECE and $R$) — FALSIFIED.**
  Spearman(deployed ECE, $R$) = `+0.314` (`+0.429` vs. deployed $\|z_{\text{dep}}\|$).
  Two independent reasons: (1) miscalibration is **U-shaped** (label smoothing
  is under-confident at $\|z\| = 4.2$, `conf − acc = −0.055`, $T^* = 0.79$),
  and (2) the registered metric $R = \sum \mathrm{mean}_i [(\hat{z}_i \cdot dz_i)^2 / \|dz_i\|]$
  was **unsigned**: 48–63% of $R$ accumulated on epochs where $\|z\|$ *shrank*
  (`weight_decay`: 55.4% from shrinking epochs, net $\sum d\|z\| = +4.2$ yet
  $R = 158.8$; `logitnorm`: 62.7% from shrinking epochs, net $\sum d\|z\| = -1636$!).
  `src/common.py` is updated to class-centered signed radial displacement for
  future runs.
- **P11a (LogitNorm and weight decay reduce $R$ most) — FALSIFIED.**
  Weight decay reduces $\|z\|$ by $4.3\times$ (`10.0` vs. `41.6`), though
  unsigned $R$ masks this (`155.8` vs. `168.3`) by counting decay shrinkage as
  positive motion. LogitNorm (`wd = 0`) has a strictly 0-homogeneous loss
  $L(z/(\tau\|z\|), y)$, so with BatchNorm and zero weight decay raw $\|z\|$
  is completely unregularized and numerically unstable — spiking to `34,295`
  (seed 0, ep 17), `4,794` (seed 1, ep 21), and `6,027` (seed 2, ep 1) before
  settling at `114–215` (raw ECE `0.0808`). Even if deployed with normalized
  logits $z / (\tau \|z\|)$ ($\tau = 0.04$, fixing $\|z\| = 25$), its ECE is
  still `0.0638` (overconfident for 91.2% accuracy). Wei et al. (2022) deploy
  raw logits with `wd = 5e-4` (`configs/e4/logitnorm_wd.yaml` is provided as an
  optional control).
- **P11b (temperature arm improves ECE while reducing $R$ least) — WEAK PASS /
  DIAGNOSTIC CORRECTION.**
  Deployment-corrected, `temperature` improves ECE modestly (`0.0497` vs.
  baseline `0.0540`) while having large raw $R = 554.5$. However, **audit A3
  exposed two major errors in the earlier report's temperature analysis:**
  1. `e4_recompute_ece.py` had fit $T^*$ on raw $z$ (`8.00`, $\log T^* = 2.08$)
     instead of deployed $z/T_{\text{learned}}$ (`3.34`, $\log T^* = 1.21$).
     That single bug was the sole reason the earlier report claimed *"deployed
     ECE is not monotone in $|\log T^*|$: temperature (0.050) vs. logitnorm
     (0.081) at equal gaps 2.1–2.2."* With the bug fixed, all five
     overconfident arms are **strictly monotone (Spearman = `+1.000`)**.
  2. The earlier *"stale temperature"* narrative (*"$T = 2.39$ froze at
     mid-training and $\|z\|$ more than doubled afterwards"*) was false:
     inspecting `ep_temp` and `ep_z_norm` across all 3 seeds shows `T` spiked
     to `6.92–8.28` on epoch 0 (uncalibrated SGD momentum overshoot on a
     scalar), then *shrank* monotonically to `2.23–2.68` by epoch 79 as
     training CE juiced $1/T$ upward while raw $\|z\|$ grew to `90.2–93.3` to
     compensate. After freeze at epoch 79, $\|z\|$ grew only **+4.4%**
     (`91.7 → 95.7`), and the deployed scale $\|z\|/T$ (`39.4`) simply tracked
     baseline (`41.6`) throughout training. A jointly trained temperature under
     CE is non-identifiable with logit scale — a diagnostic scale-relocation
     experiment, not a calibration method.
- **P11c (ex-temperature Spearman improves) — FALSIFIED** (`+0.300` vs. `+0.314`).

## Headline conclusions (post-hoc, labeled as such)

1. **One global scalar repairs 54–85% of every arm's miscalibration on a
   held-out split** (63–90% diagnostic on full 10k) — confirming that most of
   what six distinct training recipes get wrong about confidence is a single
   global temperature.
2. **Miscalibration decomposes into a two-sided global-scale component and an
   arm-specific shape residual:** `label_smoothing` is the sole under-confident
   arm (`conf − acc = −0.0549`, $T^*_{\text{dep}} = 0.79$) and carries a $2\times$
   larger scale-irreparable shape residual (`ECE @ T* = 0.0213` vs. `0.0082–0.0171`
   for the other five arms); across all five overconfident arms, deployed ECE is
   strictly monotone in the deployed scale gap $|\log T^*_{\text{dep}}|$
   (Spearman `+1.000`).
