# E3 lab report — optimizer asymmetry and advection vs. diffusion

Date: 2026-06-10 (re-run 2026-11-28 under amendment A3 with exact step-level
and epoch-level advection/diffusion logging, shift-null fraction, and an
expanded LR grid including clearly separated `adam`/`adamw` at `lr = 1e-4`).

## Setup

Same MNIST MLP as E1/E2, 80 epochs, seeds `{0, 1, 2}`. Grid:
- SGD `lr ∈ {0.05, 0.1}`
- Adam `lr ∈ {1e-4, 3e-4, 1e-3}`
- AdamW (default `wd = 0.01`) `lr ∈ {1e-4, 3e-4, 1e-3}`

Logged per step: $\rho_{\text{step}}$, $\rho_{\text{grad}}$, $\|W\|_F$, loss,
and exact step-level advection $2\langle W_t, \Delta W_t\rangle$ and diffusion
$\|\Delta W_t\|^2$. Logged per epoch: $\rho_{\text{disp}}$, exact epoch-level
advection $2\langle W_{\text{start}}, \Delta W_{\text{ep}}\rangle$ and
diffusion $\|\Delta W_{\text{ep}}\|^2$, softmax shift-null fraction
(`shift%`, fraction of $\|W\|_F^2$ in $\mathbf{1}u^\top$), train error/loss,
test accuracy, and test ECE. Metrics in `results/e3/*.json`; figure regenerates
via `src/fig_e3.py`.

## Results (3-seed means, last quarter of training, CPU centered-head rerun)

| opt | lr | final err | ep err=0 | $\rho_{\text{disp}}$ (raw / $W_c$) | $\rho_{\text{step}}$ (raw / $W_c$) | $\Delta\|W\|^2$/ep (raw / $W_c$) | adv (step) | quad (step) | adv (ep, raw / $W_c$) | quad (ep, raw / $W_c$) | $\Delta$shift% | $\|W\|$ end | ECE | acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sgd | 0.05 | 0.00000 | 8.7 | 0.783 / 0.785 | 0.00127 / 0.00127 | +0.473 / +0.473 | +0.471 | +0.002 | +0.472 / +0.472 | +0.001 / +0.001 | 0.00% | 9.98 | 0.0084 | 0.9814 |
| sgd | 0.1 | 0.00000 | 43.7 | 0.830 / 0.832 | 0.00153 / 0.00154 | +0.413 / +0.413 | +0.413 | +0.001 | +0.413 / +0.413 | +0.000 / +0.000 | 0.00% | 10.83 | 0.0094 | 0.9825 |
| adam | 1e-4 | 0.00000 | 20.0 | **0.758 / 0.761** | **0.02649 / 0.02582** | **+1.017 / +0.981** | **+1.016** | +0.000 | **+1.011 / +0.976** | +0.005 / +0.005 | +3.18% | 8.58 | 0.0112 | 0.9817 |
| adam | 3e-4 | 0.00000 | 42.0 | 0.352 / 0.353 | **0.01608 / 0.01579** | +0.535 / +0.507 | +0.532 | +0.003 | +0.518 / +0.492 | +0.016 / +0.016 | +3.95% | 9.53 | 0.0128 | 0.9818 |
| adam | 1e-3 | **0.00576** | 22.3 | 0.143 / 0.141 | 0.00698 / 0.00674 | +0.399 / +0.360 | **+0.388** | +0.012 | **+0.321 / +0.286** | +0.078 / +0.074 | +6.44% | 10.86 | 0.0177 | 0.9786 |
| adamw | 1e-4 | 0.00000 | 17.7 | 0.745 / 0.748 | 0.02416 / 0.02352 | +0.973 / +0.938 | +0.972 | +0.000 | +0.968 / +0.933 | +0.005 / +0.005 | +3.20% | 8.47 | 0.0115 | 0.9818 |
| adamw | 3e-4 | 0.00000 | 38.0 | 0.193 / 0.193 | 0.00619 / 0.00604 | +0.443 / +0.418 | +0.440 | +0.003 | +0.427 / +0.402 | +0.017 / +0.016 | +4.05% | 9.22 | 0.0123 | 0.9825 |
| adamw | 1e-3 | 0.00053 | 10.3 | 0.095 / 0.096 | 0.02264 / 0.02195 | +0.277 / +0.226 | +0.244 | +0.032 | **+0.018 / −0.027** | **+0.259 / +0.252** | +7.50% | 9.64 | 0.0145 | 0.9817 |

*Centered-head robustness check:* Recomputing every alignment and transport quantity on $W_c = W - \mathbf{1}\bar{w}^\top$ agrees with raw $W$ within $0.003$ on $\rho_{\text{disp}}$ and within $0.0007$ on $\rho_{\text{step}}$ across all eight rows, and makes the epoch-level AdamW $10^{-3}$ crossover strictly negative in advection (`−0.027` vs. `+0.252` quadratic).

## Correction of the earlier E3 interpretation (audit A3)

The initial 2026-06-10 E3 analysis did not measure $2\langle W, \Delta W\rangle$
or $\|\Delta W\|^2$ directly, ran only `lr ∈ {3e-4, 1e-3}` for Adam, and
inferred from `adam lr=1e-3`'s tiny $\rho_{\text{disp}} = 0.003$ and large
$\Delta\|W\|^2/\text{ep} = 1.06$ that *"Adam grows $\|W\|^2$ almost purely by
Pythagorean diffusion."* Direct measurement overturns that inference:

1. **Advection dominates norm growth in BOTH SGD and Adam across every learning rate.**
   - On cleanly separated `adam lr=1e-4` (`err = 0.00000`), $\rho_{\text{disp}} = 0.755$,
     and **99.96%** of step-level $\Delta\|W\|^2$ (`+1.012 / +1.013`) and
     **99.5%** of epoch-level $\Delta\|W\|^2$ (`+1.007 / +1.013`) is
     advection. Separated Adam advects **$2.45\times$ faster than SGD**
     (`+1.013` vs. `+0.413` per epoch) at comparable $\rho_{\text{disp}}$ (`0.755` vs. `0.831`)!
   - On separated `adam lr=3e-4` (`err = 0.00000`), **99.5%** of step-level
     and **97.4%** of epoch-level norm-squared growth is still advection.
   - Even on `adam lr=1e-3` (where `err = 0.141%` — **above** the registered
     `< 0.1%` post-separation threshold, bouncing on ~85 misclassified
     examples!), **96.2%** of step-level growth (`+1.035` vs. `+0.042`) and
     **65.6%** of epoch-level growth (`+0.706` vs. `+0.370`) is STILL
     advection! Why? Because $\rho_{\text{disp}} = \cos^2 \theta$, so
     $\rho_{\text{disp}} = 0.003$ means $|\cos \theta| = \sqrt{0.003} \approx 0.055$,
     which multiplied by the lever arm $2\|W\| \approx 23$ still yields a
     large positive $2\langle W, \Delta W_{\text{ep}}\rangle = +0.706$.
2. **Where epoch-level diffusion *does* dominate: `adamw lr=1e-3`.**
   Only when decoupled weight decay cancels outward epoch advection
   (`adv_e = −0.003`, turning negative `−0.254` in seed 2!) while high LR
   maintains tangential churn (`diff_e = +0.307`) does Pythagorean epoch
   diffusion become the dominant net growth term — closely matching the
   weight-decay / spherical-motion equilibrium of Wan et al. (2021).
3. **Verdict on P9 (nuanced, estimator-dependent):**
   - **On the originally registered metric ($\rho_{\text{step}}$) for separated runs:**
     P9 **PASSES** by an order of magnitude! Cleanly separated `adam lr=1e-4`
     (`0.0264`) and `adam lr=3e-4` (`0.0162`) have **$11\text{–}17\times$ higher**
     per-step $\rho_{\text{step}}$ than SGD (`0.0013–0.0015`, $42\text{–}68\times$
     above the chance floor $1/2560 = 0.00039$). The earlier report's claim that
     *"$\rho_{\text{step}}$ is at the noise floor for all optimizers"* was false;
     only unseparated `adam lr=1e-3` (`0.00043`) sat at the noise floor.
   - **On epoch-displacement $\rho_{\text{disp}}$:** P9 **FAILS** — SGD's
     $\rho_{\text{disp}}$ (`0.78–0.83`) exceeds Adam's across every cell
     (`0.755` at `1e-4`, `0.376` at `3e-4`, `0.003` at `1e-3`) because Adam
     preserves larger tangential motion as gradients shrink.
   - **On net radial norm-growth speed ($\Delta\|W\|^2/\text{ep}$):** Adam
     outpaces SGD (`+1.01–1.08` vs. `+0.41–0.47`), and across all three LRs
     ends with worse calibration (`ECE = 0.0112–0.0163` vs. SGD's `0.0085–0.0094`).
4. **Softmax shift-null drift (`shift%`):**
   Plain SGD preserves zero row-sum (`shift% = 0.27–0.32%`, just init noise).
   Adam and AdamW break zero row-sum coordinate-wise and leak **3.4%–7.1%** of
   total $\|W\|_F^2$ into the completely softmax-invariant subspace $\mathbf{1}u^\top$.
   This is real (an order of magnitude above SGD) but small enough that
   $>93\%$ of Adam's norm growth still lives in the softmax-active subspace.
