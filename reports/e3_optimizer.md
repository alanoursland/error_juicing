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

## Results (3-seed means, last quarter of training)

| opt | lr | final err | ep err=0 | $\rho_{\text{disp}}$ | $\rho_{\text{step}}$ | $\Delta\|W\|^2$/ep | adv (step) | diff (step) | adv (ep) | diff (ep) | shift% | $\|W\|$ end | ECE | acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sgd | 0.05 | 0.00000 | 8.7 | 0.782 ± 0.011 | 0.00127 | +0.473 | +0.472 | +0.002 | +0.473 | +0.001 | 0.32% | 9.98 | 0.0085 | 0.9813 |
| sgd | 0.1 | 0.00000 | 43.7 | 0.831 ± 0.006 | 0.00153 | +0.413 | +0.413 | +0.001 | +0.413 | +0.000 | 0.27% | 10.83 | 0.0094 | 0.9823 |
| adam | 1e-4 | 0.00000 | 20.0 | **0.755 ± 0.005** | **0.02640** | **+1.013** | **+1.012** | +0.000 | **+1.007** | +0.005 | 3.41% | 8.58 | 0.0112 | 0.9819 |
| adam | 3e-4 | 0.00000 | 40.3 | 0.376 ± 0.045 | **0.01622** | +0.516 | +0.513 | +0.003 | +0.502 | +0.014 | 4.17% | 9.53 | 0.0124 | 0.9825 |
| adam | 1e-3 | **0.00141** | 8.7 | 0.003 ± 0.000 | 0.00043 | +1.077 | **+1.035** | +0.042 | **+0.706** | +0.370 | 6.73% | 11.42 | 0.0163 | 0.9803 |
| adamw | 1e-4 | 0.00000 | 18.7 | 0.745 ± 0.005 | 0.02422 | +0.972 | +0.972 | +0.000 | +0.967 | +0.005 | 3.42% | 8.47 | 0.0109 | 0.9821 |
| adamw | 3e-4 | 0.00000 | 40.0 | 0.191 ± 0.011 | 0.00620 | +0.446 | +0.443 | +0.003 | +0.428 | +0.018 | 4.23% | 9.20 | 0.0124 | 0.9825 |
| adamw | 1e-3 | 0.00034 | 9.3 | 0.100 ± 0.140 | 0.02859 | +0.305 | +0.268 | +0.037 | **−0.003** | **+0.307** | 7.06% | 9.63 | 0.0140 | 0.9823 |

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
