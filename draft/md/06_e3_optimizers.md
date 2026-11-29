# 6. E3 — optimizer asymmetry: advection, diffusion, and separation

We registered prediction P9: because the post-separation radial gradient is
small but persistently signed, Adam normalizes magnitude away and therefore
allocates a larger share of its realized step budget to the radial direction
than SGD ($\rho_{\mathrm{step}}(\mathrm{Adam}) > 1.5\times \rho_{\mathrm{step}}(\mathrm{SGD})$).
Direct measurement across learning rates — logging both per-step
$\rho_{\mathrm{step}}$, epoch-displacement $\rho_{\mathrm{disp}}$, and the
exact advection/diffusion identity
$\Delta\|W\|_F^2 = 2\langle W, \Delta W\rangle_F + \|\Delta W\|_F^2$ —
reveals a sharp split between separated and unseparated regimes and corrects a
subtle pitfall in reading $\rho_{\mathrm{disp}}$ alone.

![Figure 4: optimizer asymmetry and measured advection vs. diffusion](fig_e3_optimizer.png)

**Figure 4.** Same MNIST MLP, 80 epochs, seeds $\{0,1,2\}$; SGD
$\mathrm{lr} \in \{0.05, 0.1\}$, Adam and AdamW
$\mathrm{lr} \in \{10^{-4}, 3\times 10^{-4}, 10^{-3}\}$. **A.** Epoch-displacement
$\rho_{\mathrm{disp}}$ over training. **B.** Exact epoch-level decomposition
$\Delta\|W\|_F^2 = 2\langle W, \Delta W_{\mathrm{ep}}\rangle + \|\Delta W_{\mathrm{ep}}\|^2$
in the final quarter. **C.** Head norm $\|W\|_F$ trajectories.

| opt | lr | final err | $\rho_{\mathrm{disp}}$ | $\rho_{\mathrm{step}}$ | $\Delta\|W\|^2$/ep | adv (step) | diff (step) | adv (ep) | diff (ep) | shift% | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sgd | 0.05 | 0.00000 | 0.782 ± 0.011 | 0.00127 | +0.473 | +0.472 | +0.002 | +0.473 | +0.001 | 0.32% | 0.0085 |
| sgd | 0.1 | 0.00000 | 0.831 ± 0.006 | 0.00153 | +0.413 | +0.413 | +0.001 | +0.413 | +0.000 | 0.27% | 0.0094 |
| adam | 1e-4 | 0.00000 | **0.755 ± 0.005** | **0.02640** | **+1.013** | **+1.012** | +0.000 | **+1.007** | +0.005 | 3.41% | 0.0112 |
| adam | 3e-4 | 0.00000 | 0.376 ± 0.045 | **0.01622** | +0.516 | +0.513 | +0.003 | +0.502 | +0.014 | 4.17% | 0.0124 |
| adam | 1e-3 | **0.00141** | 0.003 ± 0.000 | 0.00043 | +1.077 | **+1.035** | +0.042 | **+0.706** | +0.370 | 6.73% | 0.0163 |
| adamw | 1e-4 | 0.00000 | 0.745 ± 0.005 | 0.02422 | +0.972 | +0.972 | +0.000 | +0.967 | +0.005 | 3.42% | 0.0109 |
| adamw | 3e-4 | 0.00000 | 0.191 ± 0.011 | 0.00620 | +0.446 | +0.443 | +0.003 | +0.428 | +0.018 | 4.23% | 0.0124 |
| adamw | 1e-3 | 0.00034 | 0.100 ± 0.140 | 0.02859 | +0.305 | +0.268 | +0.037 | **−0.003** | **+0.307** | 7.06% | 0.0140 |

## Four findings from direct transport measurement

**1. P9's verdict splits cleanly by estimator and separation regime.**
- On the originally registered per-step metric ($\rho_{\mathrm{step}}$),
  **separated Adam passes P9 by $11\text{–}17\times$**: `adam 1e-4`
  ($0.0264$) and `adam 3e-4` ($0.0162$) sit $42\text{–}68\times$ above the
  chance floor ($1/2560 = 0.00039$), versus SGD's $0.0013\text{–}0.0015$.
  Per-coordinate normalization *does* amplify the persistent radial step
  alignment once the data are separated.
- On epoch-displacement $\rho_{\mathrm{disp}}$, **SGD exceeds Adam across
  every learning rate** ($0.78\text{–}0.83$ vs. $0.755 \to 0.376 \to 0.003$),
  because Adam's adaptive normalization keeps tangential step sizes alive as
  gradients shrink, whereas SGD's tangential step vanishes with gradient norm.
- Meanwhile `adam 1e-3` — PyTorch's default learning rate — never cleanly
  separates under a constant schedule (final train error $0.141\%$, above the
  registered $< 0.1\%$ post-separation threshold), which drives its
  $\rho_{\mathrm{step}}$ and $\rho_{\mathrm{disp}}$ down to noise floor via
  large tangential oscillations around misclassified examples.

**2. Both SGD and Adam grow $\|W\|_F^2$ primarily by advection — not pure
diffusion.** Measuring $2\langle W, \Delta W\rangle$ and $\|\Delta W\|^2$
directly resolves a tempting misreading of $\rho_{\mathrm{disp}}$. For
cleanly separated Adam (`1e-4` and `3e-4`), **97–99.5% of epoch-level** and
**99.5–99.96% of step-level** norm-squared growth is directed advection, and
separated `adam 1e-4` advects **$2.45\times$ faster than SGD** ($+1.013$ vs.
$+0.413$ per epoch) — directly confirming why Adam sharpens confidence faster
and ends worse-calibrated across the entire grid (`ECE` $0.0112\text{–}0.0163$
vs. SGD's $0.0085\text{–}0.0094$). Even for unseparated `adam 1e-3`, where
$\rho_{\mathrm{disp}} = 0.003$ looks purely tangential, **65.6% of epoch-level**
($+0.706$ vs. $+0.370$) and **96.2% of step-level** ($+1.035$ vs. $+0.042$)
norm-squared growth is still advection: because $\rho_{\mathrm{disp}} = \cos^2 \theta$,
$|\cos \theta| = \sqrt{0.003} \approx 0.055$ multiplied by the lever arm
$2\|W\| \approx 23$ still dominates $\|\Delta W_{\mathrm{ep}}\|^2$.

**3. Where epoch-level diffusion genuinely takes over: AdamW at high LR.**
Decoupled weight decay adds an inward radial force proportional to $\|W\|$. At
`adamw 1e-3`, that inward pull cancels outward epoch advection on average
($\mathrm{adv}_{\mathrm{ep}} = -0.003$, turning strictly negative $-0.254$ in
seed 2 once separated), leaving epoch-level tangential churn
($\mathrm{diff}_{\mathrm{ep}} = +0.307$) to supply essentially all remaining
norm growth — the spherical-motion equilibrium analyzed by Wan et al. (2021)
for scale-invariant weights, here appearing on the softmax head once weight
decay balances the radial CE gradient. This directly motivates E4's
weight-decay arm and contrasts with AdamP (Heo et al., 2021), which projects
out radial updates on BatchNorm-scale-invariant layers where the radial loss
gradient is zero.

**4. Adaptive optimizers leak norm into the softmax shift-null subspace.**
Because exact CE gradients sum to zero across classes, SGD keeps the
shift-null fraction ($\mathbf{1}u^\top$) at init noise ($0.27\text{–}0.32\%$).
Coordinate-wise normalization in Adam and AdamW breaks zero row-sum, putting
**3.4%–7.1%** of $\|W\|_F^2$ into the completely softmax-invariant shift
subspace. The effect is real (an order of magnitude above SGD) yet modest:
$> 93\%$ of Adam's norm growth still increases actual logit scale.
