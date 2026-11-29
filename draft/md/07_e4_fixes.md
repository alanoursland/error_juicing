# 7. E4 — fix taxonomy

Five standard regularizers and interventions from the four literatures, one at
a time, on the calibration community's benchmark: CIFAR-10, ResNet-18 (CIFAR
stem, bias-free head), SGD with momentum 0.9, 160 epochs, seeds $\{0,1,2\}$.
Arms: `baseline` (no regularizer, `wd = 0`), `weight_decay` ($5 \times 10^{-4}$),
`label_smoothing` ($0.1$), `logitnorm` ($\tau = 0.04$, `wd = 0`), `focal`
($\gamma = 3$), and a diagnostic `temperature` arm ($T = \exp(\log T)$ trained
jointly on the training set for epochs 0–79, then frozen for 80–159 — a
non-identifiable scale-relocation experiment, not standard post-hoc temperature
scaling). All arms reach train error $\le 0.07\%$: every model interpolates;
they differ in the confidence scale they deploy.

The registered prediction (P10) hypothesized a monotone fix-agnostic
correlation ($\text{Spearman} \ge 0.8$) between final ECE and integrated
radial logit motion $R$. It fails ($\text{Spearman} = +0.31$) for two distinct
reasons: calibration error is **two-sided (U-shaped)** in scale, and our
originally registered metric $R = \sum_t \mathrm{mean}_i[(\hat{z}_i \cdot dz_i)^2 / \|dz_i\|]$
was **unsigned**, counting inward shrinkage under weight decay and LogitNorm
oscillation as positive radial motion (48–63% of $R$ came from epochs where
$\|z\|$ shrank; Section 2.6 documents the signed, class-centered replacement).

![Figure 5: fix taxonomy](fig_e4_fixes.png)

**Figure 5.** Deployed test ECE against **A** the legacy unsigned radial motion
$R$ (all 159 epoch transitions, log scale), **B** post-transient $R$
(epochs $\ge 40$), and **C** the deployed test logit norm $\|z_{\mathrm{dep}}\|$
($z / T_{\mathrm{learned}}$ for `temperature`, raw $z$ otherwise) — showing
the U-shape directly on the deployed confidence scale.

| arm | legacy $R$ (ep 0–159) | $R$ (ep $\ge 40$) | deployed $\|z_{\mathrm{dep}}\|$ | deployed ECE | conf − acc | acc |
|---|---:|---:|---:|---:|---:|---:|
| label_smoothing | 14.5 | 4.8 | 4.2 | 0.0692 | **−0.0549** | 0.9318 |
| weight_decay | 155.8 | 88.7 | 10.0 | **0.0278** | +0.0275 | **0.9509** |
| focal | 84.1 | 45.2 | 23.0 | 0.0296 | +0.0293 | 0.9121 |
| temperature | 554.5 | 261.6 | 39.4 | 0.0497 | +0.0496 | 0.9351 |
| baseline | 168.3 | 101.8 | 41.6 | 0.0540 | +0.0539 | 0.9300 |
| logitnorm | 48452.3 | 1264.2 | 140.6 | 0.0808 | +0.0806 | 0.9118 |

## The U-shape and two mechanistic lessons

**Miscalibration is two-sided in deployed scale.** The two worst-calibrated
arms sit at opposite ends of $\|z_{\mathrm{dep}}\|$. Label smoothing pins
$\|z_{\mathrm{dep}}\| = 4.2$ via bounded targets and lands strongly
**under-confident** (`conf − acc = −0.0549`, ECE $0.0692$ — worse than
unregularized baseline). LogitNorm (`wd = 0`) leaves raw $\|z_{\mathrm{dep}}\|$
at $140.6$ and lands heavily **overconfident** (`conf − acc = +0.0806`, ECE
$0.0808$). Weight decay ($0.0278$, best ECE and best accuracy $95.09\%$) and
focal loss ($0.0296$) sit in the middle. Both P10 and its pre-registered
fallback ("radial suppression is necessary but not sufficient") had the wrong
shape: over-suppression itself miscalibrates, matching E2's `full`-arm sign flip
in weight space.

**LogitNorm relocates scale out of the loss; without weight decay, raw logits
go unstable.** Because LogitNorm's loss $L(z / (\tau \|z\|), y)$ is strictly
0-homogeneous in $z$, the loss gradient is orthogonal to $z$ at every step.
With BatchNorm and `wd = 0` (our one-regularizer-at-a-time ablation), raw
$\|z\|$ is completely unpriced and spikes wildly during training (up to
$4{,}794\text{–}34{,}295$ across seeds in epochs 1–21) before settling at
$114\text{–}215$. Even if one deploys normalized logits $z / (\tau \|z\|)$ with
$\tau = 0.04$ (fixing $\|z\| = 25$), test ECE remains $0.0638$ (still
overconfident for $91.2\%$ accuracy). Wei et al. (2022) deploy raw logits in
recipes that include standard weight decay ($5 \times 10^{-4}$), which is what
actually bounds the deployed norm. Scale must be controlled in the *deployed
function*, not solely in the training objective.

**Joint train-time temperature is non-identifiable with logit scale.** In the
`temperature` arm, optimizing scalar $\log T$ jointly with network weights on
the training set under SGD momentum caused $T$ to spike to $6.9\text{–}8.3$ on
epoch 0 and then shrink monotonically to $T_{\mathrm{learned}} = 2.39$ by
epoch 79 while raw $\|z\|$ grew to $91.7$ to cancel it. After freezing $T$ at
epoch 79, $\|z\|$ rose only $4.4\%$ ($91.7 \to 95.7$); throughout training,
the deployed scale $\|z\| / T_{\mathrm{learned}} = 39.4$ tracked baseline
($41.6$) almost identically. Joint training relocates scale between $z$ and $T$
rather than calibrating; post-hoc temperature scaling (Guo et al., 2017) works
because it fits $T$ on a held-out validation set after weights are fixed.

## Held-out post-hoc scale/shape decomposition

To quantify how much of each arm's deployed miscalibration is purely global
scale without test-set leakage, we split the 10,000 CIFAR-10 test examples
deterministically 50/50: we fit one scalar $T^*_{\mathrm{dep}}$ minimizing NLL
of each arm's **deployed** logits $z_{\mathrm{dep}}$ on the 5,000-example
calibration split, and evaluate ECE before and after scaling on the held-out
5,000-example evaluation split. (For comparison, diagnostic full-10k fits agree
with $T^*_{\mathrm{dep}}$ to within $0.02$ across all arms.)

![Figure 6: deployment-corrected calibration](fig_e4_corrected.png)

**Figure 6.** **A.** Held-out 5k test ECE against signed deployed
$\log T^*_{\mathrm{dep}}$: label smoothing is the sole under-confident arm
($T^*_{\mathrm{dep}} = 0.79$); all five overconfident arms follow a strictly
monotone curve ($\text{Spearman} = +1.000$). **B.** Held-out 5k ECE before vs.
after one global temperature $T^*_{\mathrm{dep}}$; annotations give the
held-out scale-attributable share.

| arm | ECE (5k eval) | ECE @ $T^*_{\mathrm{dep}}$ (5k) | removable (5k / 10k) | $T^*_{\mathrm{dep}}$ | $\log T^*_{\mathrm{dep}}$ |
|---|---:|---:|---:|---:|---:|
| weight_decay | 0.0273 | 0.0095 | 65% / 68% | 1.43 | +0.359 |
| focal | 0.0320 | 0.0149 | 54% / 63% | 1.49 | +0.398 |
| temperature | 0.0495 | **0.0082** | **83% / 90%** | 3.34 | +1.206 |
| baseline | 0.0543 | **0.0082** | **85% / 88%** | 3.53 | +1.262 |
| logitnorm | 0.0810 | 0.0171 | 79% / 85% | 8.65 | +2.151 |
| label_smoothing | 0.0688 | **0.0213** | 69% / 69% | **0.79** | **−0.233** |

Three clean conclusions emerge (all post-hoc relative to P10, and labeled as
such):

1. **One global scalar repairs 54–85% of every arm's miscalibration on held-out
   data** (63–90% on full 10k). Independently confirming E1 and E2's weight-space
   finding ($\rho_{\mathrm{row}} - \rho_{\mathrm{global}} = 0.0057$), the
   dominant error across six distinct training recipes is one global
   temperature.
2. **On the overconfident side, deployed ECE is strictly monotone in
   $|\log T^*_{\mathrm{dep}}|$ ($\text{Spearman} = +1.000$).** Ordering
   weight decay ($0.36$), focal ($0.40$), temperature ($1.21$), baseline
   ($1.26$), and LogitNorm ($2.15$) matches deployed ECE ($0.0273 \to 0.0810$)
   exactly.
3. **Label smoothing uniquely combines under-confidence with shape distortion.**
   It is the only arm with $T^*_{\mathrm{dep}} < 1$ ($0.79$, `conf − acc = −0.0549`)
   and leaves an irreducible post-temperature ECE of $0.0213$ — roughly double
   the other arms ($0.0082\text{–}0.0171$) — reflecting target-shape distortion
   that no global scalar can repair.

The refined claim: **miscalibration across these fixes decomposes into a
dominant, two-sided global-scale component (54–85% of ECE) plus an arm-specific
shape residual; regularizers calibrate largely insofar as they place deployed
scale near $T^*_{\mathrm{dep}} = 1$, while label smoothing also distorts the
shape residual.**

## Constructive check: manual juicing on frozen models

To demonstrate the scale degree of freedom constructively — with zero
additional gradient steps — we freeze trained models from E2, E2b, and the
saved E4 checkpoints and sweep a single scalar multiplier $\alpha$
($W \to \alpha W$, $(W,b) \to \alpha(W,b)$, or $z \to \alpha z$; Figure 7).

![Figure 7: constructive post-training manual juicing](fig_manual_juicing.png)

**Figure 7.** Post-training $\alpha$-sweep on frozen weights (3-seed means).
**A.** E2 MNIST MLP: separated `baseline/sgd` (`0.000%` train error) plunges to
exact float32 underflow (`0.00e+00`) by $\alpha = 11.3$, whereas `global/sgd`
(`0.12%` train error) drops $3.4\times$ to a finite minimum at $\alpha = 2.49$
and rebounds — directly exhibiting Section 2.2's regime split — while test
accuracy stays strictly constant (`span = 0.0`) and test ECE traces a U-curve
with its trough right at $\alpha \approx 1$. **B.** E2b MNIST SAE: multiplying
frozen constrained $(W, b)$ by $\alpha = 1000$ drives total loss from $-284$
to **$-1071$** (Adam) and $-268$ to **$-1027$** (SGD), beating unconstrained
baseline Adam ($-998$) in a single scalar multiplication while standardized
linear-probe accuracy stays strictly flat ($0.936$, span $10^{-4}$). **C.** E4
CIFAR-10 ResNet-18 (saved checkpoints): every arm sweeps out a test ECE U-curve
at strictly flat test accuracy (`span = 0.0`), with `weight_decay` and `focal`
deployed near their troughs ($\alpha^* = 0.69$), `baseline` on the
overconfident right wall ($\alpha^* = 0.28$), and `label_smoothing` on the
under-confident left wall ($\alpha^* = 1.40$) above an elevated shape floor
($0.0289$ vs. $0.0065\text{–}0.0096$).
