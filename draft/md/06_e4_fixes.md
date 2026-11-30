# 6. Calibration Regularizers on CIFAR-10 ResNet-18

To evaluate how standard calibration regularizers interact with output scale on a deeper architecture, we train ResNet-18 (CIFAR stem, bias-free final linear head) on CIFAR-10 for 160 epochs across three seeds ($\{0, 1, 2\}$). Images are normalized per channel with mean $(0.4914, 0.4822, 0.4465)$ and standard deviation $(0.2470, 0.2435, 0.2616)$, with training augmentation consisting of random $32 \times 32$ crops (padding $4$) and random horizontal flips. All arms use SGD with momentum $0.9$, batch size $128$, and learning rate $0.1$ multiplied by $0.1$ at epochs 80 and 120.

We compare six arms, changing one component at a time relative to an unregularized baseline (zero weight decay):
1. *Baseline:* cross-entropy with zero weight decay.
2. *Weight decay:* cross-entropy with $L_2$ weight decay $5 \times 10^{-4}$.
3. *Focal loss:* focal loss with $\gamma = 3$ (Mukhoti et al., 2020), zero weight decay.
4. *Label smoothing:* cross-entropy with smoothing $\epsilon = 0.1$ (Müller et al., 2019), zero weight decay.
5. *LogitNorm:* cross-entropy on $z / (\tau \|z\|_2)$ with $\tau = 0.04$ (Wei et al., 2022), zero weight decay.
6. *Joint train-time temperature:* cross-entropy on $z / \exp(\log T)$ where scalar $\log T$ is optimized jointly with network weights on the training set for epochs 0 to 79 and frozen for epochs 80 to 159 (a diagnostic scale-relocation arm rather than post-hoc temperature scaling).

All six arms reach $\le 0.07\%$ training error. ECE is computed with 15 equal-width confidence bins on $(0, 1]$. For post-hoc temperature scaling, we split the 10,000-image CIFAR-10 test set deterministically 50/50 (random permutation, seed 0) into a 5,000-image calibration-validation split used to fit $T^*_{\mathrm{dep}}$ via L-BFGS minimizing NLL of deployed logits $z_{\mathrm{dep}}$ ($z / T_{\mathrm{learned}}$ for the temperature arm, raw $z$ otherwise) and a held-out 5,000-image evaluation split.

## 6.1 Failure of the advance monotone prediction and two-sided miscalibration

Our advance prediction was that final test ECE would correlate monotonically (Spearman $\ge 0.8$) with the integrated logit-level radial score $R = \sum_t \mathrm{mean}_i [(\hat{z}_i \cdot dz_i)^2 / \|dz_i\|_2]$ evaluated on a fixed 512-example unaugmented training probe batch. That prediction failed (Spearman $+0.31$; Figure 4A, Table 5) for two distinct reasons.

First, squaring $\hat{z}_i \cdot dz_i$ made $R$ unsigned, counting epochs where $\|z\|_2$ *shrank* as positive motion. Across the 159 epoch transitions, $55.4\%$ of weight decay's $R$ and $62.7\%$ of LogitNorm's $R$ came from shrinking epochs, making weight decay's $R$ ($155.8$) nearly match baseline's ($168.3$) despite a $4.2\times$ smaller final logit norm ($10.0$ versus $41.6$). Our codebase now computes the signed, class-centered radial displacement of Section 2.6 for future runs.

Second, plotting deployed ECE against deployed logit norm $\|z_{\mathrm{dep}}\|_2$ (Figure 4C) shows a two-sided U-shape rather than a monotone relation. Label smoothing pins $\|z_{\mathrm{dep}}\|_2 = 4.2$ via bounded targets and is strongly under-confident (mean confidence minus accuracy $= -0.0549 \pm 0.0017$, ECE $= 0.0692 \pm 0.0028$). At the opposite end, LogitNorm without weight decay ends at raw $\|z_{\mathrm{dep}}\|_2 = 140.6$ and is strongly overconfident ($+0.0806 \pm 0.0058$, ECE $= 0.0808 \pm 0.0060$). Weight decay ($0.0278 \pm 0.0014$ ECE, highest test accuracy at $95.09\%$) and focal loss ($0.0296 \pm 0.0016$ ECE) sit between the two extremes.

![Figure 4: fix taxonomy](fig_e4_fixes.png)

*Figure 4.* CIFAR-10 ResNet-18 deployed test ECE (3 seeds each) versus (A) legacy unsigned $R$ (epochs 0–159), (B) post-transient $R$ (epochs $\ge 40$), and (C) deployed test logit norm $\|z_{\mathrm{dep}}\|_2$.

| Arm | Legacy $R$ (ep 0–159) | $R$ (ep $\ge 40$) | $\|z_{\mathrm{dep}}\|_2$ | Deployed ECE (10k) | Mean conf $-$ acc | Test acc |
|---|---:|---:|---:|---:|---:|---:|
| Label smoothing | $14.5$ | $4.8$ | $4.2$ | $0.0692 \pm 0.0028$ | $-0.0549 \pm 0.0017$ | $0.9318 \pm 0.0030$ |
| Weight decay | $155.8$ | $88.7$ | $10.0$ | $0.0278 \pm 0.0014$ | $+0.0275 \pm 0.0012$ | $0.9509 \pm 0.0007$ |
| Focal loss | $84.1$ | $45.2$ | $23.0$ | $0.0296 \pm 0.0016$ | $+0.0293 \pm 0.0017$ | $0.9121 \pm 0.0040$ |
| Temperature (joint) | $554.5$ | $261.6$ | $39.4$ | $0.0497 \pm 0.0007$ | $+0.0496 \pm 0.0006$ | $0.9351 \pm 0.0009$ |
| Baseline | $168.3$ | $101.8$ | $41.6$ | $0.0540 \pm 0.0027$ | $+0.0539 \pm 0.0027$ | $0.9300 \pm 0.0042$ |
| LogitNorm (no WD) | $48452.3$ | $1264.2$ | $140.6$ | $0.0808 \pm 0.0060$ | $+0.0806 \pm 0.0058$ | $0.9118 \pm 0.0055$ |

*Table 5.* Training-trajectory and full-10k test metrics on CIFAR-10 ResNet-18 (3-seed mean $\pm$ std).

Two arms illustrate scale relocation. Because LogitNorm's loss $L(z / (\tau \|z\|_2), y)$ is 0-homogeneous in $z$, its gradient is orthogonal to $z$. With BatchNorm and zero weight decay, raw $\|z\|_2$ is unconstrained and spikes to $4{,}794\text{–}34{,}295$ across seeds during epochs 1–21 before settling at $114\text{–}215$. Even evaluating normalized logits $z / (\tau \|z\|_2)$ with $\tau = 0.04$ ($\|z\|_2 = 25$) yields ECE $0.0638$, still overconfident for $91.2\%$ accuracy; published LogitNorm recipes (Wei et al., 2022) rely on standard weight decay ($5 \times 10^{-4}$) to stabilize raw deployed logits. In the joint-temperature arm, training scalar $\log T$ alongside network weights under SGD momentum ($0.9$) caused $T$ to overshoot to $6.9\text{–}8.3$ in epoch 0 and shrink monotonically to $T_{\mathrm{learned}} = 2.39$ by epoch 79 while raw $\|z\|_2$ grew to $91.7$ to compensate; after freezing $T$ at epoch 79, raw $\|z\|_2$ rose only $4.4\%$ ($91.7 \to 95.7$), and deployed $\|z_{\mathrm{dep}}\|_2 = 39.4$ closely tracked baseline ($41.6$).

## 6.2 Post-hoc temperature scaling and remaining residuals

The following analysis is exploratory and post-hoc relative to our original monotone prediction. Table 6 and Figure 5 report held-out 5k test ECE before and after dividing deployed logits by the validation-fit scalar $T^*_{\mathrm{dep}}$ (full-10k diagnostic fits agree with $T^*_{\mathrm{dep}}$ within $0.02$ for all arms).

![Figure 5: deployment-corrected calibration](fig_e4_corrected.png)

*Figure 5.* Held-out 5k CIFAR-10 calibration analysis (3 seeds). (A) Held-out 5k ECE versus signed deployed $\log T^*_{\mathrm{dep}}$. (B) Held-out 5k ECE before and after scaling by $1/T^*_{\mathrm{dep}}$, with percentage reduction annotated.

| Arm | ECE (5k eval) | ECE at $T^*_{\mathrm{dep}}$ (5k) | Reduction (5k / 10k) | $T^*_{\mathrm{dep}}$ | $\log T^*_{\mathrm{dep}}$ |
|---|---:|---:|---:|---:|---:|
| Weight decay | $0.0273 \pm 0.0006$ | $0.0095 \pm 0.0025$ | $65\%$ / $68\%$ | $1.43 \pm 0.02$ | $+0.359$ |
| Focal loss | $0.0320 \pm 0.0025$ | $0.0149 \pm 0.0007$ | $54\%$ / $63\%$ | $1.49 \pm 0.06$ | $+0.398$ |
| Temperature (joint) | $0.0495 \pm 0.0023$ | $0.0082 \pm 0.0024$ | $83\%$ / $90\%$ | $3.34 \pm 0.12$ | $+1.206$ |
| Baseline | $0.0543 \pm 0.0029$ | $0.0082 \pm 0.0006$ | $85\%$ / $88\%$ | $3.53 \pm 0.15$ | $+1.262$ |
| LogitNorm (no WD) | $0.0810 \pm 0.0083$ | $0.0171 \pm 0.0016$ | $79\%$ / $85\%$ | $8.65 \pm 0.98$ | $+2.151$ |
| Label smoothing | $0.0688 \pm 0.0022$ | $0.0213 \pm 0.0009$ | $69\%$ / $69\%$ | $0.79 \pm 0.01$ | $-0.233$ |

*Table 6.* Held-out 5k post-hoc temperature scaling on deployed logits $z_{\mathrm{dep}}$ (3-seed mean $\pm$ std).

Single-scalar NLL-fitted temperature scaling reduces held-out 5k ECE by $54\%$ to $85\%$ across all six arms ($63\%$ to $90\%$ on the full 10k diagnostic split). On the overconfident side ($T^*_{\mathrm{dep}} > 1$), the five arms are strictly monotone in $|\log T^*_{\mathrm{dep}}|$ (exploratory Spearman $+1.000$), ordering weight decay, focal loss, joint temperature, baseline, and LogitNorm identically by scale gap and deployed ECE. Label smoothing is the sole under-confident arm ($T^*_{\mathrm{dep}} = 0.79$) and leaves the largest post-temperature ECE residual ($0.0213 \pm 0.0009$, compared with $0.0082\text{–}0.0095$ for baseline, joint temperature, and weight decay, and $0.0149\text{–}0.0171$ for focal loss and LogitNorm). Because $T^*_{\mathrm{dep}}$ minimizes NLL while evaluation uses 15-bin ECE, these post-temperature numbers measure the residual left by standard NLL-fitted temperature scaling rather than an irreducible minimum across all possible recalibrators.
