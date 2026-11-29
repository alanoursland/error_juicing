# 7. Experiment 4: Calibration Regularizers and Post-Training Manual Juicing

Having established the decomposition, causal constraints, and optimizer dynamics on MNIST, we turn to the standard calibration benchmark: ResNet-18 (with a CIFAR stem and bias-free linear head) trained on CIFAR-10 using SGD with momentum $0.9$, batch size $128$, and initial learning rate $0.1$ decayed by $0.1$ at epochs 80 and 120 (160 epochs, 3 seeds).

We compare six arms, changing one component at a time relative to an unregularized baseline (no weight decay):
1. *Baseline:* standard cross-entropy with zero weight decay.
2. *Weight decay:* standard cross-entropy with $L_2$ weight decay $5 \times 10^{-4}$.
3. *Focal loss:* focal loss with $\gamma = 3$ (Mukhoti et al., 2020), zero weight decay.
4. *Label smoothing:* cross-entropy with smoothing $\epsilon = 0.1$ (M\"uller et al., 2019), zero weight decay.
5. *LogitNorm:* cross-entropy on normalized logits $z / (\tau \|z\|_2)$ with $\tau = 0.04$ (Wei et al., 2022), zero weight decay.
6. *Joint train-time temperature:* cross-entropy on $z / \exp(\log T)$, where the scalar $\log T$ is optimized jointly with network weights on the training set during epochs 0 to 79 and frozen for epochs 80 to 159. Note that this arm is a diagnostic scale-relocation experiment rather than standard post-hoc temperature scaling, because $z$ and $T$ are non-identifiable during joint training.

All six arms interpolate the training set to $\le 0.07\%$ training error; they differ primarily in the confidence scale they deploy at test time.

## 7.1 Why an unsigned radial integral fails and why miscalibration is two-sided

Before running Experiment 4, we hypothesized that final test ECE would correlate monotonically (Spearman $\ge 0.8$) with an integrated logit-level radial motion score $R = \sum_t \mathrm{mean}_i [(\hat{z}_i \cdot dz_i)^2 / \|dz_i\|_2]$. That prediction failed clearly: the Spearman rank correlation between deployed ECE and $R$ across the six arms is only $+0.31$ (Figure 5A, Table 6). Examining why it failed is instructive because two separate effects were at work.

First, our initial formula for $R$ was *unsigned*: squaring $\hat{z}_i \cdot dz_i$ counted epochs in which logits shrank inward as positive radial motion. Across the 159 epoch transitions, $55.4\%$ of weight decay's $R$ and $62.7\%$ of LogitNorm's $R$ accumulated on epochs where $\|z\|_2$ actually decreased. As a result, weight decay recorded $R = 155.8$ (nearly equal to baseline's $168.3$) even though its final logit norm was $4.2\times$ smaller ($10.0$ versus $41.6$). For future runs, we replaced this metric in our codebase with the class-centered signed radial displacement defined in Section 2.6.

Second, even when plotting ECE against the actual deployed logit norm $\|z_{\mathrm{dep}}\|_2$ ($z / T_{\mathrm{learned}}$ for the temperature arm and $z$ otherwise; Figure 5C), the relationship is not monotone; it is U-shaped. The two worst-calibrated arms sit at opposite extremes of output scale. Label smoothing bounds the target probabilities, pinning $\|z_{\mathrm{dep}}\|_2 = 4.2$, and produces strongly under-confident predictions (mean confidence minus accuracy $= -0.0549$, ECE $= 0.0692$, worse than the unregularized baseline). At the opposite extreme, LogitNorm without weight decay ends with raw $\|z_{\mathrm{dep}}\|_2 = 140.6$ and heavy overconfidence (mean confidence minus accuracy $= +0.0806$, ECE $= 0.0808$). Weight decay ($0.0278$ ECE, and the highest test accuracy at $95.09\%$) and focal loss ($0.0296$ ECE) land in the calibrated middle. Just as over-constraining the MLP in Experiment 2 produced under-confidence, suppressing logit scale too far on CIFAR-10 miscalibrates from below.

![Figure 5: fix taxonomy](fig_e4_fixes.png)

*Figure 5.* CIFAR-10 ResNet-18 calibration across six arms (3 seeds each). Deployed test ECE versus (A) the legacy unsigned radial integral $R$ (epochs 0 to 159, log x-axis), (B) post-transient $R$ (epochs $\ge 40$), and (C) deployed test logit norm $\|z_{\mathrm{dep}}\|_2$, showing the two-sided U-shape directly.

| Arm | Legacy $R$ (ep 0–159) | $R$ (ep $\ge 40$) | Deployed $\|z_{\mathrm{dep}}\|_2$ | Deployed ECE | Mean conf $-$ acc | Test acc |
|---|---:|---:|---:|---:|---:|---:|
| Label smoothing | $14.5$ | $4.8$ | $4.2$ | $0.0692$ | $-0.0549$ | $0.9318$ |
| Weight decay | $155.8$ | $88.7$ | $10.0$ | $0.0278$ | $+0.0275$ | $0.9509$ |
| Focal loss | $84.1$ | $45.2$ | $23.0$ | $0.0296$ | $+0.0293$ | $0.9121$ |
| Temperature (joint) | $554.5$ | $261.6$ | $39.4$ | $0.0497$ | $+0.0496$ | $0.9351$ |
| Baseline | $168.3$ | $101.8$ | $41.6$ | $0.0540$ | $+0.0539$ | $0.9300$ |
| LogitNorm (no WD) | $48452.3$ | $1264.2$ | $140.6$ | $0.0808$ | $+0.0806$ | $0.9118$ |

*Table 6.* Experiment 4 training-trajectory and deployed test metrics on CIFAR-10 (3-seed means, 10,000 test images).

Two individual arms in Table 6 highlight how scale can relocate rather than disappear. First, LogitNorm's training objective $L(z / (\tau \|z\|_2), y)$ is strictly degree-0 homogeneous in $z$, meaning the loss gradient is orthogonal to $z$ on every step. When combined with BatchNorm and zero weight decay (our one-regularizer-at-a-time ablation), nothing bounds the raw logit norm: $\|z\|_2$ spikes wildly during early training (peaking between $4{,}794$ and $34{,}295$ across seeds in epochs 1 to 21) before settling at $114\text{–}215$. Even if one deploys the normalized logits $z / (\tau \|z\|_2)$ with $\tau = 0.04$ (which pins $\|z\|_2 = 25$), test ECE remains $0.0638$ because a norm of $25$ is still overconfident for $91.2\%$ accuracy. Published LogitNorm recipes (Wei et al., 2022) deploy raw logits alongside standard weight decay ($5 \times 10^{-4}$), and it is that weight decay that stabilizes the deployed norm.

Second, in the diagnostic joint-temperature arm, optimizing scalar $\log T$ alongside network weights under SGD momentum ($0.9$) caused $T$ to overshoot to $6.9\text{–}8.3$ in epoch 0 and then shrink monotonically to $T_{\mathrm{learned}} = 2.39$ by epoch 79 as cross-entropy pushed $1/T$ upward, while raw $\|z\|_2$ simultaneously rose to $91.7$ to compensate. After $T$ was frozen at epoch 79, raw $\|z\|_2$ increased by only $4.4\%$ ($91.7 \to 95.7$). Throughout training, the deployed ratio $\|z\|_2 / T_{\mathrm{learned}} = 39.4$ tracked the unregularized baseline ($41.6$) closely. Joint training on the training set simply redistributes scale between $z$ and $T$; post-hoc temperature scaling (Guo et al., 2017) succeeds because it fits $T$ on a held-out validation set after weights are fixed.

## 7.2 Decomposing miscalibration into global scale and shape residual

To quantify how much of each arm's miscalibration is attributable to a single global scale factor without test-set overfitting, we split the 10,000 CIFAR-10 test images deterministically into two equal halves: a 5,000-example calibration-validation split used to fit one scalar $T^*_{\mathrm{dep}}$ minimizing NLL of each arm's deployed logits $z_{\mathrm{dep}}$, and a held-out 5,000-example evaluation split used to measure ECE before and after scaling by $1 / T^*_{\mathrm{dep}}$. (For comparison, full-10k diagnostic fits agree with $T^*_{\mathrm{dep}}$ to within $0.02$ across all six arms.)

![Figure 6: deployment-corrected calibration](fig_e4_corrected.png)

*Figure 6.* Held-out post-hoc scale decomposition on CIFAR-10 (3-seed means). (A) Held-out 5k test ECE versus signed deployed $\log T^*_{\mathrm{dep}}$: label smoothing sits alone on the under-confident side ($T^*_{\mathrm{dep}} = 0.79$), while all five overconfident arms increase monotonically (Spearman $+1.000$). (B) Held-out 5k ECE before and after dividing deployed logits by $T^*_{\mathrm{dep}}$; percentages denote the scale-attributable share removed by one scalar.

| Arm | ECE (5k eval) | ECE at $T^*_{\mathrm{dep}}$ (5k) | Removable (5k / 10k) | $T^*_{\mathrm{dep}}$ | $\log T^*_{\mathrm{dep}}$ |
|---|---:|---:|---:|---:|---:|
| Weight decay | $0.0273$ | $0.0095$ | $65\%$ / $68\%$ | $1.43$ | $+0.359$ |
| Focal loss | $0.0320$ | $0.0149$ | $54\%$ / $63\%$ | $1.49$ | $+0.398$ |
| Temperature (joint) | $0.0495$ | $0.0082$ | $83\%$ / $90\%$ | $3.34$ | $+1.206$ |
| Baseline | $0.0543$ | $0.0082$ | $85\%$ / $88\%$ | $3.53$ | $+1.262$ |
| LogitNorm (no WD) | $0.0810$ | $0.0171$ | $79\%$ / $85\%$ | $8.65$ | $+2.151$ |
| Label smoothing | $0.0688$ | $0.0213$ | $69\%$ / $69\%$ | $0.79$ | $-0.233$ |

*Table 7.* Held-out post-hoc temperature scaling applied to deployed logits $z_{\mathrm{dep}}$ (3-seed means).

Three patterns stand out in Table 7 and Figure 6 (all identified post-hoc after our initial monotone prediction failed). First, a single global temperature fitted on held-out validation data removes between $54\%$ and $85\%$ of every arm's miscalibration ($63\%$ to $90\%$ on the full 10k diagnostic split). Consistent with the tiny per-row radial gap in Experiments 1 and 2, most of what six different training recipes get wrong about predictive confidence is a single global scale factor. Second, across all five overconfident arms, deployed ECE is strictly monotone in the scale gap $|\log T^*_{\mathrm{dep}}|$ (Spearman $+1.000$): ordering weight decay ($0.36$), focal loss ($0.40$), joint temperature ($1.21$), baseline ($1.26$), and LogitNorm ($2.15$) reproduces their ECE ranking ($0.0273$ to $0.0810$) exactly. Third, label smoothing differs qualitatively from the other arms: in addition to sitting on the under-confident side ($T^*_{\mathrm{dep}} = 0.79$), it leaves a post-temperature residual ECE of $0.0213$, roughly twice that of the other arms ($0.0082\text{–}0.0171$). Modifying the one-hot target distribution alters the shape of the predicted confidence distribution in a way that no single global temperature can repair.

In short, miscalibration across these regularizers decomposes into a dominant, two-sided global-scale error ($54\%$ to $85\%$ of ECE) and an arm-specific shape residual. Regularizers improve calibration primarily to the extent that they place the deployed scale close to $T^*_{\mathrm{dep}} = 1$, while label smoothing also enlarges the irreducible shape residual.

## 7.3 Constructive demonstration: manual juicing after training

The clearest way to verify that late-training loss reduction is a pure scalar degree of freedom is to reproduce it *after* training with zero gradient steps. Taking frozen trained models from Experiments 2, 2b, and 4, we multiply their outputs or weights by a single scalar $\alpha$ ($W \to \alpha W$ for Experiment 2, $(W, b) \to \alpha(W, b)$ for Experiment 2b, and $z \to \alpha z$ for the saved Experiment 4 checkpoints) and evaluate loss, accuracy, and calibration across $\alpha$ (Figure 7).

![Figure 7: constructive post-training manual juicing](fig_manual_juicing.png)

*Figure 7.* Post-training scalar $\alpha$-sweep on frozen models with zero additional training (3-seed means). (A) E2 MNIST MLP: separated baseline SGD ($0.000\%$ train error) plunges to float32 underflow ($0.00$) by $\alpha = 11.3$, while constrained global SGD ($0.12\%$ train error) drops to a finite minimum at $\alpha = 2.49$ and then rises, illustrating Section 2.2's two regimes while test ECE traces a U-curve and test accuracy stays constant. (B) E2b MNIST SAE: scaling frozen constrained encoders by $\alpha = 1000$ lowers total loss to $-1071$ (Adam) and $-1027$ (SGD), surpassing unconstrained baseline Adam ($-998$) while standardized probe accuracy stays flat at $0.936$. (C) E4 CIFAR-10 ResNet-18 checkpoints: every arm sweeps out a test ECE U-curve (dots mark deployed $\alpha = 1$) at strictly constant test accuracy.

The constructive sweep ties all three testbeds together directly:
- On the MNIST MLP (Figure 7A), scaling the frozen separated baseline head ($0.000\%$ training error) drives training loss from $0.00087$ down to exact float32 zero ($0.00$) by $\alpha = 11.3$ while test accuracy varies by exactly $0.0$ across all 29 values of $\alpha$. By contrast, the frozen global-constrained head (which has $0.12\%$ remaining training error, about 70 misclassified examples) lowers training loss $3.4\times$ to a finite minimum ($0.0041$ at $\alpha = 2.49$) and then rebounds to $0.0187$ at $\alpha = 20$ as the misclassified examples dominate, illustrating both halves of the Euler sign analysis on a single plot. Its test ECE traces a U-curve whose minimum ($0.0038$) sits right near its deployed scale ($\alpha = 0.97$).
- On the sparse autoencoder (Figure 7B), multiplying the frozen constrained encoder $(W, b)$ by $\alpha = 1000$ drops the total loss from $-284.4$ to $-1071.4$ (constrained Adam) and from $-267.7$ to $-1027.0$ (constrained SGD), surpassing unconstrained baseline Adam ($-998.2$) in a single scalar multiplication. Meanwhile, standardized linear-probe accuracy stays flat at $0.9360$ and $0.9359$ across three orders of magnitude of $\alpha$ (variation $\le 10^{-4}$).
- On the saved CIFAR-10 ResNet-18 checkpoints (Figure 7C), scaling frozen logits drives unaugmented training loss down to $3.2 \times 10^{-5}$ (weight decay) and $8.9 \times 10^{-6}$ (label smoothing) at $\alpha = 12$ while test accuracy again varies by exactly $0.0$. At the same time, every arm sweeps out a smooth test ECE U-curve showing where each training recipe landed: weight decay and focal loss sit close to their troughs ($\alpha^* = 0.69$), baseline sits on the overconfident right branch ($\alpha^* = 0.28$), and label smoothing sits on the steep under-confident left branch ($\alpha^* = 1.40$) above its elevated shape floor ($0.0289$ versus $0.0065\text{–}0.0096$).
