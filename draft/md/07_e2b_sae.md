# 7. Beyond Cross-Entropy: Sparse Autoencoder Accounting and Rescaling Frozen Models

Sections 3 through 6 examined supervised cross-entropy classification. Outside cross-entropy, an unregularized scale degree of freedom can produce large apparent optimizer gaps even when representations match. We analyze the decoder-free sparse autoencoder of Oursland (2026), where Adam descended indefinitely to much lower loss than SGD, and then rescale frozen models across all three testbeds (MNIST MLP, CIFAR-10 ResNet-18, and MNIST SAE) to check how much of late-training loss reduction and miscalibration a single scalar reproduces.

## 7.1 Closed-form scaling analysis of the sparse autoencoder

Oursland (2026) trained a single Linear($784 \to 64$)+ReLU encoder (with bias) on raw $[0, 1]$ MNIST pixels using a three-part loss $\mathcal{L}(a) = \mathcal{L}_{\mathrm{LSE}}(a) + \mathcal{L}_{\mathrm{var}}(a) + \mathcal{L}_{\mathrm{tc}}(a)$ over hidden activations $a_i = \mathrm{ReLU}(W x_i + b) \in \mathbb{R}_{\ge 0}^{K}$ ($K = 64$, batch size $B = 128$):
$$\mathcal{L}_{\mathrm{LSE}}(a) = -\sum_{i=1}^B \log \sum_{j=1}^K \exp(-a_{ij}), \qquad \mathcal{L}_{\mathrm{var}}(a) = -\sum_{j=1}^K \log(\mathrm{var}(a_j) + 10^{-6}),$$
with $\mathcal{L}_{\mathrm{tc}}(a)$ summing squared off-diagonal entries of the feature correlation matrix.

By positive homogeneity of ReLU, jointly scaling $(W, b) \to \alpha (W, b)$ ($\alpha > 0$) gives $a \to \alpha a$. Each term responds differently:
1. *Decorrelation ($\mathcal{L}_{\mathrm{tc}}$):* scale-invariant (up to the $10^{-8}$ denominator stabilizer).
2. *Log-sum-exp ($\mathcal{L}_{\mathrm{LSE}}$):* differentiating with respect to $\alpha$ gives
$$\frac{\partial \mathcal{L}_{\mathrm{LSE}}(\alpha a)}{\partial \alpha} = +\sum_{i=1}^B \sum_{j=1}^K r_{ij} a_{ij} \ge 0, \qquad r_{ij} = \frac{\exp(-\alpha a_{ij})}{\sum_{l=1}^K \exp(-\alpha a_{il})}.$$
Because $a_{ij} \ge 0$, the LSE term *opposes* scale growth. Whenever an example has at least one inactive unit ($\min_j a_{ij} = 0$), $-\log \sum_j \exp(-\alpha a_{ij})$ saturates as $\alpha \to \infty$ to $-\log(\#\text{inactive units}_i)$. Checking all 60,000 MNIST training examples across every trained model shows that $100.0\%$ of examples have at least one inactive unit (means of $47.0\text{–}48.7$ inactive out of $64$ in unconstrained runs and $23.5\text{–}31.4$ in constrained runs).
3. *Variance ($\mathcal{L}_{\mathrm{var}}$):* since $\mathrm{var}(\alpha a_j) = \alpha^2 \mathrm{var}(a_j)$, scaling active units produces an unbounded additive decrease of $-2K_{\mathrm{active}} \log \alpha$ (equal to $-128 \log \alpha$ when all $K = 64$ units sit well above the $10^{-6}$ variance floor), because small variance is penalized without a matching upper bound.

Unlike supervised cross-entropy, where LSE generates the outward radial gradient, in this autoencoder LSE pulls inward while the unbounded $-\log \mathrm{var}$ penalty supplies the logarithmic outward pull.

![Figure 6: the SAE anomaly and its removal](fig_e2b_sae.png)

*Figure 6.* Decoder-free SAE on raw $[0, 1]$ MNIST pixels (100 epochs, seeds $\{1, 2, 3\}$). (A) Total loss for unconstrained baselines, constrained Adam (lr $10^{-3}$), constrained SGD at the transferred lr ($0.01$, stalled), and constrained SGD retuned to lr $0.003$. (B) Encoder norm $\|(W, b)\|_2$ trajectories. (C) Joint epoch-displacement $\rho_{\mathrm{disp}}$ for baselines. (D) Loss components for baseline Adam.

## 7.2 Exact endpoint attribution, constrained training, and probe sensitivity

We train for 100 epochs on seeds $\{1, 2, 3\}$ (matching Oursland, 2026), projecting $\|(W, b)\|_2$ to its initialization value ($4.6$) after each step in the constrained arms (Table 7). Baseline Adam reaches $-998.2 \pm 0.4$ (matching $-999 \pm 1$ in Oursland, 2026) and baseline SGD reaches $-777.4 \pm 45.0$, with both showing high radial epoch displacement ($\rho_{\mathrm{disp}} = 0.944$ and $0.979$).

| Arm | Optimizer | Final loss | $\|(W, b)\|_2$ | $\rho_{\mathrm{disp}}$ | Inactive / 64 | Raw Adam probe | Std L-BFGS probe |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | SGD (lr $0.01$) | $-777.4 \pm 45.0$ | $335$ | $0.979$ | $48.7$ ($100\% \ge 1$) | $0.9198$ | $0.9367 \pm 0.001$ |
| Baseline | Adam (lr $10^{-3}$) | $-998.2 \pm 0.4$ | $1477$ | $0.944$ | $47.0$ ($100\% \ge 1$) | $0.8935$ | $0.9341 \pm 0.002$ |
| Constrained | SGD (lr $0.01$) | $+85.1 \pm 150.7$ | $4.6$ | $0.005$ | $52.7$ ($100\% \ge 1$) | $0.8459$ | $0.8477 \pm 0.065$ |
| Constrained | SGD (lr $0.003$) | $-285.7 \pm 26.3$ | $4.6$ | $0.008$ | $31.4$ ($100\% \ge 1$) | $0.9355$ | $0.9369 \pm 0.002$ |
| Constrained | Adam (lr $10^{-3}$) | $-305.3 \pm 0.3$ | $4.6$ | $0.020$ | $23.5$ ($100\% \ge 1$) | $0.9348$ | $0.9358 \pm 0.002$ |

*Table 7.* Sparse autoencoder outcomes after 100 epochs (3-seed mean $\pm$ std).

To attribute the $221$-point baseline Adam-versus-SGD gap without relying on asymptotic approximations or retrained models, we froze both finished unconstrained endpoints and evaluated the exact implemented loss terms on the full training set after rescaling each endpoint to matched norms (Table 8).

| Frozen endpoint | Eval norm | Total | $\mathcal{L}_{\mathrm{LSE}}$ | $\mathcal{L}_{\mathrm{var}}$ | $\mathcal{L}_{\mathrm{tc}}$ | Units $\mathrm{var} < 10^{-4}$ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Adam | $1479$ (native) | $-998.85$ | $-493.14$ | $-559.22$ | $53.50$ | $0.00$ |
| Baseline SGD | $335$ (native) | $-777.40$ | $-498.06$ | $-333.40$ | $54.07$ | $3.33$ |
| Baseline Adam | $335$ (SGD norm) | $-809.95$ | $-494.27$ | $-369.19$ | $53.50$ | $0.00$ |
| Baseline SGD | $1479$ (Adam norm) | $-956.79$ | $-497.42$ | $-513.42$ | $54.07$ | $3.33$ |
| Baseline Adam | $4.6$ (init norm) | $-290.19$ | $-522.76$ | $+179.06$ | $53.50$ | $0.00$ |
| Baseline SGD | $4.6$ (init norm) | $-277.66$ | $-518.13$ | $+186.40$ | $54.07$ | $3.33$ |

*Table 8.* Exact term-by-term loss of the frozen unconstrained SAE endpoints evaluated at native and matched norms (3-seed means over 60,000 examples, batch size $128$).

Rescaling frozen baseline Adam down to baseline SGD's exact per-seed norm shifts its variance penalty by $+190.03$ (matching $-128 \log(\|W_{\mathrm{SGD}}\|/\|W_{\mathrm{Adam}}\|) = +190.03$ identically because $0.00$ of Adam's 64 units approach the $10^{-6}$ floor) and cuts the native $221.45$-point total gap to $32.55$ points ($85.3\%$ removed by scalar rescaling alone). Scaling baseline SGD up to Adam's norm yields a slightly smaller variance drop ($-180.02$ versus $-190.03$) because $3.33$ of SGD's 64 units are dead ($\mathrm{var} < 10^{-4}$), leaving a $42.06$-point gap. Rescaling both endpoints to the common initialization norm ($4.6$) brings them to $-290.19$ and $-277.66$ (a $12.53$-point gap, removing $94.3\%$ of the native difference) and *lowers* baseline Adam's LSE term from $-493.14$ to $-522.76$, directly confirming $\partial \mathcal{L}_{\mathrm{LSE}} / \partial \alpha \ge 0$.

Under the joint norm constraint during training, both optimizers plateau by epoch 2 (Figure 6A). Transferring SGD's unconstrained learning rate ($0.01$) onto the fixed-norm sphere causes SGD to stall at $+85 \pm 151$ (larger rates $0.03$ and $0.1$ degrade to $+217$ and $+191$ as large projected steps inject angular noise). Retuning constrained SGD to lr $0.003$ yields $-285.7 \pm 26.3$ against constrained Adam's $-305.3 \pm 0.3$, reducing the optimizer gap from $220.8$ to $19.6$ ($8.9\%$ of the baseline gap).

The choice of linear probe changed baseline Adam's measured accuracy from $89.35\%$ to $93.41\%$ (Table 7). Although linear separability is invariant to multiplying activations by $320$, the original unnormalized 20-epoch Adam probe (lr $10^{-2}$, batch size $1024$) drops baseline Adam to $89.35\%$ while constrained Adam reaches $93.48\%$. A $2 \times 2$ factorial ablation over feature normalization (raw versus z-score standardized) and probe optimizer (20-epoch Adam versus converged L-BFGS with $L_2 = 10^{-4}$) isolates both factors on the same trained encoders (3-seed means for baseline Adam / baseline SGD / constrained Adam / constrained SGD): raw Adam gives $0.8937 / 0.9214 / 0.9345 / 0.9322$; standardized Adam gives $0.9326 / 0.9366 / 0.9355 / 0.9332$; raw L-BFGS gives $0.9334 / 0.9365 / 0.9352 / 0.9331$; and standardized L-BFGS gives $0.9339 / 0.9366 / 0.9363 / 0.9339$. Either standardizing feature scale or converging the probe removes the entire $4$-percentage-point deficit, showing that the apparent accuracy gap was a probe optimization artifact caused by $320\times$ larger activations (full probe table and constrained-SGD learning-rate sweep in Appendix D).

## 7.3 Rescaling frozen models

We froze trained models from Section 5 (MNIST MLP), Section 6 (all six CIFAR-10 ResNet-18 checkpoints), and Section 7.2 (MNIST SAE) and varied a single scalar multiplier $\alpha$ ($W \to \alpha W$, $z_{\mathrm{dep}} \to \alpha z_{\mathrm{dep}}$, and $(W, b) \to \alpha(W, b)$; Figure 7) with zero additional gradient steps. This experiment tests whether scalar rescaling suffices to reproduce late-training loss decay and calibration U-curves without assuming that training trajectories were purely scalar.

![Figure 7: rescaling frozen models across all three testbeds](fig_manual_juicing.png)

*Figure 7.* Post-training $\alpha$-sweep on frozen models with zero gradient updates (3-seed means). (A) MNIST MLP (Section 5): separated baseline SGD ($0.000\%$ train error) versus global-constrained SGD ($0.12\%$ train error), with test ECE for global-constrained SGD on the right axis. (B) MNIST SAE (Section 7.2): frozen constrained encoders scaled by $\alpha \in [0.5, 1000]$ alongside baseline final losses (dotted) and standardized probe accuracy (right axis). (C) All six CIFAR-10 ResNet-18 arms (Section 6): test ECE U-curves across $\alpha$ with dots marking deployed $\alpha = 1$.

In Figure 7A, scaling the separated MNIST baseline head drives training loss from $0.00087$ to float32 zero ($0.00$) by $\alpha = 11.3$ with zero change in test accuracy across all 29 values of $\alpha$. By contrast, global-constrained SGD ($0.12\%$ training error, roughly 70 misclassified examples) reaches a finite minimum ($0.0041$ at $\alpha = 2.49$) before rising to $0.0187$ at $\alpha = 20$, realizing both convexity regimes of Section 2.2 while its test ECE trough ($0.0038$) sits near $\alpha = 0.97$. In Figure 7B, scaling frozen constrained SAE encoders by $\alpha = 1000$ lowers total loss from $-284.4$ to $-1071.4$ (Adam) and from $-267.7$ to $-1027.0$ (SGD), surpassing unconstrained baseline Adam ($-998.2$) while standardized probe accuracy stays within $10^{-4}$ of $0.936$. In Figure 7C, all six CIFAR-10 ResNet-18 arms trace smooth test ECE U-curves at zero accuracy change: weight decay and focal loss sit near their troughs ($\alpha^* = 0.69$), baseline, joint temperature, and LogitNorm sit on the overconfident right branch ($\alpha^* = 0.28$, $0.28$, and $0.11$), and label smoothing sits on the under-confident left branch ($\alpha^* = 1.40$) above its higher post-temperature residual.

## 7.4 Summary of measurement pitfalls

Table 9 collects the four scale-related measurement traps encountered in Sections 3 through 7 alongside the corrected diagnostics.

| Measurement trap | Naive symptom | Corrected measurement |
|---|---|---|
| Per-step minibatch $\rho_{\mathrm{step}}$ (Sec. 3) | Tiny ($0.0016$) despite strong norm growth | Report $\rho_{\mathrm{step}}$, $\rho_{\mathrm{full}}$, and $\rho_{\mathrm{disp}}$ with frozen batch-averaging |
| Inferring quadratic growth from small $\rho_{\mathrm{disp}}$ (Sec. 4) | Adam lr $10^{-3}$ has $\rho_{\mathrm{disp}} = 0.14$ (or $< 0.01$ mid-run) with steady norm growth | Log $2\langle W, \Delta W\rangle_F$ and $\|\Delta W\|_F^2$ at step and epoch intervals, raw and centered |
| Unsigned radial integral $R$ (Sec. 6) | Weight decay ($R = 156$) looks close to baseline ($168$) | Use signed class-centered $\hat{z}_c \cdot d\tilde{z}_c$ or deployed $\log T^*_{\mathrm{dep}}$ |
| Scale-sensitive probes & transferred LRs (Sec. 7) | Unnormalized 20-ep Adam probe drops baseline Adam $4\%$; transferred SGD lr stalls | Standardize features or converge the probe; retune LR on constrained manifolds |

*Table 9.* Scale-related measurement and evaluation pitfalls observed in this study.
