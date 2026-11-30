# 7. Beyond Cross-Entropy: Sparse Autoencoder Accounting and Constructive Sweeps

Sections 3 through 6 focused on supervised cross-entropy classification. To examine how an unregularized scale degree of freedom behaves outside supervised cross-entropy, we analyze an unsupervised sparse autoencoder from predecessor work (Oursland, 2026), where Adam descended indefinitely to much lower loss than SGD despite similar downstream feature quality. We then close the empirical arc with a constructive post-training scalar sweep across frozen models from all three testbeds (MNIST MLP, CIFAR-10 ResNet-18, and MNIST SAE) and a concise summary of measurement pitfalls.

## 7.1 Closed-form scaling analysis of the sparse autoencoder

Oursland (2026) trained a single Linear($784 \to 64$)+ReLU encoder (with bias) on raw $[0, 1]$ MNIST pixels using a three-part loss $\mathcal{L}(a) = \mathcal{L}_{\mathrm{LSE}}(a) + \mathcal{L}_{\mathrm{var}}(a) + \mathcal{L}_{\mathrm{tc}}(a)$ over hidden activations $a_i = \mathrm{ReLU}(W x_i + b) \in \mathbb{R}_{\ge 0}^{K}$ ($K = 64$, batch size $B = 128$):
$$\mathcal{L}_{\mathrm{LSE}}(a) = -\sum_{i=1}^B \log \sum_{j=1}^K \exp(-a_{ij}), \qquad \mathcal{L}_{\mathrm{var}}(a) = -\sum_{j=1}^K \log(\mathrm{var}(a_j) + 10^{-6}),$$
with $\mathcal{L}_{\mathrm{tc}}(a)$ summing squared off-diagonal entries of the feature correlation matrix.

By positive homogeneity of ReLU, jointly scaling $(W, b) \to \alpha (W, b)$ ($\alpha > 0$) gives $a \to \alpha a$. Each loss term responds differently:
1. *Decorrelation ($\mathcal{L}_{\mathrm{tc}}$):* scale-invariant (up to the $10^{-8}$ denominator stabilizer).
2. *Log-sum-exp ($\mathcal{L}_{\mathrm{LSE}}$):* differentiating with respect to $\alpha$ gives
$$\frac{\partial \mathcal{L}_{\mathrm{LSE}}(\alpha a)}{\partial \alpha} = +\sum_{i=1}^B \sum_{j=1}^K r_{ij} a_{ij} \ge 0, \qquad r_{ij} = \frac{\exp(-\alpha a_{ij})}{\sum_{l=1}^K \exp(-\alpha a_{il})}.$$
Because $a_{ij} \ge 0$, the LSE term *opposes* scale growth. Whenever an example has at least one inactive unit ($\min_j a_{ij} = 0$), $-\log \sum_j \exp(-\alpha a_{ij})$ saturates as $\alpha \to \infty$ to $-\log(\#\text{inactive units}_i)$. Checking all 60,000 MNIST training examples across every trained model verifies that $100.0\%$ of examples have at least one inactive unit (means of $47.0\text{–}48.7$ inactive out of $64$ in unconstrained runs and $23.5\text{–}31.4$ in constrained runs).
3. *Variance ($\mathcal{L}_{\mathrm{var}}$):* since $\mathrm{var}(\alpha a_j) = \alpha^2 \mathrm{var}(a_j)$, scaling produces an unbounded additive decrease of $-2K \log \alpha = -128 \log \alpha$ (once $\alpha^2 \mathrm{var}(a_j) \gg 10^{-6}$), because small variance is penalized without a matching upper bound.

Thus, unlike supervised cross-entropy where LSE generates the outward radial gradient, in this autoencoder the LSE term pulls inward (baseline Adam's LSE component is $-493$, higher than constrained Adam's $-508$) while the unbounded $-\log \mathrm{var}$ regularizer supplies the persistent logarithmic outward pull.

![Figure 6: the SAE anomaly and its removal](fig_e2b_sae.png)

*Figure 6.* Decoder-free SAE on raw $[0, 1]$ MNIST pixels (100 epochs, seeds $\{1, 2, 3\}$). (A) Total loss for unconstrained baselines, constrained Adam (lr $10^{-3}$), constrained SGD at the transferred lr ($0.01$, stalled), and constrained SGD retuned to lr $0.003$. (B) Encoder norm $\|(W, b)\|_2$ trajectories. (C) Joint epoch-displacement $\rho_{\mathrm{disp}}$ for baselines. (D) Loss components for baseline Adam.

## 7.2 Empirical verification, manifold learning rate, and probe sensitivity

We train for 100 epochs on seeds $\{1, 2, 3\}$ (matching Oursland, 2026), projecting $\|(W, b)\|_2$ to its initialization value ($4.6$) after each step in the constrained arms. Downstream feature quality is evaluated with two linear probes on frozen activations: a *standardized L-BFGS probe* (z-score normalized using training-set mean and standard deviation, zero-initialized linear head, L-BFGS with strong Wolfe line search for up to 200 iterations and $L_2$ weight decay $10^{-4}$) and a *raw Adam probe* (unnormalized activations trained for 20 unshuffled epochs with Adam, lr $10^{-2}$, batch size $1024$).

| Arm | Optimizer | Final loss | $\|(W, b)\|_2$ | $\rho_{\mathrm{disp}}$ | Inactive / 64 | Probe acc (std L-BFGS) | Probe acc (raw Adam) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | SGD (lr $0.01$) | $-777.4 \pm 45.0$ | $335$ | $0.979$ | $48.7$ ($100\% \ge 1$) | $0.9367 \pm 0.001$ | $0.9198$ |
| Baseline | Adam (lr $10^{-3}$) | $-998.2 \pm 0.4$ | $1477$ | $0.944$ | $47.0$ ($100\% \ge 1$) | $0.9341 \pm 0.002$ | $0.8935$ |
| Constrained | SGD (lr $0.01$) | $+85.1 \pm 150.7$ | $4.6$ | $0.005$ | $52.7$ ($100\% \ge 1$) | $0.8477 \pm 0.065$ | $0.8459$ |
| Constrained | SGD (lr $0.003$) | $-285.7 \pm 26.3$ | $4.6$ | $0.008$ | $31.4$ ($100\% \ge 1$) | $0.9369 \pm 0.002$ | $0.9355$ |
| Constrained | Adam (lr $10^{-3}$) | $-305.3 \pm 0.3$ | $4.6$ | $0.020$ | $23.5$ ($100\% \ge 1$) | $0.9358 \pm 0.002$ | $0.9348$ |

*Table 7.* Sparse autoencoder outcomes (3-seed mean $\pm$ std).

Baseline Adam reaches $-998.2 \pm 0.4$ (matching $-999 \pm 1$ in Oursland, 2026) and baseline SGD reaches $-777.4 \pm 45.0$, with both optimizers showing high radial epoch displacement ($\rho_{\mathrm{disp}} = 0.944$ and $0.979$). Because the zero point of this multi-term loss is arbitrary, we compare additive shifts: for baseline Adam, the norm grows by $\alpha \approx 320$, producing an analytic variance shift of $-2K \log(320) \approx -739$, which exceeds the $-693$ difference between baseline Adam ($-998$) and constrained Adam ($-305$). Adding $+2K\log(\|(W,b)\|_{\mathrm{end}}/\|(W,b)\|_{\mathrm{init}})$ back puts baseline Adam at $-259 \pm 1$ and baseline SGD at $-228 \pm 42$, with the remaining $\sim 45$ offset relative to the constrained plateaus reflecting shifts in the saturated LSE and decorrelation terms.

Under the joint norm constraint, both optimizers plateau by epoch 2 (Figure 6A). Transferring SGD's unconstrained learning rate ($0.01$) onto the fixed-norm sphere causes SGD to stall at $+85 \pm 151$ (larger rates $0.03$ and $0.1$ degrade to $+217$ and $+191$ as large steps followed by projection inject angular noise). Retuning constrained SGD to lr $0.003$ yields $-285.7 \pm 26.3$ against constrained Adam's $-305.3 \pm 0.3$, shrinking the Adam-versus-SGD loss gap from $220.8$ to $19.6$ ($8.9\%$ of the baseline gap). Thus, the variance-scale term explains most of the optimizer gap reported in Oursland (2026).

Comparing the last two columns of Table 7 highlights an evaluation pitfall. Although linear separability is invariant to multiplying $a$ by $320$, the unnormalized 20-epoch Adam probe drops baseline Adam to $0.8935$ while constrained Adam reaches $0.9348$. Replacing that probe with a z-score-standardized L-BFGS probe brings all four converged models within $0.3\%$ ($0.9341$ to $0.9369$). Because our comparison changes both feature normalization and probe optimization, it does not isolate standardization from the probe optimizer alone, but it shows clearly that the apparent $4\%$ degradation on large-norm baseline Adam features is an artifact of the unnormalized short Adam probe rather than inferior representations.

## 7.3 Constructive post-training scaling sweeps across all three testbeds

To verify constructively that scalar rescaling suffices to reproduce both late-training loss reduction and the calibration U-curves with zero additional gradient steps, we freeze trained models from Section 5 (MNIST MLP), Section 6 (all six CIFAR-10 ResNet-18 checkpoints), and Section 7.2 (MNIST SAE) and sweep a single scalar multiplier $\alpha$ ($W \to \alpha W$, $z_{\mathrm{dep}} \to \alpha z_{\mathrm{dep}}$, and $(W, b) \to \alpha(W, b)$; Figure 7). Note that this check demonstrates sufficiency of post-training scalar rescaling rather than proving that training trajectories were purely scalar.

![Figure 7: constructive post-training manual juicing](fig_manual_juicing.png)

*Figure 7.* Post-training $\alpha$-sweep on frozen models with zero gradient updates (3-seed means). (A) MNIST MLP (Section 5): separated baseline SGD ($0.000\%$ train error) versus global-constrained SGD ($0.12\%$ train error), with test ECE for global-constrained SGD on the right axis. (B) MNIST SAE (Section 7.2): frozen constrained encoders scaled by $\alpha \in [0.5, 1000]$ alongside baseline final losses (dotted) and standardized probe accuracy (right axis). (C) All six CIFAR-10 ResNet-18 arms (Section 6): test ECE U-curves across $\alpha$ with dots marking deployed $\alpha = 1$.

In Figure 7A, scaling the separated MNIST baseline head drives training loss from $0.00087$ to float32 zero ($0.00$) by $\alpha = 11.3$ with zero change in test accuracy across all 29 values of $\alpha$. By contrast, global-constrained SGD (retaining $0.12\%$ training error, roughly 70 misclassified examples) lowers training loss to a finite minimum ($0.0041$ at $\alpha = 2.49$) before rising to $0.0187$ at $\alpha = 20$, illustrating both sign regimes of Section 2.2 while its test ECE trough ($0.0038$) sits near $\alpha = 0.97$. In Figure 7B, scaling frozen constrained SAE encoders by $\alpha = 1000$ lowers total loss from $-284.4$ to $-1071.4$ (Adam) and from $-267.7$ to $-1027.0$ (SGD), surpassing unconstrained baseline Adam ($-998.2$) while standardized probe accuracy stays within $10^{-4}$ of $0.936$. In Figure 7C, all six CIFAR-10 ResNet-18 arms trace smooth test ECE U-curves at zero accuracy change: weight decay and focal loss sit near their troughs ($\alpha^* = 0.69$), baseline, joint temperature, and LogitNorm sit on the overconfident right branch ($\alpha^* = 0.28$, $0.28$, and $0.11$), and label smoothing sits on the under-confident left branch ($\alpha^* = 1.40$) above its higher post-temperature floor.

## 7.4 Summary of practical measurement pitfalls

Across Sections 3 through 7, four recurring measurement traps affected naive analyses before being diagnosed and corrected:

| Measurement trap | Naive symptom | Corrected measurement |
|---|---|---|
| Per-step minibatch $\rho_{\mathrm{step}}$ (Sec. 3) | Near chance ($0.0016$) despite strong norm growth | Compare $\rho_{\mathrm{step}}$, $\rho_{\mathrm{full}}$, and $\rho_{\mathrm{disp}}$ together |
| Inferring diffusion from small $\rho_{\mathrm{disp}}$ (Sec. 4) | Adam lr $10^{-3}$ has $\rho_{\mathrm{disp}} = 0.003$ but $+1.08$/ep norm growth | Log $2\langle W, \Delta W\rangle_F$ and $\|\Delta W\|_F^2$ explicitly ($66\%\text{–}96\%$ advection) |
| Unsigned radial integral $R$ (Sec. 6) | Weight decay ($R = 156$) looks close to baseline ($168$) | Use signed class-centered $\hat{z}_c \cdot d\tilde{z}_c$ or deployed $\log T^*_{\mathrm{dep}}$ |
| Scale-sensitive probes & transferred LRs (Sec. 7) | Unnormalized Adam probe drops baseline Adam $4\%$; transferred SGD lr stalls | Standardize features with converged probe; retune LR on constrained manifolds |

*Table 8.* Summary of scale-related measurement and evaluation pitfalls observed in this study.
