# 9. Limitations and Open Questions

### Scope of benchmarks and architectures

All experiments in this study evaluate small-to-medium vision models (a single-hidden-layer MNIST MLP, a single-layer MNIST sparse autoencoder, and CIFAR-10 ResNet-18) with three seeds per configuration. While the algebraic identities in Section 2 and the variance-scaling formula in Section 7.1 are exact, the empirical magnitudes (global dominance over per-row scaling, $54\%\text{–}85\%$ ECE reduction via a single temperature, and the optimizer transport shares in Section 4) come from these benchmarks and particular tested learning rates and training windows. Measuring advection, quadratic update energy, and shift-null drift in transformer language models trained with AdamW remains an open follow-up.

### Separation-aligned inflection and intra-epoch estimator separation

Our advance prediction of an inflection in $\rho_{\mathrm{global}}$ at zero training error failed on MNIST because training accuracy surpassed $95\%$ in epoch 1; testing late-separating tasks (such as noisy labels or unaugmented CIFAR-10) remains open. Similarly, while Section 3 demonstrates the separation between $\rho_{\mathrm{step}}$, $\rho_{\mathrm{full}}$, and $\rho_{\mathrm{disp}}$, isolating intra-epoch tangential noise cancellation from changes in $W$ and $\nabla L$ across steps within an epoch would require mid-epoch full-batch evaluations.

### Quantifying upstream scale leakage across depth

Weight-level radial projection is exact only at a bias-free final linear head. In Section 5, hidden-layer norm growth ($\|(W_1, b_1)\|_F \to 75\text{–}76$ under Adam) supports upstream scale leakage alongside low training loss and $T^*_{\mathrm{val}} > 2$, but hidden-layer norm growth mixes uniform feature scaling with directional feature changes. Attributing output-scale growth across intermediate layers of deep residual or attention networks remains open.

### Calibration replication, LogitNorm with weight decay, and ablations

The held-out temperature-scaling comparisons in Section 6.2 were formulated post-hoc after our advance monotone prediction failed, and should be tested with pre-registered replication on additional datasets (such as CIFAR-100 or ImageNet). Furthermore, Section 6 evaluated LogitNorm without weight decay as part of a one-regularizer-at-a-time ablation; running a multi-seed control combining LogitNorm with weight decay ($5 \times 10^{-4}$) is needed to locate the published recipe on the same scale axis. In Section 5, the full-network arm kept the unconstrained learning rates and fixed norm targets ($3.162$ and $9.23$), so sweeping learning rates and layer-norm ratios on the constrained manifold would determine the best achievable full-network plateau. Finally, in Section 7.2, our probe check switched from an unnormalized 20-epoch Adam probe to a z-score-standardized L-BFGS probe; ablating standardization separately from the probe optimizer would isolate the two effects individually.

### Analytic theory for the AdamW crossover

Section 4 observed that plain Adam grows head squared norm predominantly via linear radial drift across the tested learning rates, while AdamW at learning rate $10^{-3}$ reaches a regime where weight decay offsets epoch advection and quadratic epoch energy drives remaining growth. Extending spherical-motion dynamics (Wan et al., 2021) to characterize that boundary analytically in the presence of a nonzero radial cross-entropy gradient remains open.
