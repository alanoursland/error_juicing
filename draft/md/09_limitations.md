# 9. Limitations and Open Questions

Several limitations bound the scope of our empirical findings and point to natural follow-up work.

### Scale of benchmarks and architectures

All experiments in this paper use MNIST and CIFAR-10 with one architecture family per testbed (a single-hidden-layer MLP, ResNet-18, and a single-layer sparse autoencoder) and three random seeds per configuration. While the algebraic identities in Section 2 and the closed-form variance scaling of Section 5 are exact, all empirical magnitudes (such as $85\%$ radial epoch travel on MNIST or $54\%$ to $85\%$ temperature-removable ECE on CIFAR-10) are specific to these benchmarks. In particular, we have not yet run these measurements at transformer or language-model scale. Because logit-norm and weight-norm growth are widely observed in transformer pretraining where AdamW is standard, measuring advection, diffusion, and shift-null drift in a transformer language model is a natural next experiment.

### Testing the separation-aligned inflection

Our initial hypothesis that $\rho_{\mathrm{disp}}$ would show a sharp upward inflection at zero training error failed on MNIST because the network surpassed $95\%$ training accuracy within the first epoch, making the aggregate radial derivative negative almost immediately. Whether a pronounced inflection appears on tasks where training error stays high for many epochs before separating (such as MNIST with label noise or unaugmented CIFAR-10) remains untested.

### Locating scale across depth

Weight-level radial projection is exact only at the final bias-free linear head. As Experiment 2 demonstrates directly, even a single upstream ReLU layer allows Adam to recreate output scaling by inflating hidden-layer norms. Our logit-level measurements in Experiment 4 observe the resulting output scale regardless of depth, but they do not attribute how much scale originates in each intermediate layer. Developing a layer-wise scale-transport accounting for deep residual and attention networks remains open.

### Post-hoc calibration law and LogitNorm with weight decay

Our initial monotone hypothesis for Experiment 4 failed, partly because our original radial integral was unsigned and partly because label smoothing overshoots into under-confidence. The resulting two-sided scale/shape decomposition ($54\%$ to $85\%$ held-out ECE reduction by one scalar, and Spearman $+1.000$ across overconfident arms in $|\log T^*_{\mathrm{dep}}|$) was identified post-hoc on a single dataset and merits pre-registered replication on additional benchmarks such as CIFAR-100 or ImageNet. In addition, our one-regularizer-at-a-time ablation evaluated LogitNorm without weight decay, exposing its dependence on weight decay for raw-logit stability; running a full multi-seed control combining LogitNorm with standard weight decay ($5 \times 10^{-4}$) would directly verify where that combined recipe sits on the scale axis.

### Learning-rate transfer under manifold constraints

Experiment 2b showed that projecting iterates onto a fixed-norm sphere shifts the optimal SGD learning rate from $0.01$ down to $0.003$. In Experiment 2, the full-network constrained arm retained the unconstrained learning rates and pinned the hidden layer at $1.0\times$ its initialization norm (versus $1.73\times$ for the head). Although its under-confident sign ($T^*_{\mathrm{val}} = 0.75\text{–}0.77$) is consistent across all seeds, sweeping learning rates and target norm ratios on the full-network manifold would pin down its exact structural loss floor.

### Theory for the AdamW diffusion boundary

Experiment 3 showed empirically that plain Adam grows head norms mainly by advection across all tested learning rates, whereas high-learning-rate AdamW reaches an equilibrium where decoupled weight decay cancels outward epoch advection and tangential churn drives remaining norm growth. Extending spherical-motion dynamics (Wan et al., 2021) to characterize this boundary analytically in the presence of a nonzero radial cross-entropy gradient is an open theoretical problem.
