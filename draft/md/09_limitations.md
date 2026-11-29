# 9. Limitations and open questions

**Scale of evidence and architectures.** All experiments run on MNIST and
CIFAR-10 with one architecture family per testbed (MLP, ResNet-18, single-layer
SAE) and three seeds per configuration. The algebraic identities (Euler radial
derivative, nesting $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$, exact
advection/diffusion split, and the SAE variance-scale payout) are exact, but
all empirical magnitudes are specific to these benchmarks. In particular, **no
transformer or LLM-scale run is included**; logit- and weight-norm growth are
well documented in transformer pretraining where AdamW is the default, making a
transformer-scale E3/E4 measurement the highest-leverage next step.

**The separation-aligned inflection (P2) remains untested on late-separating
tasks.** P2 failed on MNIST because the aggregate radial derivative turns
negative within epoch 1 (~95% accuracy). Testing whether $\rho_{\mathrm{disp}}$
inflects sharply when the aggregate sign crosses zero late in training (e.g.,
label-noise MNIST or unaugmented CIFAR) remains open.

**Weight-level measurement is exact only at the head.** Deep homogeneous
networks can relocate scale into upstream layers (Lyu and Li, 2020), as E2's
body-norm measurement ($75\text{–}76$ under Adam) demonstrates directly.
Logit-level diagnostics observe deployed scale without locating which layers
supply it; a layer-wise scale-transport accounting across depth is open.

**E4's scale/shape law is post-hoc and single-dataset.** P10's monotone
unsigned-$R$ prediction was falsified (partly because unsigned
$\cos^2\theta \cdot \|dz\|$ miscounted inward shrinkage as positive growth, and
partly because label smoothing overshoots into under-confidence). The refined
two-sided scale/shape decomposition — 54–85% held-out ECE removal by one scalar
and $\text{Spearman} = +1.000$ across overconfident arms in $|\log T^*_{\mathrm{dep}}|$
— was identified post-hoc on CIFAR-10 and needs pre-registered replication on a
second dataset. Likewise, LogitNorm was evaluated in our one-regularizer-at-a-time
ablation with `wd = 0` (exposing its dependence on weight decay for raw-logit
stability); adding a full 3-seed `logitnorm + wd` control arm is left as a
direct follow-up.

**Constraint experiments and learning-rate transfer.** E2b showed that
projecting iterates onto a fixed-norm manifold changes the optimal SGD learning
rate ($0.01 \to 0.003$). E2's `full` arm retained unconstrained learning rates
and pinned the body at $1.0\times$ init norm (vs. $1.73\times$ for the head);
while its signed under-confidence ($T^* = 0.75\text{–}0.77$) is consistent
across seeds, exact loss floors under manifold-tuned learning rates were not
swept in E2.

**Theoretical characterization of the AdamW diffusion boundary.** E3 measured
that plain Adam grows $\|W\|_F^2$ primarily by advection across all tested LRs
($96\text{–}99.96\%$ at step level), whereas AdamW at high LR reaches an
equilibrium where weight decay cancels epoch advection and tangential churn
dominates net growth. Characterizing this boundary analytically as a function
of learning rate, weight decay, dimension, and separation margin (extending
spherical motion dynamics to non-zero radial CE gradients) remains open.
