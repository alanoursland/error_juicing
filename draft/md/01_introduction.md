# 1. Introduction

Late in the training of a well-behaved classifier, three curves disagree about
what is happening. The training loss falls steadily. Accuracy — train and
test — is flat. The softmax entropy collapses toward zero. Hard predictions are
not changing; only how confidently the network asserts them. The loss is buying
confidence, not competence. We call this **error juicing**.

The mechanism is structural, not incidental. For cross-entropy — and any
log-sum-exp (LSE) classification loss — the gradient with respect to logits is
$\partial L / \partial z_k = p_k - \mathbf{1}[k = y]$, where
$p = \mathrm{softmax}(z)$. Softmax probabilities are invariant under additive
shifts $z \to z + c\mathbf{1}$, while the argmax and logit ordering are
invariant under positive multiplicative scaling $z \to \alpha z$ ($\alpha > 0$)
— whereas softmax confidence and the loss are *not*. Once training examples are
separated with positive margin (more generally, whenever the aggregate scale
derivative $\sum_i (\sum_k p_{ik} z_{ik} - z_{i,y_i})$ is negative), pure
output scaling becomes a strict descent direction with no finite minimizer that
reduces loss indefinitely while leaving hard assignments, upstream features,
and normalized decision directions untouched.

Four communities have repeatedly encountered this degree of freedom and
engineered local remedies for it: calibration (weight magnification and
post-hoc temperature scaling; Guo et al., 2017; Mukhoti et al., 2020; Bai et
al., 2021), out-of-distribution detection (logit-norm growth and LogitNorm; Wei
et al., 2022), implicit-bias theory (norm divergence on separable data; Soudry
et al., 2018; Lyu and Li, 2020; Poggio et al., 2020), and hyperspherical metric
learning (normalized weights and fixed scale; Ranjan et al., 2017; Wang et al.,
2018; Deng et al., 2019). Although several papers bridge adjacent pairs of
these fields, none supplies a parameter-space radial/tangential measurement
instrument with an estimator hierarchy, whole-network vs. head-only causal
interventions, and direct measurement of optimizer transport channels across
objectives.

This paper makes the scale degree of freedom measurable, removes it causally,
measures how optimizers move along it, and evaluates standard fixes on a common
scale axis. Contributions, each tied to one experiment and figure:

1. **A measurement instrument and estimator hierarchy** (E1, Figure 1). We
   decompose final-layer motion into an exact hard-decision-preserving global
   radial direction ($\rho_{\mathrm{global}}$), a per-row subspace
   ($\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$), and a softmax shift-null
   diagnostic. On MNIST, per-step minibatch $\rho_{\mathrm{step}}$ sits near
   chance ($0.0016$), full-batch $\rho_{\mathrm{full}}$ is $0.321$, and
   epoch-displacement $\rho_{\mathrm{disp}}$ reaches $0.846 \pm 0.006$ while
   $\|W\|_F$ grows linearly in $\log t$ ($R^2 = 0.9977$) and direction drift
   decays cleanly.
2. **Causal intervention, measured body leakage, and signed under-confidence**
   (E2, Figure 2). Projecting the head onto a fixed-norm manifold floors SGD's
   loss $18\times$ above baseline, preserves test accuracy, and cuts ECE by
   63–64% ($T^*_{\mathrm{val}} = 1.03$). Under the same head constraint, Adam
   tunnels through a single homogeneous hidden layer — inflating body norm
   $\|(W_1, b_1)\|_F$ to $75\text{–}76$ vs. SGD's $21.1$ — to reach $50\times$
   lower loss than its own baseline. Pinning both head and body closes the leak
   but overshoots into measured under-confidence ($T^*_{\mathrm{val}} = 0.75\text{–}0.77$,
   $\text{conf} - \text{acc} = -0.016\text{ to }-0.020$).
3. **A closed-form scale accounting for the 2601 SAE anomaly** (E2b, Figure 3).
   In the decoder-free sparse autoencoder of arXiv:2601.06478, the ReLU-sparse
   LSE term actually opposes scale growth ($\partial\mathcal{L}_{\mathrm{LSE}}/\partial\alpha \ge 0$,
   with 100% of training examples verified to have inactive units) while the
   unbounded $-\sum_j \log\mathrm{var}(a_j)$ regularizer creates a persistent
   $-2K\log\alpha$ radial payout. That scale payout accounts for ~74% of Adam's
   loss depth; a joint norm constraint (with manifold-tuned SGD lr) reduces the
   Adam–SGD floor gap to $8.9\%$ of baseline while standardized linear-probe
   feature quality remains unchanged across all arms ($0.934\text{–}0.937$).
4. **Direct measurement of optimizer advection, diffusion, and shift-null
   drift** (E3, Figure 4). Logging exact $2\langle W, \Delta W\rangle$ and
   $\|\Delta W\|^2$ across a learning-rate grid shows that advection dominates
   norm-squared growth in both SGD and Adam ($96\text{–}99.96\%$ at the step
   level). Once cleanly separated (`adam lr=1e-4`), Adam exhibits $17\times$
   higher per-step $\rho_{\mathrm{step}}$ than SGD and advects $2.45\times$
   faster, while unseparated high-LR `adam 1e-3` masks this via tangential
   oscillation. Epoch-level Pythagorean diffusion takes over only when AdamW's
   decoupled weight decay cancels outward epoch advection at high LR. Adaptive
   updates also leak $3.4\text{–}7.1\%$ of $\|W\|_F^2$ into the softmax
   shift-null subspace $\mathbf{1}u^\top$ (vs. $0.3\%$ for SGD).
5. **A two-sided scale/shape decomposition of calibration fixes** (E4,
   Figures 5–6). Across six CIFAR-10/ResNet-18 training arms, one global
   temperature fit on a held-out validation split removes **54–85%** of every
   arm's deployed miscalibration. Miscalibration is two-sided: label smoothing
   is uniquely under-confident ($T^*_{\mathrm{dep}} = 0.79$) and doubles the
   irreducible shape residual ($0.0213$), whereas across all five overconfident
   arms deployed ECE is strictly monotone in $|\log T^*_{\mathrm{dep}}|$
   ($\text{Spearman} = +1.000$). Scale control is a two-sided dial, not an
   on/off switch.

A note on method. All twelve numbered predictions (P1–P12) were registered with
metrics and falsification thresholds before their experiments ran, with dated
amendments (A1–A3) preserving the original text alongside post-hoc diagnostics
and audit corrections (provided in the supplement). Several registered
predictions failed or split by estimator — P2 (separation-aligned inflection),
P4 on full-batch $\rho_{\mathrm{full}}$, P9 on epoch-displacement
$\rho_{\mathrm{disp}}$, P10 (monotone unsigned-$R$ correlation), and P11a/P11c.
Reporting those failures and the metric bugs we uncovered during technical audit
is what produced the sharpest findings in the paper.
