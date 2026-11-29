# 2. Theory: the radial/tangential decomposition

## 2.1 Setting

Let $h = f_\theta(x) \in \mathbb{R}^d$ be features and $z = Wh$ the logits,
$W \in \mathbb{R}^{K\times d}$. The final layer has no bias. The choice is
load-bearing: the juicing motion is $z \to \alpha z$, and with a bias, scaling
$W$ alone gives $\alpha Wh + b \neq \alpha z$. Removing the bias makes
$W$-scaling the exact generator of output scaling, matching Soudry et al.
(2018) and the bias-free final layers of predecessor work (arXiv:2502.02103). A
sensitivity run keeping the bias and projecting $(W, b)$ jointly changes
nothing qualitative (Section 3).

The loss is cross-entropy, $L(z, y) = -z_y + \mathrm{LSE}(z)$, with gradient
$\partial L / \partial z_k = p_k - \mathbf{1}[k = y]$ where
$p = \mathrm{softmax}(z)$. Softmax probabilities are invariant under additive
shifts $z \to z + c\mathbf{1}$, while the argmax and logit ordering are
invariant under positive multiplicative scaling $z \to \alpha z$ ($\alpha > 0$)
— whereas softmax probabilities themselves *sharpen* under $\alpha > 1$.

## 2.2 The master identity and the regime split

Because $z$ is degree-1 homogeneous in $W$, the loss derivative along $W$ is an
Euler identity:

$$\langle \nabla_W L, W \rangle_F = \langle \nabla_z L, z \rangle = \sum_k p_k z_k - z_y.$$

The right side is a softmax-weighted average of logits minus the true logit.
For a correctly classified example with strict margin ($z_y > \max_{k \neq y} z_k$),
it is strictly negative: scaling up reduces loss, and
$L(\alpha z) \to 0$ like $\exp(-\alpha \cdot \text{margin})$. For a
misclassified example, it turns positive for large $\alpha$: scaling up
amplifies the error linearly without bound.

Hence the regime split. Pre-separation, the batch loss has a finite optimal
scale and the radial direction is not a pure descent direction. Post-separation
(all training examples classified with strict margin), the radial direction is
a strict descent direction with no finite minimizer: loss can fall indefinitely
while hard predictions remain unchanged. More generally, the batch radial
derivative is negative whenever the batch sum $\sum_i (\sum_k p_{ik} z_{ik} - z_{i,y_i}) < 0$;
Section 3 shows that on easy data (MNIST) this scalar condition holds from
epoch 1, long before zero training error.

## 2.3 Two radial subspaces and shift symmetry

Let $G$ be a gradient or parameter update at $W$, with rows $g_j, w_j$ and unit
directions $\hat{w}_j = w_j / \|w_j\|$, $\hat{W} = W / \|W\|_F$.

**Global (canonical).** The radial subspace is $\mathrm{span}\{W\}$
(one-dimensional):

$$\rho_{\mathrm{global}} = \frac{\langle G, \hat{W} \rangle_F^2}{\|G\|_F^2}.$$

This projects onto the exact generator of $z \to \alpha z$. Under
$W \to \alpha W$ ($\alpha > 0$), the argmax, logit ordering, and logit ratios
$z_i / z_j$ are invariant; pairwise logit differences $z_i - z_j$ scale by
$\alpha$, which is precisely the confidence channel.

**Per-row.** The radial subspace is $\mathrm{span}\{e_j \hat{w}_j^\top\}$
($K$-dimensional), with $\rho_{\mathrm{row}} = \sum_j \langle g_j, \hat{w}_j\rangle^2 / \|G\|_F^2$.
Scaling rows unequally can change relative ordering and flip the argmax, so
only $\rho_{\mathrm{global}}$ is structure-preserving. Because
$W \in \mathrm{span}\{e_j \hat{w}_j^\top\}$, $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$
for every $G$. Both decompositions satisfy orthogonality, the Pythagorean
identity, and subspace invariance under $W \to \alpha W$ (verified numerically
to $10^{-10}$ in the unit test suite). Empirically the gap
$\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ is tiny (0.006 in E1; row and
global constraints coincide in E2): juicing operates almost purely through one
global scale.

**Softmax shift symmetry.** Softmax and CE are additionally invariant to
constant additive shifts $z \to z + c\mathbf{1}$, generated in weight space by
$W \to W + \mathbf{1} u^\top$. Because $\sum_k (p_k - \mathbf{1}[k=y]) = 0$,
exact CE gradients are strictly orthogonal to $\mathbf{1} u^\top$, so plain SGD
never enters this null subspace. Adaptive coordinate-wise optimizers (Adam,
AdamW) do not preserve zero row-sum, so our optimizer and logit-level
measurements track the shift-null fraction and class-centered norms alongside
raw norms.

| Quantity | Invariant under $W \to \alpha W$ ($\alpha > 0$)? |
|---|---|
| argmax prediction & train/test accuracy | yes |
| logit ordering & logit ratios $z_i / z_j$ | yes |
| normalized direction $\hat{W}$ & upstream features $h$ | yes |
| pairwise logit differences $z_i - z_j$ | **no** (scale by $\alpha$) |
| loss, softmax confidence / entropy, calibration (ECE), $\|W\|$, $\|z\|$ | **no** |

## 2.4 Estimators: where the optimizer wanders vs. where it travels

Evaluating $\rho$ on three objects answers three distinct questions:

| Estimator | Object decomposed | Question answered | MNIST late-quarter mean (E1) |
|---|---|---|---|
| $\rho_{\mathrm{step}}$ | Per-step minibatch gradient / update | Instantaneous step alignment (noise-dominated) | 0.0016 ($\approx 4\times$ chance $1/Kd$) |
| $\rho_{\mathrm{full}}$ | Full-train-set gradient at checkpoint | Radial share of expected loss reduction ($E[\Delta L] \approx -\eta\|\nabla L_{\mathrm{full}}\|^2$) | 0.321 |
| $\rho_{\mathrm{disp}}$ | Epoch displacement $W_{\mathrm{end}} - W_{\mathrm{start}}$ | Radial share of realized parameter travel | 0.846 |

Minibatch tangential noise is large and approximately unbiased, so it cancels
across steps while the consistently signed radial component accumulates. For
plain SGD, gradient and step coincide; for adaptive optimizers, $\rho$ of the
realized update ($\rho_{\mathrm{step}}$) differs from $\rho$ of the gradient
and is tracked separately (Section 6).

## 2.5 Two norm-growth channels

For any parameter update $\Delta W$ at $W$, norm-squared growth splits
identically:

$$\|W + \Delta W\|_F^2 - \|W\|_F^2 = 2\langle W, \Delta W \rangle_F + \|\Delta W\|_F^2.$$

Summing across steps $t$ within an epoch gives the exact step-level transport
budget:
- **Advection** ($\sum_t 2\langle W_t, \Delta W_t\rangle_F$): signed,
  gradient-driven radial drift (positive when moving outward, negative under
  inward forces such as weight decay).
- **Diffusion** ($\sum_t \|\Delta W_t\|_F^2$): strictly nonnegative step
  energy — tangential churn in high dimension inflates $\|W\|_F^2$ by
  Pythagoras even when $\langle W_t, \Delta W_t\rangle_F \le 0$.

Note that $\rho_{\mathrm{disp}} = \cos^2 \theta$ alone does not separate the
two channels without measuring $2\langle W, \Delta W\rangle$ and $\|\Delta W\|^2$
directly, because $|\cos \theta| = \sqrt{\rho_{\mathrm{disp}}}$ is multiplied
by the lever arm $2\|W\|$. Section 6 therefore logs both terms explicitly at
both the step and epoch scales.

## 2.6 Architecture-agnostic logit-level measurements

In deep homogeneous networks (e.g. ReLU ResNets), scale can reside in any layer
(Lyu and Li, 2020), so head-weight $\rho$ undercounts output scaling. For a
fixed probe set, let $\tilde{z}_i = z_i - \bar{z}_i \mathbf{1}$ denote
class-centered logits (removing shift-null drift), $\hat{z}_i = \tilde{z}_i(t-1)/\|\tilde{z}_i(t-1)\|$,
and $d\tilde{z}_i = \tilde{z}_i(t) - \tilde{z}_i(t-1)$. The radial fraction is
$\rho_{\mathrm{logit},i}(t) = (\hat{z}_i \cdot d\tilde{z}_i)^2 / \|d\tilde{z}_i\|^2$
and the signed radial displacement is $\hat{z}_i \cdot d\tilde{z}_i$. (Section 7
also documents a lesson from our initial E4 registration: an unsigned
$\cos^2\theta \cdot \|dz\|$ integral counts inward shrinkage under weight decay
as positive growth; signed displacement and deployed scale $\log T^*_{\mathrm{dep}}$
avoid this failure.)

## 2.7 Relation to implicit EM (interpretation)

In the predecessor implicit-EM framework (arXiv:2512.24780; arXiv:2601.06478),
$\mathrm{LSE}$ is read as a mixture marginal likelihood whose log-determinant
volume term has been omitted, leaving scale unpriced. All results in Sections
3–7 stand on the standard Euler identity above without requiring that reading;
we retain the volume-control interpretation as a unifying lens and test the
predecessor sparse autoencoder explicitly in Section 5, where an explicit
variance-log term makes the unpriced scale payout closed-form (though with
opposite sign on the LSE term itself).
