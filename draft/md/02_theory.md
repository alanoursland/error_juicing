# 2. Theory: Radial and Tangential Motion in Log-Sum-Exp Losses

This section sets up the geometry of output scaling in a form that can be measured during stochastic training. We derive the Euler radial identity for cross-entropy, define two nested radial subspaces alongside the softmax shift symmetry, and describe two measurement subtleties: the choice of estimator across aggregation timescales and the exact decomposition of squared-norm growth.

## 2.1 Setting and bias-free linear head

Consider a neural network mapping an input $x$ to a penultimate representation $h = f_\theta(x) \in \mathbb{R}^d$, followed by a linear classification head $z = Wh \in \mathbb{R}^K$ with $W \in \mathbb{R}^{K \times d}$. In our canonical experiments, the final linear layer omits the bias term. When a bias $b$ is present, scaling $W$ alone gives $\alpha Wh + b \neq \alpha z$, so the exact generator of $z \to \alpha z$ is joint scaling of $(W, b)$. Removing the bias makes $W \to \alpha W$ the exact generator of uniform logit scaling, matching Soudry et al. (2018). Section 3 includes a sensitivity run with a biased head using joint $(W, b)$ projection to check whether this simplification alters the dynamics.

For target class $y \in \{1, \dots, K\}$, cross-entropy loss is
$$L(z, y) = -z_y + \mathrm{LSE}(z), \qquad \mathrm{LSE}(z) = \log \sum_{k=1}^K \exp(z_k),$$
with logit gradient $\partial L / \partial z_k = p_k - \mathbf{1}[k = y]$ where $p = \mathrm{softmax}(z)$. Two symmetries of $z$ behave differently under softmax and cross-entropy. An additive constant shift $z \to z + c\mathbf{1}$ leaves $p$ and $L$ strictly invariant. Positive multiplicative scaling $z \to \alpha z$ ($\alpha > 0$) leaves the predicted class $\arg\max_k z_k$, the full ordering of class scores, and the ratios $z_i / z_j$ invariant, but multiplies pairwise differences $z_i - z_j$ by $\alpha$. Because softmax depends on pairwise differences, scaling $\alpha > 1$ sharpens $p$ and changes $L$ (as noted in Wang et al., 2017, Prop. 1; Wei et al., 2022, Props. 3.1–3.2; Prieto et al., 2025).

## 2.2 The Euler radial identity and sign regimes

Because $z = Wh$ is degree-1 homogeneous in $W$, Euler's theorem connects the directional derivative along $W$ in weight space to the directional derivative along $z$ in logit space:
$$\langle \nabla_W L, W \rangle_F = \langle \nabla_z L, z \rangle = \sum_{k=1}^K p_k z_k - z_y,$$
where $\langle A, B \rangle_F = \mathrm{tr}(A^\top B)$ is the Frobenius inner product.

The right-hand side is a softmax-weighted average of the logits minus the true-class logit $z_y$:
- On an example classified correctly with strict margin ($z_y > \max_{k \neq y} z_k$), every convex combination of logits is strictly below $z_y$, so $\sum_k p_k z_k - z_y < 0$. Scaling up $\alpha$ reduces the loss toward zero like $\exp(-\alpha \cdot \text{margin})$.
- On a misclassified example ($z_y < \max_{k \neq y} z_k$), $\sum_k p_k z_k \to \max_k z_k > z_y$ for large $\alpha$, making the radial derivative positive so that loss grows linearly with $\alpha$.

Summing across a training set of $N$ examples yields two regimes. While many examples are misclassified, opposing positive derivatives create a finite optimal scale $\alpha^*$ for a fixed direction $\hat{W}$. Once all examples are separated with strict margin, every term is negative and $W$ is a strict descent direction with no finite minimizer. Even before zero training error is reached, the aggregate derivative $\sum_{i=1}^N (\sum_k p_{ik} z_{ik} - z_{i,y_i})$ turns negative once correctly classified examples outweigh misclassified ones in the sum.

## 2.3 Two radial subspaces and the shift-null subspace

Let $G \in \mathbb{R}^{K \times d}$ denote a gradient or parameter update $\Delta W$ at $W$, with rows $g_j, w_j \in \mathbb{R}^d$, unit rows $\hat{w}_j = w_j / \|w_j\|_2$, and unit matrix direction $\hat{W} = W / \|W\|_F$.

The *global radial subspace* is the one-dimensional span $\mathrm{span}\{W\}$. Writing $G_{\mathrm{rad}} = \langle G, \hat{W} \rangle_F \hat{W}$ and $G_{\mathrm{tan}} = G - G_{\mathrm{rad}}$, we define the global radial fraction as the share of *squared* norm lying along $\hat{W}$:
$$\rho_{\mathrm{global}}(G, W) = \frac{\|G_{\mathrm{rad}}\|_F^2}{\|G\|_F^2} = \frac{\langle G, \hat{W} \rangle_F^2}{\|G\|_F^2} = \cos^2 \theta \in [0, 1],$$
where $\theta$ is the angle between $G$ and $W$. Note the distinction between squared-norm share ($\rho_{\mathrm{global}} = \cos^2\theta$) and linear magnitude ratio ($|\cos\theta| = \sqrt{\rho_{\mathrm{global}}}$): for example, $\rho_{\mathrm{global}} = 0.85$ means $85\%$ of the squared update norm is radial, while the radial component's Euclidean length is $\sqrt{0.85} \approx 0.92$ of $\|G\|_F$ (and the tangential component's length is $\sqrt{0.15} \approx 0.39$ of $\|G\|_F$). Motion along $\mathrm{span}\{W\}$ scales all logits uniformly and leaves hard predictions intact (Table 1).

The *per-row radial subspace* is the $K$-dimensional span $\mathrm{span}\{e_1 \hat{w}_1^\top, \dots, e_K \hat{w}_K^\top\}$ with
$$\rho_{\mathrm{row}}(G, W) = \frac{\sum_{j=1}^K \langle g_j, \hat{w}_j \rangle^2}{\|G\|_F^2}.$$
Unequal scaling of rows can change logit orderings and flip predictions (e.g., scaling $z = (1.0, 0.9)$ by $(1, 2)$ reverses the argmax), so only $\rho_{\mathrm{global}}$ is hard-prediction-preserving. Because $W \in \mathrm{span}\{e_j \hat{w}_j^\top\}$, every matrix $G$ satisfies the nesting inequality $\rho_{\mathrm{row}}(G, W) \ge \rho_{\mathrm{global}}(G, W)$. Both decompositions satisfy orthogonality, the Pythagorean identity, and subspace invariance under $W \to \alpha W$ (verified in double precision to $10^{-10}$ in our unit tests).

Finally, softmax shift invariance ($z \to z + c\mathbf{1}$) corresponds in head weights to $W \to W + \mathbf{1} u^\top$. Since $\sum_k (p_k - \mathbf{1}[k = y]) = 0$, every cross-entropy gradient is orthogonal to $\mathbf{1} u^\top$, so plain SGD cannot add squared norm in this null subspace. Adaptive coordinate-wise updates (Adam, AdamW) do not preserve zero row-sum and can drift into $\mathbf{1} u^\top$. We therefore track both the shift-null squared-norm fraction $K\|\bar{w}\|_2^2 / \|W\|_F^2$ (where $\bar{w} = \frac{1}{K}\sum_j w_j$) and the change in shift-null squared norm relative to total squared-norm growth from epoch 0 onward.

| Quantity | Invariant under $W \to \alpha W$ ($\alpha > 0$)? |
|---|---|
| Predicted class ($\arg\max_k z_k$) and train/test accuracy | Yes |
| Class ordering and logit ratios $z_i / z_j$ | Yes |
| Normalized head direction $\hat{W}$ and upstream features $h$ | Yes |
| Pairwise logit differences $z_i - z_j$ | No (scale linearly by $\alpha$) |
| Cross-entropy loss, softmax entropy, ECE, $\|W\|_F$, $\|z\|_2$ | No |

*Table 1.* Quantities preserved and altered by motion along $\mathrm{span}\{W\}$.

## 2.4 Three estimators of $\rho_{\mathrm{global}}$

In full-batch grokking setups, gradient-weight cosine alignment can be read directly from each training step (Prieto et al., 2025). In minibatch vision training, however, evaluating $\rho_{\mathrm{global}}$ on three different objects gives very different values (Table 2):

| Estimator | Object decomposed | Quantity measured | Late-quarter MNIST value (Sec. 3) |
|---|---|---|---|
| $\rho_{\mathrm{step}}$ | Per-step minibatch gradient or update | Squared radial share of one stochastic step | $0.0016$ ($\approx 4\times$ chance $1/Kd$) |
| $\rho_{\mathrm{full}}$ | Full-training-set gradient at epoch end | Squared radial share of instantaneous expected loss drop | $0.321$ |
| $\rho_{\mathrm{disp}}$ | Epoch displacement $W_{\mathrm{end}} - W_{\mathrm{start}}$ | Squared radial share of net epoch head displacement | $0.846$ |

*Table 2.* Three estimators of head-weight radial fraction.

A random vector in $\mathbb{R}^{K \times d}$ has expected squared cosine $1/(Kd)$ with $\hat{W}$ ($3.9 \times 10^{-4}$ for $K = 10, d = 256$). Minibatch sampling adds large zero-mean tangential gradient noise to each step, pushing $\rho_{\mathrm{step}}$ near that isotropic baseline. Averaging across the full training set eliminates sampling noise and yields $\rho_{\mathrm{full}}$, which under SGD measures the radial share of instantaneous expected first-order loss reduction ($E[\Delta L] \approx -\eta \|\nabla L_{\mathrm{full}}\|_F^2$). Integrating updates over an epoch gives $\rho_{\mathrm{disp}}$, which reflects the combined effect of intra-epoch tangential cancellation and changes in $W$ and $\nabla L$ across the steps of the epoch. For adaptive optimizers, coordinate-wise preconditioning rotates updates relative to gradients, so Section 6 tracks realized-step $\rho_{\mathrm{step}}$ separately from gradient $\rho_{\mathrm{grad}}$.

## 2.5 Exact decomposition of squared-norm growth

For any parameter displacement $\Delta W$ applied at $W$, the change in squared Frobenius norm splits identically into a linear radial term and a quadratic step-energy term:
$$\|W + \Delta W\|_F^2 - \|W\|_F^2 = 2\langle W, \Delta W \rangle_F + \|\Delta W\|_F^2.$$
The first term, $2\langle W, \Delta W \rangle_F$, is signed radial drift (which we refer to as *advection*): positive when updates point outward along $W$ and negative when inward forces such as weight decay dominate. The second term, $\|\Delta W\|_F^2$, is strictly nonnegative *quadratic update energy*: by the Pythagorean theorem, any motion orthogonal to $W$ increases $\|W\|_F^2$ even when $\langle W, \Delta W \rangle_F \le 0$.

Two qualifications are important when interpreting this identity. First, $\|\Delta W\|_F^2$ captures *all* update energy, including deterministic tangential (and radial) trajectory motion as well as stochastic noise, so calling it "diffusion" is shorthand for non-advective geometric norm inflation rather than purely random Brownian noise. Second, because $\sum_t \|\Delta W_t\|_F^2 \neq \|\sum_t \Delta W_t\|_F^2$, the relative share of the linear and quadratic terms depends on the aggregation timescale (step-level sum versus net epoch displacement). Furthermore, because $\rho_{\mathrm{disp}} = \cos^2 \theta$ is squared, a small $\rho_{\mathrm{disp}}$ (such as $0.003$) still gives $|\cos\theta| \approx 0.055$, which multiplied by $2\|W\|_F$ can keep $2\langle W, \Delta W_{\mathrm{ep}}\rangle_F$ larger than $\|\Delta W_{\mathrm{ep}}\|_F^2$. Section 6 therefore measures both terms explicitly at both the step and epoch scales.

## 2.6 Architecture-agnostic logit measurements

In networks with positively homogeneous hidden layers, output scaling can accumulate upstream of the final head (Lyu and Li, 2020; Gupta et al., 2021). To monitor output scale regardless of which layers contribute, we evaluate logits $z_i(t)$ on a fixed probe batch across epochs. Subtracting each example's class mean removes shift-null drift, giving $\tilde{z}_i(t) = z_i(t) - \bar{z}_i(t)\mathbf{1}$. With $d\tilde{z}_i = \tilde{z}_i(t) - \tilde{z}_i(t-1)$ and $\hat{z}_i = \tilde{z}_i(t-1)/\|\tilde{z}_i(t-1)\|_2$, the per-example signed radial displacement is $\hat{z}_i \cdot d\tilde{z}_i$ and the squared radial fraction is $(\hat{z}_i \cdot d\tilde{z}_i)^2 / \|d\tilde{z}_i\|_2^2$. Section 7 also documents why our originally registered unsigned integral $\sum_t \mathrm{mean}_i [(\hat{z}_i \cdot dz_i)^2 / \|dz_i\|_2]$ proved unsuitable when regularizers shrink logit norms.

## 2.7 Relation to implicit expectation-maximization

In predecessor work (Oursland, 2025, 2026), gradient descent on log-sum-exp objectives is interpreted as implicit expectation-maximization (EM) for a mixture marginal likelihood missing its log-determinant volume term. The analysis and experiments in Sections 3, 4, 6, and 7 stand solely on the Euler identity and norm decompositions above without requiring that reading; Section 5 revisits the sparse autoencoder of Oursland (2026) directly.
