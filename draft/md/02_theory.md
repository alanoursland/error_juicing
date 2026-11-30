# 2. Geometry and Measurement of Output Scaling

We derive the radial derivative and convexity of cross-entropy under logit scaling, define two nested radial subspaces alongside the softmax shift symmetry, and separate the three stochastic radial measures from exact squared-norm transport accounting.

## 2.1 Setting and bias-free linear head

Consider a neural network mapping an input $x$ to a penultimate representation $h = f_\theta(x) \in \mathbb{R}^d$, followed by a linear classification head $z = Wh \in \mathbb{R}^K$ with $W \in \mathbb{R}^{K \times d}$. In our canonical experiments, the final linear layer omits the bias term. When a bias $b$ is present, scaling $W$ alone gives $\alpha Wh + b \neq \alpha z$, so the exact generator of $z \to \alpha z$ is joint scaling of $(W, b)$. Removing the bias makes $W \to \alpha W$ the exact generator of uniform logit scaling, matching Soudry et al. (2018). Section 3 includes a sensitivity run with a biased head using joint $(W, b)$ projection.

For target class $y \in \{1, \dots, K\}$, cross-entropy loss is
$$L(z, y) = -z_y + \mathrm{LSE}(z), \qquad \mathrm{LSE}(z) = \log \sum_{k=1}^K \exp(z_k),$$
with logit gradient $\partial L / \partial z_k = p_k - \mathbf{1}[k = y]$ where $p = \mathrm{softmax}(z)$. An additive shift $z \to z + c\mathbf{1}$ leaves $p$ and $L$ strictly invariant. Positive multiplicative scaling $z \to \alpha z$ ($\alpha > 0$) preserves the predicted class $\arg\max_k z_k$, the full ordering of class scores, and logit ratios $z_i / z_j$, while multiplying pairwise differences $z_i - z_j$ by $\alpha$. Scaling $\alpha > 1$ therefore sharpens $p$ and alters $L$ (Wang et al., 2017, Prop. 1; Wei et al., 2022, Props. 3.1–3.2; Prieto et al., 2025).

## 2.2 The Euler radial identity and finite vs. unbounded optima

Because $z = Wh$ is degree-1 homogeneous in $W$, Euler's theorem relates the directional derivative along $W$ to the directional derivative along $z$:
$$\langle \nabla_W L, W \rangle_F = \langle \nabla_z L, z \rangle = \sum_{k=1}^K p_k z_k - z_y,$$
where $\langle A, B \rangle_F = \mathrm{tr}(A^\top B)$ is the Frobenius inner product.

For a fixed dataset of logits $\{z_i, y_i\}_{i=1}^N$, write the total loss as a function of scalar multiplier $\alpha > 0$: $F(\alpha) = \sum_{i=1}^N L(\alpha z_i, y_i)$. Differentiating twice gives
$$F'(\alpha) = \sum_{i=1}^N \left(\sum_{k=1}^K p_{ik}(\alpha) z_{ik} - z_{i,y_i}\right), \qquad F''(\alpha) = \sum_{i=1}^N \mathrm{Var}_{p_i(\alpha)}(z_i) \ge 0,$$
where $p_i(\alpha) = \mathrm{softmax}(\alpha z_i)$. Thus $F$ is convex in $\alpha$, and its large-$\alpha$ behavior splits sharply by separability:
- On an example classified correctly with strict margin ($z_{i,y_i} > \max_{k \neq y_i} z_{ik}$), every convex combination of logits is strictly below $z_{i,y_i}$, so $L'(\alpha) < 0$ for all $\alpha > 0$ and $L(\alpha z_i, y_i) \to 0$ exponentially in $\alpha$.
- On a strictly misclassified example ($z_{i,y_i} < \max_k z_{ik}$), $\sum_k p_{ik}(\alpha) z_{ik} \to \max_k z_{ik} > z_{i,y_i}$ as $\alpha \to \infty$, so $L(\alpha z_i, y_i)$ eventually grows linearly at rate $\max_k z_{ik} - z_{i,y_i} > 0$.

Consequently, a negative dataset derivative $F'(1) < 0$ guarantees only *local* descent along $\alpha > 1$. If even one example is strictly misclassified, $F(\alpha) \to +\infty$ as $\alpha \to \infty$, so the optimal scale is a finite $\alpha^* \in (1, \infty)$. Only when every example is strictly separated does scaling lower the loss toward zero indefinitely with no finite minimizer. Figure 7A in Section 7.3 illustrates both regimes directly on two frozen MNIST classifiers (one with $0.000\%$ training error whose loss drops to float32 zero, and one with $0.12\%$ training error whose loss hits a finite minimum at $\alpha = 2.49$ before rising).

## 2.3 Two radial subspaces and the softmax shift-null subspace

Let $G \in \mathbb{R}^{K \times d}$ denote a gradient or parameter displacement $\Delta W$ at $W$, with rows $g_j, w_j \in \mathbb{R}^d$, unit rows $\hat{w}_j = w_j / \|w_j\|_2$, and unit matrix direction $\hat{W} = W / \|W\|_F$.

The *global radial subspace* is the one-dimensional span $\mathrm{span}\{W\}$. Writing $G_{\mathrm{rad}} = \langle G, \hat{W} \rangle_F \hat{W}$ and $G_{\mathrm{tan}} = G - G_{\mathrm{rad}}$, the global radial share is the fraction of *squared* norm lying along $\hat{W}$:
$$\rho_{\mathrm{global}}(G, W) = \frac{\|G_{\mathrm{rad}}\|_F^2}{\|G\|_F^2} = \frac{\langle G, \hat{W} \rangle_F^2}{\|G\|_F^2} = \cos^2 \theta \in [0, 1],$$
where $\theta$ is the angle between $G$ and $W$. Because $\rho_{\mathrm{global}} = \cos^2\theta$ is a squared-norm share, $\rho_{\mathrm{global}} = 0.85$ corresponds to a radial Euclidean length of $\sqrt{0.85} \approx 0.92$ times $\|G\|_F$ (and a tangential length of $\sqrt{0.15} \approx 0.39$ times $\|G\|_F$). Motion along $\mathrm{span}\{W\}$ scales all logits uniformly and leaves hard predictions invariant (Table 1).

The *per-row radial subspace* is the $K$-dimensional span $\mathrm{span}\{e_1 \hat{w}_1^\top, \dots, e_K \hat{w}_K^\top\}$ with
$$\rho_{\mathrm{row}}(G, W) = \frac{\sum_{j=1}^K \langle g_j, \hat{w}_j \rangle^2}{\|G\|_F^2}.$$
Unequal row scaling can alter logit orderings and flip predictions (scaling $z = (1.0, 0.9)$ by $(1, 2)$ reverses the argmax), so only $\rho_{\mathrm{global}}$ preserves hard decisions. Since $W \in \mathrm{span}\{e_j \hat{w}_j^\top\}$, every matrix satisfies $\rho_{\mathrm{row}}(G, W) \ge \rho_{\mathrm{global}}(G, W)$. Both decompositions satisfy orthogonality, the Pythagorean identity, and subspace invariance under $W \to \alpha W$ (verified in double precision to $10^{-10}$ in our unit tests).

Softmax shift invariance ($z \to z + c\mathbf{1}$) corresponds in head weights to $W \to W + \mathbf{1} u^\top$. Every cross-entropy gradient sums to zero across rows ($\sum_k (p_k - \mathbf{1}[k = y]) = 0$), so plain SGD cannot add squared norm in $\mathbf{1} u^\top$. Coordinate-wise adaptive updates (Adam, AdamW) break zero row-sum and can accumulate norm in $\mathbf{1} u^\top$. Moreover, adding a large common row $\mathbf{1} u^\top$ leaves all probabilities and losses identical while rotating $\hat{W}$ and changing $\rho_{\mathrm{global}}(G, W)$. We therefore track both the shift-null squared-norm growth and the row-centered head $W_c = W - \mathbf{1}\bar{w}^\top$ (where $\bar{w} = \frac{1}{K}\sum_j w_j$), recomputing our main radial alignment and norm-transport metrics on $(W_c, \Delta W_c)$ in Sections 3 and 4.

| Quantity | Invariant under $W \to \alpha W$ ($\alpha > 0$)? |
|---|---|
| Predicted class ($\arg\max_k z_k$) and train/test accuracy | Yes |
| Class ordering and logit ratios $z_i / z_j$ | Yes |
| Normalized head direction $\hat{W}$ and upstream features $h$ | Yes |
| Pairwise logit differences $z_i - z_j$ | No (scale linearly by $\alpha$) |
| Cross-entropy loss, softmax entropy, ECE, $\|W\|_F$, $\|z\|_2$ | No |

*Table 1.* Quantities preserved and altered by motion along $\mathrm{span}\{W\}$.

## 2.4 Three radial alignment measures across timescales

In full-batch grokking setups, gradient-weight cosine alignment can be read from each step directly (Prieto et al., 2025). In minibatch training, evaluating $\rho_{\mathrm{global}}$ on a minibatch step, a full-dataset gradient, and an epoch displacement measures three distinct quantities (Table 2):

| Measure | Object decomposed | Quantity measured | Late-quarter MNIST value (Sec. 3) |
|---|---|---|---|
| $\rho_{\mathrm{step}}$ | Per-step minibatch gradient or update | Squared radial share of one stochastic step | $0.0016$ ($\approx 4\times$ isotropic $1/Kd$) |
| $\rho_{\mathrm{full}}$ | Full-training-set gradient at epoch end | Squared radial share of instantaneous expected loss drop | $0.321$ |
| $\rho_{\mathrm{disp}}$ | Epoch displacement $W_{\mathrm{end}} - W_{\mathrm{start}}$ | Squared radial share of net epoch head displacement | $0.846$ |

*Table 2.* Three head-weight radial alignment measures across aggregation timescales.

An isotropic random vector in $\mathbb{R}^{K \times d}$ has expected squared cosine $1/(Kd)$ with $\hat{W}$ ($3.9 \times 10^{-4}$ for $K = 10, d = 256$). Minibatch sampling adds large tangential gradient noise to each step, pushing $\rho_{\mathrm{step}}$ down to $0.0016$ (numerically small, though roughly $4\times$ the isotropic reference). Averaging gradients across all training examples at a fixed checkpoint removes sampling noise and gives $\rho_{\mathrm{full}}$, which under SGD is the radial share of instantaneous expected first-order loss reduction ($E[\Delta L] \approx -\eta \|\nabla L_{\mathrm{full}}\|_F^2$). Integrating updates over a full epoch yields $\rho_{\mathrm{disp}}$, which reflects both minibatch noise cancellation and evolution of $W$ and $\nabla L$ along the epoch trajectory. Section 3 isolates these two effects by averaging $m = 1 \dots 468$ minibatches at a frozen checkpoint alongside moving $m$-step SGD displacements. For adaptive optimizers, coordinate-wise preconditioning rotates updates relative to gradients, so Section 4 tracks realized-step $\rho_{\mathrm{step}}$ separately from gradient $\rho_{\mathrm{grad}}$.

## 2.5 Exact decomposition of squared-norm growth

For any parameter displacement $\Delta W$ applied at $W$, the change in squared Frobenius norm splits identically into a linear radial term and a quadratic step-energy term:
$$\|W + \Delta W\|_F^2 - \|W\|_F^2 = 2\langle W, \Delta W \rangle_F + \|\Delta W\|_F^2.$$
The linear term $2\langle W, \Delta W \rangle_F$ is signed radial drift (*advection*): positive when updates point outward along $W$ and negative when inward forces such as weight decay dominate. The quadratic term $\|\Delta W\|_F^2$ is strictly nonnegative *quadratic update energy*: any motion orthogonal to $W$ increases $\|W\|_F^2$ even when $\langle W, \Delta W \rangle_F \le 0$.

Unlike purely random diffusion, $\|\Delta W\|_F^2$ captures *all* update energy, including deterministic tangential (and radial) trajectory motion as well as stochastic fluctuations. Furthermore, because $\sum_t \|\Delta W_t\|_F^2 \neq \|\sum_t \Delta W_t\|_F^2$, the allocation between linear and quadratic terms depends on the measurement interval (single steps versus full epochs). Finally, because $\rho_{\mathrm{disp}} = \cos^2 \theta$ is squared, a small $\rho_{\mathrm{disp}}$ (such as $0.003$) still implies $|\cos\theta| \approx 0.055$, which multiplied by $2\|W\|_F$ can keep linear radial drift larger than $\|\Delta W_{\mathrm{ep}}\|_F^2$. Section 4 therefore measures both terms explicitly at both step and epoch intervals, on both raw $W$ and row-centered $W_c$.

## 2.6 Architecture-agnostic logit measurements

In networks with positively homogeneous hidden layers, output scaling can accumulate upstream of the final head (Lyu and Li, 2020; Gupta et al., 2021). To monitor output scale regardless of which layers supply it, we evaluate logits $z_i(t)$ on a fixed probe batch across epochs. Subtracting each example's class mean removes shift-null drift, giving $\tilde{z}_i(t) = z_i(t) - \bar{z}_i(t)\mathbf{1}$. With $d\tilde{z}_i = \tilde{z}_i(t) - \tilde{z}_i(t-1)$ and $\hat{z}_i = \tilde{z}_i(t-1)/\|\tilde{z}_i(t-1)\|_2$, the per-example signed radial displacement is $\hat{z}_i \cdot d\tilde{z}_i$ and the squared radial fraction is $(\hat{z}_i \cdot d\tilde{z}_i)^2 / \|d\tilde{z}_i\|_2^2$. Section 6 documents why our originally registered unsigned integral $\sum_t \mathrm{mean}_i [(\hat{z}_i \cdot dz_i)^2 / \|dz_i\|_2]$ failed when regularizers shrank logit norms.

## 2.7 Relation to implicit expectation-maximization

In predecessor work (Oursland, 2025b, 2026), gradient descent on log-sum-exp objectives is interpreted as implicit expectation-maximization (EM) for a mixture marginal likelihood missing its log-determinant volume term. Sections 3 through 6 stand solely on the Euler identity and norm decompositions above without requiring that interpretation; Section 7 analyzes the sparse autoencoder of Oursland (2026) directly.
