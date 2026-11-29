# 2. Theory: Radial and Tangential Motion in Log-Sum-Exp Losses

Before running experiments, it is helpful to write down the exact geometry of output scaling in a form that can be measured directly during training. This section defines our notation, derives the radial derivative of cross-entropy, introduces two nested radial subspaces along with the softmax shift symmetry, and explains why three different estimators of radial motion answer three different questions.

## 2.1 Setting and bias-free linear head

Consider a neural network that maps an input $x$ to a penultimate feature vector $h = f_\theta(x) \in \mathbb{R}^d$, followed by a linear classification head producing logits $z = Wh \in \mathbb{R}^K$ with weight matrix $W \in \mathbb{R}^{K \times d}$. Throughout our canonical experiments, the final linear layer has no bias term. We drop the bias for a concrete mathematical reason: the scaling transformation we wish to isolate is $z \to \alpha z$ for $\alpha > 0$. If a bias vector $b$ is present, scaling $W$ alone produces $\alpha Wh + b \neq \alpha z$; the exact generator of $z \to \alpha z$ becomes joint scaling of $(W, b)$. Omitting the bias makes $W \to \alpha W$ the exact generator of output scaling, matching the standard theoretical setting of Soudry et al. (2018). In Section 3 we include a sensitivity run with a biased head using joint $(W, b)$ projection and verify that the empirical behavior is unchanged.

For a target class $y \in \{1, \dots, K\}$, the cross-entropy loss is
$$L(z, y) = -z_y + \mathrm{LSE}(z), \qquad \mathrm{LSE}(z) = \log \sum_{k=1}^K \exp(z_k).$$
Differentiating with respect to each logit gives $\partial L / \partial z_k = p_k - \mathbf{1}[k = y]$, where $p = \mathrm{softmax}(z)$ is the vector of predicted class probabilities. Note carefully what is and is not invariant under transformations of $z$. Under an additive constant shift $z \to z + c\mathbf{1}$, the softmax probabilities $p$ and the loss $L$ are strictly invariant. Under positive multiplicative scaling $z \to \alpha z$ ($\alpha > 0$), the predicted label $\arg\max_k z_k$, the full ordering of the classes, and the ratios $z_i / z_j$ are invariant, whereas pairwise logit differences $z_i - z_j$ scale by $\alpha$. Because softmax depends on pairwise differences, scaling $\alpha > 1$ sharpens $p$ toward a one-hot vector and changes the loss.

## 2.2 The Euler radial identity and the separation regime

Because $z = Wh$ is linear (degree-1 homogeneous) in $W$, Euler's homogeneous function theorem links the directional derivative of the loss in weight space directly to the directional derivative in logit space:
$$\langle \nabla_W L, W \rangle_F = \langle \nabla_z L, z \rangle = \sum_{k=1}^K p_k z_k - z_y,$$
where $\langle A, B \rangle_F = \mathrm{tr}(A^\top B)$ denotes the Frobenius inner product.

The right-hand side is simply the softmax-weighted average of all logits minus the true-class logit $z_y$. Its sign determines whether scaling up $W$ reduces or increases the loss on example $(x, y)$:

- If the example is classified correctly with a strict margin ($z_y > \max_{k \neq y} z_k$), then any convex combination of the logits is strictly smaller than $z_y$, so $\sum_k p_k z_k - z_y < 0$. Increasing the scale $\alpha$ strictly decreases the loss, and $L(\alpha z, y) \to 0$ exponentially as $\exp(-\alpha \cdot \text{margin})$.
- If the example is misclassified ($z_y < \max_{k \neq y} z_k$), then for sufficiently large $\alpha$ the softmax weight concentrates on $\max_k z_k > z_y$, making $\sum_k p_k z_k - z_y > 0$. Increasing $\alpha$ then increases the loss linearly without bound.

Summing over a training dataset of $N$ examples yields two regimes. Early in training, when many examples are misclassified, the opposing positive derivatives create a finite optimal scale $\alpha^*$ for the current weight direction. Once all training examples are classified with a strict margin (zero training error), every term in the sum is negative and the global scale direction $W$ becomes a strict descent direction with no finite minimizer. More generally, even before zero training error is reached, the aggregate radial derivative $\sum_{i=1}^N (\sum_k p_{ik} z_{ik} - z_{i,y_i})$ turns negative as soon as correctly classified examples outweigh misclassified ones in the sum. As Section 3 will show, on an easy dataset like MNIST this aggregate condition already holds after the first epoch.

## 2.3 Two radial subspaces and the shift-null subspace

Let $G \in \mathbb{R}^{K \times d}$ denote either a gradient or a parameter update $\Delta W$ evaluated at $W$, with rows $g_j, w_j \in \mathbb{R}^d$, row unit vectors $\hat{w}_j = w_j / \|w_j\|_2$, and whole-matrix unit direction $\hat{W} = W / \|W\|_F$. We project $G$ onto two natural radial subspaces.

First, the *global radial subspace* is the one-dimensional line $\mathrm{span}\{W\}$. Writing $G_{\mathrm{rad}} = \langle G, \hat{W} \rangle_F \hat{W}$ and $G_{\mathrm{tan}} = G - G_{\mathrm{rad}}$, the global radial fraction is
$$\rho_{\mathrm{global}}(G, W) = \frac{\|G_{\mathrm{rad}}\|_F^2}{\|G\|_F^2} = \frac{\langle G, \hat{W} \rangle_F^2}{\|G\|_F^2} \in [0, 1].$$
Motion along $\mathrm{span}\{W\}$ scales all logits uniformly ($z \to \alpha z$) and therefore preserves hard predictions and class ordering. Table 1 summarizes which quantities change and which remain invariant along this direction.

Second, the *per-row radial subspace* is the $K$-dimensional subspace $\mathrm{span}\{e_1 \hat{w}_1^\top, \dots, e_K \hat{w}_K^\top\}$, where $e_j$ is the $j$-th standard basis vector. Its radial fraction is
$$\rho_{\mathrm{row}}(G, W) = \frac{\sum_{j=1}^K \langle g_j, \hat{w}_j \rangle^2}{\|G\|_F^2}.$$
Scaling individual class rows by unequal factors $\alpha_j$ can alter relative rankings and flip the argmax (for instance, scaling $z = (1.0, 0.9)$ by $(1, 2)$ reverses the prediction), so per-row scaling is not structure-preserving in general. Because $W = \sum_j \|w_j\|_2 e_j \hat{w}_j^\top$ lies inside the per-row subspace, we always have the nesting inequality
$$\rho_{\mathrm{row}}(G, W) \ge \rho_{\mathrm{global}}(G, W).$$
The gap $\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ measures how much class-specific norm drift occurs beyond a single global temperature. Both decompositions satisfy orthogonality ($\langle G_{\mathrm{rad}}, G_{\mathrm{tan}} \rangle_F = 0$), the Pythagorean theorem ($\|G_{\mathrm{rad}}\|_F^2 + \|G_{\mathrm{tan}}\|_F^2 = \|G\|_F^2$), and subspace scale invariance under $W \to \alpha W$. We verify all algebraic properties numerically in double precision to $10^{-10}$ in our unit test suite.

Finally, recall that softmax is invariant to additive shifts $z \to z + c\mathbf{1}$, which correspond in weight space to $W \to W + \mathbf{1} u^\top$ for any $u \in \mathbb{R}^d$. For exact cross-entropy gradients, $\sum_k (p_k - \mathbf{1}[k = y]) = 0$, so every minibatch gradient is strictly orthogonal to $\mathbf{1} u^\top$; plain SGD cannot drift into this null subspace. Adaptive optimizers such as Adam and AdamW apply coordinate-wise rescaling that does not preserve zero row-sum, so they can accumulate weight norm inside $\mathbf{1} u^\top$ without changing any softmax probability. To check for this effect, we track the *shift-null fraction* of $\|W\|_F^2$ lying along $\mathbf{1} \bar{w}^\top$ (where $\bar{w} = \frac{1}{K}\sum_j w_j$) alongside centered norms $\|W - \mathbf{1}\bar{w}^\top\|_F$.

| Quantity | Invariant under $W \to \alpha W$ ($\alpha > 0$)? |
|---|---|
| Predicted class ($\arg\max_k z_k$) and train/test accuracy | Yes |
| Class ordering and logit ratios $z_i / z_j$ | Yes |
| Normalized head direction $\hat{W}$ and upstream features $h$ | Yes |
| Pairwise logit differences $z_i - z_j$ | No (scale linearly by $\alpha$) |
| Cross-entropy loss, softmax entropy, ECE, $\|W\|_F$, $\|z\|_2$ | No |

*Table 1.* Quantities preserved and altered by motion along the global radial direction $\mathrm{span}\{W\}$.

## 2.4 Why three estimators of $\rho$ give three different numbers

A practical pitfall when measuring $\rho$ during stochastic optimization is that evaluating the same formula on a minibatch gradient, a full-batch gradient, and an epoch-level parameter displacement yields very different numbers. Understanding why is useful in its own right:

| Estimator | Object decomposed | Quantity measured | Late-quarter MNIST value (Section 3) |
|---|---|---|---|
| $\rho_{\mathrm{step}}$ | Per-step minibatch gradient or update | Instantaneous step alignment (dominated by minibatch noise) | $0.0016$ ($\approx 4\times$ chance $1/Kd$) |
| $\rho_{\mathrm{full}}$ | Full-training-set gradient at epoch end | Radial share of instantaneous expected loss reduction | $0.321$ |
| $\rho_{\mathrm{disp}}$ | Epoch displacement $W_{\mathrm{end}} - W_{\mathrm{start}}$ | Radial share of realized net parameter travel | $0.846$ |

*Table 2.* Hierarchy of radial-fraction estimators.

In a high-dimensional weight matrix (for example $K d = 2560$), a random vector has expected squared cosine $1 / (Kd) \approx 3.9 \times 10^{-4}$ with $\hat{W}$. Minibatch sampling introduces large, zero-mean tangential gradient noise on every step, which buries the smaller radial signal in $\rho_{\mathrm{step}}$. Averaging across the dataset removes minibatch noise and gives $\rho_{\mathrm{full}}$, which measures the radial share of expected first-order loss reduction ($E[\Delta L] \approx -\eta \|\nabla L_{\mathrm{full}}\|_F^2$ under SGD). Integrating updates across an entire epoch gives $\rho_{\mathrm{disp}}$: tangential components that oscillate around the slowly converging direction cancel over the epoch, while the consistently signed radial component accumulates. For plain SGD, the step direction equals the negative gradient; for Adam and AdamW, coordinate-wise preconditioning rotates the update, so we distinguish gradient radiality ($\rho_{\mathrm{grad}}$) from realized-step radiality ($\rho_{\mathrm{step}}$) in Section 6.

## 2.5 Exact decomposition of norm growth: advection versus diffusion

A second measurement subtlety arises when interpreting norm growth. For any parameter update $\Delta W$ applied at $W$, expanding the squared norm yields an exact identity:
$$\|W + \Delta W\|_F^2 - \|W\|_F^2 = 2\langle W, \Delta W \rangle_F + \|\Delta W\|_F^2.$$
Summing over steps $t$ inside an epoch (or applying the identity directly to the net epoch displacement $\Delta W_{\mathrm{ep}}$) separates norm-squared growth into two physically distinct channels:
1. *Advection* ($2\langle W, \Delta W\rangle_F$): signed radial motion along $W$, positive when updates point outward (such as post-separation cross-entropy) and negative when updates point inward (such as weight decay).
2. *Diffusion* ($\|\Delta W\|_F^2$): nonnegative step energy. Even purely tangential steps ($\langle W, \Delta W\rangle_F = 0$) increase $\|W\|_F^2$ by the Pythagorean theorem.

Notice an easy trap when reading $\rho_{\mathrm{disp}}$ without computing these two terms directly. Because $\rho_{\mathrm{disp}} = \cos^2 \theta$ is the *squared* cosine between $W$ and $\Delta W_{\mathrm{ep}}$, a seemingly tiny value such as $\rho_{\mathrm{disp}} = 0.003$ still corresponds to $|\cos \theta| = \sqrt{0.003} \approx 0.055$. When $\|W\|_F \approx 11.5$, the lever arm $2\|W\|_F \approx 23$ multiplies $|\cos \theta|$ enough that $2\langle W, \Delta W_{\mathrm{ep}}\rangle_F$ can still exceed $\|\Delta W_{\mathrm{ep}}\|_F^2$. In Section 6 we therefore log both terms explicitly at the step and epoch levels rather than inferring diffusion from small $\rho_{\mathrm{disp}}$.

## 2.6 Architecture-agnostic logit measurements

In deep networks with positively homogeneous layers (such as ReLU networks without normalization, or networks whose layers interact with BatchNorm), scale can accumulate in earlier layers rather than solely in the final weight matrix (Lyu and Li, 2020). To observe output scaling regardless of which layer supplies it, we also monitor logits $z_i(t)$ on a fixed probe batch across training epochs. Subtracting each example's class mean gives centered logits $\tilde{z}_i(t) = z_i(t) - \bar{z}_i(t)\mathbf{1}$, removing shift-null drift. Between consecutive checkpoints, with $d\tilde{z}_i = \tilde{z}_i(t) - \tilde{z}_i(t-1)$ and $\hat{z}_i = \tilde{z}_i(t-1) / \|\tilde{z}_i(t-1)\|_2$, the logit-level radial fraction is $(\hat{z}_i \cdot d\tilde{z}_i)^2 / \|d\tilde{z}_i\|_2^2$ and the *signed* radial displacement is $\hat{z}_i \cdot d\tilde{z}_i$. In Section 7 we discuss why using a signed radial quantity (or the deployed logit norm and post-hoc temperature) is essential: our initial unsigned integral $\sum_t \mathrm{mean}_i [(\hat{z}_i \cdot dz_i)^2 / \|dz_i\|_2]$ counted inward shrinkage under weight decay as positive radial motion.

## 2.7 Connection to implicit expectation-maximization

In a series of predecessor studies (Oursland, 2025, 2026), gradient descent on log-sum-exp objectives is interpreted as an implicit expectation-maximization (EM) procedure in which $\mathrm{LSE}$ acts as a mixture marginal likelihood missing its log-determinant volume term. From that perspective, unconstrained output scaling is the volume-collapse pathology of an unnormalized mixture likelihood. All theoretical derivations and experiments in Sections 3, 4, 6, and 7 rest strictly on the elementary Euler identity above and do not require adopting the implicit-EM interpretation; we return to that framework specifically in Section 5 to resolve an open optimizer anomaly from Oursland (2026).
