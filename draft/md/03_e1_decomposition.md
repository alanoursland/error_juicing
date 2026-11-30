# 3. Measuring Radial Motion in Minibatch Training

We start on an MNIST multilayer perceptron: one 256-unit ReLU hidden layer (with bias) and a bias-free linear head ($784 \to 256 \to 10$). Inputs are standardized with mean $0.1307$ and standard deviation $0.3081$ without augmentation. We train for 150 epochs using plain SGD (learning rate $0.1$, batch size $128$, zero weight decay, zero momentum) across three seeds ($\{0, 1, 2\}$). Under plain SGD, $\rho_{\mathrm{grad}}$ and $\rho_{\mathrm{step}}$ coincide. All measurements in this section concern the final linear head $W$, not the full parameter vector.

![Figure 1: three radial measures, static vs. trajectory cancellation, and direction drift](fig_e1_thesis.png)

*Figure 1.* Final-layer radial/tangential measurements on an MNIST MLP trained with plain SGD for 150 epochs (mean $\pm$ std over 3 seeds). (A) Global radial share $\rho_{\mathrm{global}}$ across three timescales with training error overlaid on the right log axis: epoch displacement $\rho_{\mathrm{disp}}$ (blue), full-batch gradient $\rho_{\mathrm{full}}$ (orange), per-step minibatch gradient $\rho_{\mathrm{step}}$ (green), isotropic reference $1/(Kd)$ (dotted), and per-row excess $\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ (purple). (B) Frozen-checkpoint gradient averaging over $m = 1 \dots 468$ minibatches (epoch 149, 20 random permutations per seed) versus moving-trajectory SGD displacement $W_m - W_0$ over $m$ steps (mean over epochs 140–149). (C) Head norm $\|W\|_F$ and epoch-windowed direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ on log axes.

Before running this experiment, we registered five predictions: $\|W\|_F$ would grow without plateauing ($> 1\%$ relative growth in the final quarter); $\rho_{\mathrm{global}}$ would stay bounded away from $1$ pre-separation and inflect sharply upward around zero training error; normalized direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ would decay toward zero; mean final-quarter $\rho_{\mathrm{global}}$ would exceed $0.5$; and $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ would hold everywhere with a nonzero gap.

### Three timescales: minibatch steps, full gradients, and epoch displacements

Over the final quarter of training (epochs 112–149), the three radial measures give three different answers for the same training runs (3-seed mean $\pm$ std):
- Epoch displacement $\rho_{\mathrm{disp}}$: $0.846 \pm 0.006$.
- Full-batch gradient $\rho_{\mathrm{full}}$: $0.321 \pm 0.027$.
- Per-step minibatch gradient $\rho_{\mathrm{step}}$: $0.00156 \pm 0.00004$ (about $4\times$ the isotropic reference $1/2560 = 0.00039$).

In the final quarter, $84.6\%$ of the *squared* epoch-displacement norm of $W$ lies along $\hat{W}$ (a radial Euclidean length of $\sqrt{0.846} \approx 0.92$ times $\|\Delta W_{\mathrm{ep}}\|_F$ and a tangential length of $\approx 0.39$). Our registered threshold of $0.5$ is exceeded by $\rho_{\mathrm{disp}}$ but not by $\rho_{\mathrm{full}}$ or $\rho_{\mathrm{step}}$. Someone inspecting individual SGD steps sees a numerically tiny radial share ($0.0016$); someone inspecting epoch displacements sees radial motion dominating ($0.846$).

To separate static minibatch noise cancellation from parameter motion during the epoch, we froze each seed's epoch-149 checkpoint, averaged minibatch gradients over $m \in \{1, 2, 4, \dots, 468\}$ random minibatches (20 permutations per seed), and compared that frozen curve against the moving SGD displacement $W_m - W_0$ over $m$ consecutive steps in epochs 140–149 (Figure 1B). For $m = 1$ to $16$, the two curves nearly coincide ($0.00159 \to 0.0195$ frozen versus $0.00151 \to 0.0178$ moving), rising linearly with $m$ as independent minibatch variance averages down. Above $m = 32$, they diverge sharply: the frozen gradient average saturates at the checkpoint's full-batch gradient ($0.380 \pm 0.085$ at $m = 468$, matching the static $\rho_{\mathrm{full}}$ ceiling), whereas the moving SGD displacement climbs to $0.494 \pm 0.016$ at $m = 256$ and $0.840 \pm 0.020$ at $m = 468$. Averaging out minibatch sampling noise at fixed parameters explains the rise from $0.0016$ to $\sim 0.32\text{–}0.38$; the remaining jump to $0.84$ comes from intra-epoch parameter motion, as tangential gradient components rotate and cancel across the 468 steps while outward radial drift accumulates monotonically. Recomputing the entire curve with row-centered head weights $W_c = W - \mathbf{1}\bar{w}^\top$ changes the endpoints by at most $0.002$ ($0.381$ frozen, $0.842$ moving).

### Head norm growth and direction convergence

Across all three seeds, $\|W\|_F$ grows from $1.83$ at initialization to $11.60$ at epoch 150 without plateauing ($3.05 \pm 0.01\%$ relative growth in the final quarter). After training error reaches zero (epochs 31, 34, and 37), $\|W\|_F$ is closely linear in $\log t$ ($R^2 = 0.9977$). Over the same late span, test accuracy stays flat at $98.26 \pm 0.04\%$ while mean training-set softmax entropy drops from $0.256$ to $0.0022$ nats.

Epoch-windowed head direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ ($k = 469$ steps, approximately one epoch) falls from $0.55$ to $0.0005$ (Figure 1C). On log-log axes, the second half of training fits a power law with slopes $-0.98$, $-0.98$, and $-1.05$ across seeds. If $\hat{W}(t)$ converged at the asymptotic linear-model rate $O(1/\log t)$ (Soudry et al., 2018), its $k$-step difference would scale as $k / (t \log^2 t)$, which has a slightly steeper local log-log slope over this finite window ($-1.19$ in steps or $-1.43$ in epochs). The head direction continues refining slowly rather than freezing, reproducing the qualitative implicit-bias regime in a nonlinear network.

### Absence of a zero-error inflection

Our advance prediction of a sharp upward inflection in $\rho_{\mathrm{global}}$ aligned with zero training error failed. Instead, $\rho_{\mathrm{disp}}$ climbs smoothly from epoch 0 ($0.31$ in epoch 1, reaching $0.68$ by epoch 10), well before zero training error around epoch 34. Under the Euler identity (Section 2.2), local radial descent begins as soon as the dataset-wide derivative $F'(1) = \sum_i (\sum_k p_{ik} z_{ik} - z_{i,y_i})$ turns negative. Because the MLP exceeds $95\%$ training accuracy within epoch 1 on MNIST, correctly classified examples outweigh misclassified ones almost immediately.

### Per-row excess and head-bias sensitivity

Across roughly 210,000 logged comparisons, $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ holds with zero violations. The mean excess $\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ is small ($0.0057 \pm 0.0003$ for epoch displacement and $0.0313 \pm 0.0009$ for the full-batch gradient), showing that head-weight scaling on this MLP is dominated by the global direction rather than per-class norm drift.

Repeating seed 0 with a bias term retained in the final layer and using joint $(W, b)$ projection gives essentially the same numbers ($\rho_{\mathrm{disp}} = 0.866$, final $\|W\|_F = 11.60$, per-row gap $0.0059$, and per-step $\rho_{\mathrm{joint}} = 0.0016$). Per-seed trajectories and the full batch-averaging grid appear in Appendix B.
