# 3. Experiment 1: Measuring Head-Weight Radial Motion on MNIST

We begin with a controlled measurement on an MNIST multilayer perceptron: a single 256-unit ReLU hidden layer (with bias) followed by a bias-free linear head ($784 \to 256 \to 10$). Inputs are standardized with the standard MNIST mean ($0.1307$) and standard deviation ($0.3081$) with no data augmentation. We train for 150 epochs using plain SGD (learning rate $0.1$, batch size $128$, zero weight decay, zero momentum) across three random seeds ($\{0, 1, 2\}$). Because plain SGD has no adaptive scaling or momentum, $\rho_{\mathrm{grad}}$ and $\rho_{\mathrm{step}}$ coincide. All measurements in this section concern the final linear head $W$, not the full network parameters.

![Figure 1: estimator hierarchy and direction-drift decay](fig_e1_thesis.png)

*Figure 1.* Final-layer radial/tangential measurements on an MNIST MLP trained with plain SGD for 150 epochs (mean $\pm$ std over 3 seeds). (A) Global radial fraction $\rho_{\mathrm{global}}$ under three estimators with training error overlaid on the right log axis: epoch displacement $\rho_{\mathrm{disp}}$ (blue), full-batch gradient $\rho_{\mathrm{full}}$ (orange), per-step minibatch gradient $\rho_{\mathrm{step}}$ (green), chance baseline $1/(Kd)$ (dotted), and per-row excess $\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ (purple). (B) Head norm $\|W\|_F$ and epoch-windowed direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ on log axes.

Prior to running Experiment 1, we registered five predictions: $\|W\|_F$ would grow without plateauing ($> 1\%$ relative growth in the final quarter); $\rho_{\mathrm{global}}$ would remain low before separation and inflect sharply upward around zero training error; normalized direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ would decay toward zero; mean final-quarter $\rho_{\mathrm{global}}$ would exceed $0.5$; and $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ would hold at every step with a nonzero gap.

### Head norm growth and direction convergence

Across all three seeds, $\|W\|_F$ increases from $1.83$ at initialization to $11.60$ at epoch 150 without plateauing ($3.05 \pm 0.01\%$ relative growth in the final quarter). After training error reaches zero (epochs 31, 34, and 37 across seeds), $\|W\|_F$ is closely linear in $\log t$ ($R^2 = 0.9977$). Over the same late span, test accuracy stays flat at $98.26 \pm 0.04\%$ while mean training-set softmax entropy drops from $0.256$ to $0.0022$ nats.

The epoch-windowed head direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ ($k = 469$ steps, approximately one epoch) falls from $0.55$ to $0.0005$. On log-log axes, the second half of training fits a power law with slopes $-0.98$, $-0.98$, and $-1.05$ across seeds. If $\hat{W}(t)$ converged at the asymptotic linear-model rate $O(1/\log t)$ (Soudry et al., 2018), its $k$-step difference would scale as $k / (t \log^2 t)$, which has a slightly steeper local log-log slope over this finite window ($-1.19$ in steps or $-1.43$ in epochs). The head direction continues refining slowly rather than freezing, matching the qualitative implicit-bias regime in a nonlinear network.

### Estimator comparison

Mean final-quarter $\rho_{\mathrm{global}}$ varies sharply by estimator (3-seed mean $\pm$ std):
- Epoch displacement $\rho_{\mathrm{disp}}$: $0.846 \pm 0.006$.
- Full-batch gradient $\rho_{\mathrm{full}}$: $0.321 \pm 0.027$.
- Per-step minibatch gradient $\rho_{\mathrm{step}}$: $0.00156 \pm 0.00004$ ($\approx 4\times$ the random baseline $1/2560 = 0.00039$).

Thus, in the final quarter of training, $84.6\%$ of the *squared* epoch-displacement norm of $W$ lies along $\hat{W}$ (corresponding to a radial component magnitude of $\sqrt{0.846} \approx 0.92$ of $\|\Delta W_{\mathrm{ep}}\|_F$ and a tangential component of $\approx 0.39$). Our registered threshold of $0.5$ is exceeded by $\rho_{\mathrm{disp}}$ but not by $\rho_{\mathrm{full}}$ or $\rho_{\mathrm{step}}$. Minibatch sampling noise explains why $\rho_{\mathrm{step}}$ sits near chance relative to $\rho_{\mathrm{full}}$; the further increase from epoch-end $\rho_{\mathrm{full}}$ ($0.321$) to integrated $\rho_{\mathrm{disp}}$ ($0.846$) reflects both intra-epoch cancellation of oscillating tangential components and the evolution of $W$ and $\nabla L$ across the 468 steps of an epoch. Measuring only per-step minibatch cosine alignment on this task would miss the head scaling behavior altogether.

### Absence of a zero-error inflection

Our advance prediction of a sharp upward inflection in $\rho_{\mathrm{global}}$ aligned with zero training error failed. Instead, $\rho_{\mathrm{disp}}$ climbs smoothly from epoch 0 ($0.31$ in epoch 1, reaching $0.68$ by epoch 10), well before zero training error around epoch 34. Under the Euler identity (Section 2.2), radial growth begins as soon as the dataset-wide sum $\sum_i (\sum_k p_{ik} z_{ik} - z_{i,y_i})$ turns negative. Because the MLP exceeds $95\%$ training accuracy within the first epoch on MNIST, correctly classified examples outweigh misclassified ones almost immediately.

### Per-row excess and head-bias sensitivity

Across approximately 210,000 logged comparisons, $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ holds with zero violations. The mean excess $\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ is small: $0.0057 \pm 0.0003$ for epoch displacement and $0.0313 \pm 0.0009$ for the full-batch gradient, showing that on this MLP, head-weight scaling is dominated by the one-dimensional global direction rather than per-class norm drift.

Repeating seed 0 with a bias term included in the final layer and using joint $(W, b)$ global projection yields virtually identical behavior ($\rho_{\mathrm{disp}} = 0.866$, final $\|W\|_F = 11.60$, per-row gap $0.0059$, and per-step $\rho_{\mathrm{joint}}$ near chance). Per-seed curves appear in the supplementary material.
