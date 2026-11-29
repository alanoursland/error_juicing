# 3. Experiment 1: Measuring the Decomposition on MNIST

Our first experiment validates the radial/tangential measurement instrument in the simplest nonlinear setting: an MLP with a single 256-unit ReLU hidden layer and a bias-free linear head ($784 \to 256 \to 10$) trained on MNIST with standard cross-entropy and plain SGD (learning rate $0.1$, batch size $128$, $150$ epochs, three random seeds). Because plain SGD has no momentum or adaptive scaling, the update direction is proportional to the negative gradient, so $\rho_{\mathrm{grad}}$ and $\rho_{\mathrm{step}}$ coincide.

![Figure 1: estimator hierarchy and direction-drift decay](fig_e1_thesis.png)

*Figure 1.* MNIST MLP trained with plain SGD for 150 epochs (mean $\pm$ std across 3 seeds). (A) Global radial fraction $\rho_{\mathrm{global}}$ under three estimators with training error overlaid (right log axis): epoch displacement $\rho_{\mathrm{disp}}$ (blue) climbs from $0.31$ to roughly $0.85$; full-batch gradient $\rho_{\mathrm{full}}$ (orange) rises noisily to $0.3\text{–}0.5$; per-step minibatch $\rho_{\mathrm{step}}$ (green) stays near the random chance floor $1/(Kd) = 3.9 \times 10^{-4}$ (dotted line). The per-row excess $\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ (purple) remains below $0.01$. (B) Head norm $\|W\|_F$ grows from $1.83$ to $11.60$ without plateauing while windowed direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ (red, log-log axes) decays as a power law.

Before running the experiment, we expected five behaviors: (i) $\|W\|_F$ would grow without plateauing; (ii) $\rho_{\mathrm{global}}$ would remain low before data separation and inflect sharply upward when training error hit zero; (iii) normalized direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ would decay slowly toward zero consistent with Soudry et al. (2018); (iv) the mean final-quarter $\rho_{\mathrm{global}}$ would exceed $0.5$; and (v) $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ would hold everywhere with a nonzero gap.

### Unbounded norm growth and logarithmic direction convergence

Across all three seeds, $\|W\|_F$ grows by a factor of $6.3$, from $1.83$ at initialization to $11.60$ at epoch 150, with no sign of plateauing ($3.05 \pm 0.01\%$ relative growth during the final quarter of training). After training error reaches zero (epochs 31, 34, and 37 across seeds), $\|W\|_F$ is closely linear in $\log t$ ($R^2 = 0.9977$). Over the same late-training window, test accuracy stays flat at $98.26 \pm 0.04\%$ while mean softmax entropy on the training set falls from $0.256$ to $0.0022$ nats.

Meanwhile, the epoch-windowed direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ decreases by three orders of magnitude, from $0.55$ to $0.0005$. On log-log axes, the second half of training follows a power law with slopes $-0.98$, $-0.98$, and $-1.05$ across the three seeds. For comparison, if $\hat{W}(t)$ converges at the asymptotic linear-model rate $O(1/\log t)$, its $k$-step finite difference scales as $k / (t \log^2 t)$, whose local log-log slope over this finite window is slightly steeper ($-1.19$ measured in steps, or $-1.43$ in epochs). In particular, the weight direction does not literally freeze; it continues to refine slowly while the norm diverges, confirming that our measurement instrument reproduces the qualitative implicit-bias regime of Soudry et al. (2018) in a nonlinear network.

### The estimator hierarchy in practice

Evaluating the final-quarter mean of $\rho_{\mathrm{global}}$ reveals why the choice of estimator matters (Table 2, Figure 1A):

- Epoch displacement $\rho_{\mathrm{disp}}$: $0.846 \pm 0.006$.
- Full-batch gradient $\rho_{\mathrm{full}}$: $0.321 \pm 0.027$.
- Per-step minibatch gradient $\rho_{\mathrm{step}}$: $0.00156 \pm 0.00004$ (roughly $4\times$ the random chance baseline $1/2560$).

Thus, at epoch 150, 85% of the net parameter travel within an epoch lies along the single global scaling direction, even though the instantaneous full-batch gradient is still roughly two-thirds tangential. Because direction convergence is logarithmic, tangential gradients remain nonzero at finite epoch counts, but their components fluctuate around the converging direction and largely cancel across the 468 steps of an epoch. Per-step minibatch noise is much larger still, keeping $\rho_{\mathrm{step}}$ near chance throughout training. Measuring only minibatch gradients would completely hide error juicing; comparing all three estimators separates where the optimizer wanders on each step from where it actually travels over training.

### Why there is no inflection at zero training error

Contrary to our initial binary separation hypothesis, $\rho_{\mathrm{disp}}$ does not wait until zero training error (around epoch 34) to rise. Instead, it climbs smoothly from epoch 0 ($0.31$ in epoch 1, reaching $0.68$ by epoch 10). The Euler identity in Section 2.2 explains why: radial growth is governed by the *aggregate* sign of $\sum_i (\sum_k p_{ik} z_{ik} - z_{i,y_i})$, not by whether the last 0.1% of training examples are correctly classified. On MNIST, the MLP already exceeds 95% training accuracy within the first epoch, so correctly classified examples immediately dominate the radial derivative. Observing radial dominance early is actually helpful for diagnostics, though testing whether a sharp inflection appears on a late-separating dataset (such as noisy labels) remains open (Section 9).

### Global versus per-row scaling and head-bias sensitivity

Across roughly 210,000 logged steps, $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ holds with zero violations. The average gap $\rho_{\mathrm{row}} - \rho_{\mathrm{global}}$ is nonzero but very small: $0.0057 \pm 0.0003$ for epoch displacement and $0.0313 \pm 0.0009$ for the full-batch gradient. Per-class scale drift therefore accounts for less than 1% of net epoch travel; juicing acts predominantly as a single global temperature. This observation anticipates both our intervention comparison in Section 4 and the empirical effectiveness of single-scalar post-hoc temperature scaling in Section 7.

Finally, repeating the experiment on seed 0 with a bias term retained in the final layer and using joint $(W, b)$ radial projection reproduces every quantity within seed noise ($\rho_{\mathrm{disp}} = 0.866$, final $\|W\|_F = 11.60$, per-row gap $0.0059$, and per-step $\rho_{\mathrm{joint}}$ at the noise floor). Dropping the head bias simplifies the exact algebra without changing the dynamics. Per-seed estimator trajectories are provided in the supplementary material.
