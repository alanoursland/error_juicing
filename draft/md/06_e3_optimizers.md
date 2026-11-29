# 6. Experiment 3: How SGD, Adam, and AdamW Grow Weight Norms

In Experiment 2, baseline Adam ended with worse calibration than baseline SGD ($0.0163$ versus $0.0094$ ECE at similar test accuracy) and leaked aggressively through the hidden layer when the head was constrained. A natural hypothesis is that because the post-separation radial gradient is small but persistently signed, Adam's per-coordinate normalization cancels out the decaying gradient magnitude and pushes the iterate further along the radial direction than SGD does.

To test this mechanism directly, we train the MNIST MLP for 80 epochs across three seeds using SGD ($\mathrm{lr} \in \{0.05, 0.1\}$), Adam ($\mathrm{lr} \in \{10^{-4}, 3 \times 10^{-4}, 10^{-3}\}$), and AdamW with default weight decay $0.01$ ($\mathrm{lr} \in \{10^{-4}, 3 \times 10^{-4}, 10^{-3}\}$). Rather than relying on a single summary statistic, we log four complementary quantities in the final quarter of training: per-step realized radiality $\rho_{\mathrm{step}}$, epoch-displacement radiality $\rho_{\mathrm{disp}}$, the exact step-level and epoch-level advection and diffusion terms from Section 2.5 ($\|W + \Delta W\|_F^2 - \|W\|_F^2 = 2\langle W, \Delta W\rangle_F + \|\Delta W\|_F^2$), and the softmax shift-null fraction along $\mathbf{1}u^\top$.

![Figure 4: optimizer asymmetry and measured advection vs. diffusion](fig_e3_optimizer.png)

*Figure 4.* Optimizer comparison on the MNIST MLP (80 epochs, 3 seeds). (A) Epoch-displacement radial fraction $\rho_{\mathrm{disp}}$ over training. (B) Exact epoch-level decomposition $\Delta\|W\|_F^2 = 2\langle W, \Delta W_{\mathrm{ep}}\rangle_F + \|\Delta W_{\mathrm{ep}}\|_F^2$ averaged over the final quarter. (C) Head norm $\|W\|_F$ trajectories.

| Optimizer | lr | Final train err | $\rho_{\mathrm{disp}}$ | $\rho_{\mathrm{step}}$ | $\Delta\|W\|_F^2$/ep | Adv (step) | Diff (step) | Adv (ep) | Diff (ep) | Shift % | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD | $0.05$ | $0.00000$ | $0.782 \pm 0.011$ | $0.00127$ | $+0.473$ | $+0.472$ | $+0.002$ | $+0.473$ | $+0.001$ | $0.32\%$ | $0.0085$ |
| SGD | $0.1$ | $0.00000$ | $0.831 \pm 0.006$ | $0.00153$ | $+0.413$ | $+0.413$ | $+0.001$ | $+0.413$ | $+0.000$ | $0.27\%$ | $0.0094$ |
| Adam | $10^{-4}$ | $0.00000$ | $0.755 \pm 0.005$ | $0.02640$ | $+1.013$ | $+1.012$ | $+0.000$ | $+1.007$ | $+0.005$ | $3.41\%$ | $0.0112$ |
| Adam | $3\times 10^{-4}$ | $0.00000$ | $0.376 \pm 0.045$ | $0.01622$ | $+0.516$ | $+0.513$ | $+0.003$ | $+0.502$ | $+0.014$ | $4.17\%$ | $0.0124$ |
| Adam | $10^{-3}$ | $0.00141$ | $0.003 \pm 0.000$ | $0.00043$ | $+1.077$ | $+1.035$ | $+0.042$ | $+0.706$ | $+0.370$ | $6.73\%$ | $0.0163$ |
| AdamW | $10^{-4}$ | $0.00000$ | $0.745 \pm 0.005$ | $0.02422$ | $+0.972$ | $+0.972$ | $+0.000$ | $+0.967$ | $+0.005$ | $3.42\%$ | $0.0109$ |
| AdamW | $3\times 10^{-4}$ | $0.00000$ | $0.191 \pm 0.011$ | $0.00620$ | $+0.446$ | $+0.443$ | $+0.003$ | $+0.428$ | $+0.018$ | $4.23\%$ | $0.0124$ |
| AdamW | $10^{-3}$ | $0.00034$ | $0.100 \pm 0.140$ | $0.02859$ | $+0.305$ | $+0.268$ | $+0.037$ | $-0.003$ | $+0.307$ | $7.06\%$ | $0.0140$ |

*Table 5.* Final-quarter transport decomposition across optimizers and learning rates (3-seed means; test accuracy is $98.03\%$ to $98.25\%$ across all rows).

### Separation regime and estimator dependence

Comparing the per-step and epoch-displacement columns in Table 5 shows why evaluating only one learning rate or one estimator can be misleading. First, consider PyTorch's default Adam learning rate ($10^{-3}$) under a constant schedule. Unlike SGD or lower-learning-rate Adam, Adam at $10^{-3}$ never reaches zero training error (its final training error is $0.141\%$, roughly 85 misclassified examples per epoch). Large oscillations around those remaining misclassified examples swamp its radial alignment, pushing both $\rho_{\mathrm{step}}$ ($0.00043$) and $\rho_{\mathrm{disp}}$ ($0.003$) down to the noise floor.

When Adam uses a smaller learning rate that separates the training data ($10^{-4}$ or $3 \times 10^{-4}$, final training error $0.00000$), the behavior becomes much clearer. On the per-step metric $\rho_{\mathrm{step}}$, separated Adam reaches $0.0264$ ($10^{-4}$) and $0.0162$ ($3 \times 10^{-4}$), which is $11\times$ to $17\times$ higher than SGD ($0.00127\text{–}0.00153$) and $42\times$ to $68\times$ above random chance ($0.00039$). Per-coordinate normalization really does amplify per-step radial alignment once the data are separated. On epoch displacement $\rho_{\mathrm{disp}}$, however, SGD remains higher across every learning rate ($0.782\text{–}0.831$ versus $0.755$ and $0.376$), because SGD's tangential step shrinks proportionally with the vanishing tangential gradient whereas Adam keeps tangential step sizes active.

### Advection dominates norm growth in both SGD and Adam

If one inspected only Adam at learning rate $10^{-3}$ ($\rho_{\mathrm{disp}} = 0.003$ paired with $\Delta\|W\|_F^2 / \text{ep} = +1.077$), one might conclude that Adam inflates $\|W\|_F$ purely by tangential Pythagorean diffusion. Direct measurement of $2\langle W, \Delta W\rangle_F$ and $\|\Delta W\|_F^2$ refutes that conclusion across the entire Adam grid.

For separated Adam at learning rates $10^{-4}$ and $3 \times 10^{-4}$, directed advection accounts for $99.5\%$ to $99.96\%$ of step-level norm-squared growth and $97.4\%$ to $99.5\%$ of epoch-level growth. Moreover, separated Adam at $10^{-4}$ advects $2.45\times$ faster than SGD ($+1.013$ versus $+0.413$ per epoch), directly explaining why Adam ends more overconfident than SGD across all three learning rates (ECE $0.0112\text{–}0.0163$ versus $0.0085\text{–}0.0094$). Even for unseparated Adam at $10^{-3}$, where $\rho_{\mathrm{disp}} = 0.003$ looks nearly orthogonal to $W$, step-level advection still accounts for $96.2\%$ of $\Delta\|W\|_F^2$ ($+1.035$ versus $+0.042$), and epoch-level advection accounts for $65.6\%$ ($+0.706$ versus $+0.370$). As explained in Section 2.5, because $\rho_{\mathrm{disp}} = \cos^2 \theta$, a value of $0.003$ still corresponds to $|\cos \theta| \approx 0.055$, which multiplied by $2\|W\|_F \approx 23$ yields a large advective term.

### Where epoch-level diffusion takes over: high-learning-rate AdamW

Decoupled weight decay adds an inward radial force proportional to $-\lambda W$. At low learning rates ($10^{-4}$), AdamW's inward decay is small compared to the outward cross-entropy gradient, so AdamW behaves much like Adam. At learning rate $10^{-3}$, however, the inward decay cancels outward epoch advection on average (mean epoch advection $-0.003$, turning strictly negative at $-0.254$ in seed 2 once separated). In that balanced regime, epoch-level tangential churn ($+0.307$) supplies essentially all remaining norm growth. This equilibrium mirrors the spherical-motion balance derived by Wan et al. (2021) for scale-invariant weights, appearing here on the softmax head once weight decay offsets the radial cross-entropy gradient. It also contrasts with AdamP (Heo et al., 2021), which projects out radial updates on BatchNorm-scale-invariant layers where the radial loss gradient is identically zero.

### Drift into the softmax shift-null subspace

Finally, the shift-fraction column of Table 5 confirms the symmetry distinction predicted in Section 2.3. Because exact cross-entropy gradients sum to zero across classes, SGD never moves into the shift-null subspace $\mathbf{1}u^\top$, keeping the shift fraction at its small initialization residual ($0.27\%\text{–}0.32\%$). Coordinate-wise adaptive updates break zero row-sum and deposit $3.4\%$ to $7.1\%$ of $\|W\|_F^2$ into $\mathbf{1}u^\top$. While an order of magnitude larger than SGD, this null-space component remains minor: more than $93\%$ of Adam's norm growth still resides in the softmax-active subspace that sharpens predicted probabilities.
