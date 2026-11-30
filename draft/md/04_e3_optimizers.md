# 4. Optimizer Transport Accounting: SGD, Adam, and AdamW

Having established the head-weight estimators under plain SGD, we next compare how SGD, Adam, and AdamW grow head norms on the exact same MNIST MLP (standardized inputs, 80 epochs, batch size $128$, three seeds). Before running this experiment, we hypothesized that because post-separation radial gradients are small but persistently signed, Adam's per-coordinate normalization would allocate a larger fraction of its realized step to the radial direction than SGD ($\rho_{\mathrm{step}}(\mathrm{Adam}) > 1.5\times \rho_{\mathrm{step}}(\mathrm{SGD})$).

We evaluate SGD ($\mathrm{lr} \in \{0.05, 0.1\}$), Adam ($\mathrm{lr} \in \{10^{-4}, 3 \times 10^{-4}, 10^{-3}\}$), and AdamW with default weight decay $0.01$ ($\mathrm{lr} \in \{10^{-4}, 3 \times 10^{-4}, 10^{-3}\}$). Over the final quarter of training (epochs 60–79), we measure realized per-step $\rho_{\mathrm{step}}$, epoch-displacement $\rho_{\mathrm{disp}}$, the exact step-level and epoch-level linear radial drift ($2\langle W, \Delta W\rangle_F$) and quadratic update energy ($\|\Delta W\|_F^2$) of the head matrix $W$, and initialization-adjusted squared-norm growth in the softmax shift-null subspace $\mathbf{1}u^\top$.

![Figure 2: optimizer asymmetry and measured advection vs. quadratic energy](fig_e3_optimizer.png)

*Figure 2.* Head-weight dynamics across optimizers on the MNIST MLP (80 epochs, 3 seeds). (A) Epoch-displacement $\rho_{\mathrm{disp}}$. (B) Epoch-level linear radial drift $2\langle W, \Delta W_{\mathrm{ep}}\rangle_F$ versus quadratic update energy $\|\Delta W_{\mathrm{ep}}\|_F^2$ in the final quarter. (C) Head norm $\|W\|_F$ trajectories.

| Optimizer | lr | Final err | $\rho_{\mathrm{disp}}$ | $\rho_{\mathrm{step}}$ | $\Delta\|W\|_F^2$/ep | Adv (step) | Quad (step) | Adv (ep) | Quad (ep) | $\Delta$Shift % | Test ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD | $0.05$ | $0.00000$ | $0.782 \pm 0.011$ | $0.00127$ | $+0.473$ | $+0.472$ | $+0.002$ | $+0.473$ | $+0.001$ | $0.00\%$ | $0.0085$ |
| SGD | $0.1$ | $0.00000$ | $0.831 \pm 0.006$ | $0.00153$ | $+0.413$ | $+0.413$ | $+0.001$ | $+0.413$ | $+0.000$ | $+0.01\%$ | $0.0094$ |
| Adam | $10^{-4}$ | $0.00000$ | $0.755 \pm 0.005$ | $0.02640$ | $+1.013$ | $+1.012$ | $+0.000$ | $+1.007$ | $+0.005$ | $+3.18\%$ | $0.0112$ |
| Adam | $3\times 10^{-4}$ | $0.00000$ | $0.376 \pm 0.045$ | $0.01622$ | $+0.516$ | $+0.513$ | $+0.003$ | $+0.502$ | $+0.014$ | $+4.07\%$ | $0.0124$ |
| Adam | $10^{-3}$ | $0.00141$ | $0.003 \pm 0.000$ | $0.00043$ | $+1.077$ | $+1.035$ | $+0.042$ | $+0.706$ | $+0.370$ | $+6.86\%$ | $0.0163$ |
| AdamW | $10^{-4}$ | $0.00000$ | $0.745 \pm 0.005$ | $0.02422$ | $+0.972$ | $+0.972$ | $+0.000$ | $+0.967$ | $+0.005$ | $+3.19\%$ | $0.0109$ |
| AdamW | $3\times 10^{-4}$ | $0.00000$ | $0.191 \pm 0.011$ | $0.00620$ | $+0.446$ | $+0.443$ | $+0.003$ | $+0.428$ | $+0.018$ | $+4.13\%$ | $0.0124$ |
| AdamW | $10^{-3}$ | $0.00034$ | $0.100 \pm 0.140$ | $0.02859$ | $+0.305$ | $+0.268$ | $+0.037$ | $-0.003$ | $+0.307$ | $+7.29\%$ | $0.0140$ |

*Table 3.* Final-quarter head-weight transport across optimizers and learning rates (3-seed means; test accuracy is $98.03\%\text{–}98.25\%$ across all rows). $\Delta$Shift % reports $\Delta\|W_{\mathrm{shift}}\|_F^2 / \Delta\|W\|_F^2$ from epoch 0 to epoch 79.

### Separation regime and estimator split

The advance prediction for Adam versus SGD splits by learning rate and estimator within our tested grid. Under a constant learning rate of $10^{-3}$, Adam never reaches zero training error (final error $0.141\%$, roughly 85 misclassified examples per epoch), and oscillations around those errors keep both $\rho_{\mathrm{step}}$ ($0.00043$) and $\rho_{\mathrm{disp}}$ ($0.003$) near chance. At the lower tested learning rates where Adam separates the training data ($10^{-4}$ and $3 \times 10^{-4}$, final error $0.00000$), realized per-step $\rho_{\mathrm{step}}$ rises to $0.0264$ and $0.0162$, which is $11\times\text{–}17\times$ larger than the tested SGD runs ($0.00127\text{–}0.00153$) and $42\times\text{–}68\times$ above random chance ($0.00039$). On epoch-displacement $\rho_{\mathrm{disp}}$, however, SGD stays higher across all tested learning rates ($0.782\text{–}0.831$ versus $0.755$ and $0.376$ for separated Adam), because SGD's tangential steps shrink with gradient magnitude while Adam maintains larger tangential motion. This empirical decoupling between radial growth and tangential motion under Adam is qualitatively consistent with the single-layer softmax teacher-student analysis of Lee et al. (2026).

### Linear radial drift versus quadratic update energy

Measuring $2\langle W, \Delta W\rangle_F$ and $\|\Delta W\|_F^2$ explicitly prevents misreading small $\rho_{\mathrm{disp}}$ as purely quadratic growth. Across all tested SGD and plain Adam learning rates, the linear radial term supplies most squared-norm growth in this 80-epoch window. For Adam at $10^{-4}$ and $3 \times 10^{-4}$, linear radial drift accounts for $99.5\%\text{–}99.96\%$ of step-level $\Delta\|W\|_F^2$ and $97.4\%\text{–}99.5\%$ of epoch-level $\Delta\|W\|_F^2$; at lr $10^{-4}$, Adam grows $\|W\|_F^2$ at $+1.013$/epoch ($2.45\times$ SGD lr $0.1$'s $+0.413$). Even for unseparated Adam at $10^{-3}$ ($\rho_{\mathrm{disp}} = 0.003$), linear radial drift still supplies $96.2\%$ of step-level growth ($+1.035$ versus $+0.042$) and $65.6\%$ of epoch-level growth ($+0.706$ versus $+0.370$). As discussed in Section 2.5, quadratic update energy $\|\Delta W\|_F^2$ includes deterministic tangential motion as well as stochastic fluctuations, and its relative share grows when aggregating from steps to epochs ($\sum_t \|\Delta W_t\|_F^2 = 0.042$ versus $\|\Delta W_{\mathrm{ep}}\|_F^2 = 0.370$ at lr $10^{-3}$).

Among the tested configurations, quadratic epoch energy dominates net growth in AdamW at learning rate $10^{-3}$. There, decoupled weight decay offsets outward epoch advection on average (mean epoch advection $-0.003$, reaching $-0.254$ in seed 2 once separated), leaving epoch-level quadratic update energy ($+0.307$) to drive remaining norm growth. That balance parallels the spherical-motion equilibrium studied by Wan et al. (2021) for scale-invariant weights, appearing on the classification head once weight decay offsets the outward cross-entropy gradient.

### Shift-null norm accumulation

Measuring the post-epoch-0 increment ratio $\Delta\|W_{\mathrm{shift}}\|_F^2 / \Delta\|W\|_F^2$ from epoch 0 to epoch 79 (Table 3) confirms that plain SGD adds virtually zero squared norm in the softmax-invariant shift subspace $\mathbf{1}u^\top$ ($0.00\%\text{–}0.01\%$). By contrast, Adam and AdamW deposit $3.18\%$ to $7.29\%$ of their post-epoch-0 squared-norm growth into $\mathbf{1}u^\top$ (even under a conservative upper bound assuming zero initial shift-null energy, the share from initialization to epoch 79 is at most $6.91\%$ for Adam and $7.32\%$ for AdamW). Adaptive updates thus accumulate measurable norm in the shift-null subspace, while over $92\%$ of their head squared-norm growth remains in the softmax-active subspace.
