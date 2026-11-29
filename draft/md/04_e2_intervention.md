# 4. Experiment 2: Norm Constraints and Upstream Leakage

Experiment 1 is observational. To test the causal role of head scaling, Experiment 2 constrains parameter norms via post-step projection on the same MNIST MLP ($784 \to 256 \to 10$, 80 epochs, standardized inputs, batch size $128$, three seeds) under plain SGD (learning rate $0.1$) and Adam (learning rate $10^{-3}$).

We compare four arms:
1. *Baseline:* unconstrained training (initial head norm $\|W\|_F = 1.83$; initial hidden-layer norm $\|(W_1, b_1)\|_F = 9.23$).
2. *Global head constraint:* after each step, $\|W\|_F$ is projected to $\sqrt{10} \approx 3.162$ (an initial rescale of $1.73\times$).
3. *Per-row head constraint:* after each step, each row $w_j$ of $W$ is projected to unit Euclidean norm (same Frobenius norm $\sqrt{10}$ as the global arm, removing per-class norm freedom).
4. *Full-network constraint:* per-row unit norm on $W$ plus joint projection of the hidden layer $(W_1, b_1)$ to its initialization norm $9.23$.

Constraints are applied by projecting iterates after each optimizer step rather than by weight-normalization reparametrization, leaving the unconstrained gradient field intact and removing radial travel from the iterate. (Compare Gupta et al., 2021, who combine tangent gradient projection with layer-norm renormalization, and Prieto et al., 2025, who project the radial gradient component out directly.)

Calibration is evaluated on the 10,000-image MNIST test set using 15 equal-width confidence bins on $(0, 1]$ for ECE, alongside two signed diagnostics: mean test confidence minus test accuracy (positive for overconfidence, negative for under-confidence) and a post-hoc temperature $T^*_{\mathrm{val}}$ fit via L-BFGS minimizing negative log-likelihood on a deterministic 5,000-example validation half of the test set (random permutation, seed 0).

![Figure 2: intervention grid](fig_e2_intervention.png)

*Figure 2.* Norm-constraint grid on MNIST MLP (80 epochs, 3 seeds). (A) Final training loss (log scale). (B) Mean training-loss curves. (C) Final test ECE. (D) Head norm $\|W\|_F$ trajectories confirming exact pinning at $3.162$ in all constrained arms.

| Arm | Opt | Final train loss | Test acc | Test ECE | Mean conf $-$ acc | $T^*_{\mathrm{val}}$ | Final $\|(W_1, b_1)\|_F$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | SGD | $0.0007 \pm 0.0000$ | $0.9823 \pm 0.0004$ | $0.0094 \pm 0.0006$ | $+0.0092 \pm 0.0004$ | $1.77 \pm 0.02$ | $14.71 \pm 0.01$ |
| Baseline | Adam | $0.0049 \pm 0.0013$ | $0.9803 \pm 0.0008$ | $0.0163 \pm 0.0010$ | $+0.0163 \pm 0.0010$ | $4.37 \pm 0.12$ | $64.90 \pm 2.03$ |
| Global | SGD | $0.0129 \pm 0.0004$ | $0.9824 \pm 0.0011$ | $0.0034 \pm 0.0005$ | $+0.0002 \pm 0.0011$ | $1.03 \pm 0.01$ | $21.05 \pm 0.02$ |
| Global | Adam | $0.0001 \pm 0.0000$ | $0.9841 \pm 0.0001$ | $0.0102 \pm 0.0001$ | $+0.0101 \pm 0.0000$ | $2.10 \pm 0.01$ | $75.18 \pm 0.43$ |
| Row | SGD | $0.0133 \pm 0.0004$ | $0.9823 \pm 0.0009$ | $0.0035 \pm 0.0006$ | $+0.0002 \pm 0.0009$ | $1.03 \pm 0.01$ | $21.13 \pm 0.01$ |
| Row | Adam | $0.0001 \pm 0.0000$ | $0.9840 \pm 0.0005$ | $0.0103 \pm 0.0005$ | $+0.0101 \pm 0.0005$ | $2.05 \pm 0.04$ | $76.41 \pm 0.31$ |
| Full | SGD | $0.0519 \pm 0.0009$ | $0.9793 \pm 0.0011$ | $0.0166 \pm 0.0011$ | $-0.0163 \pm 0.0012$ | $0.75 \pm 0.01$ | $9.23 \pm 0.01$ |
| Full | Adam | $0.0874 \pm 0.0025$ | $0.9714 \pm 0.0018$ | $0.0201 \pm 0.0023$ | $-0.0195 \pm 0.0027$ | $0.77 \pm 0.02$ | $9.23 \pm 0.01$ |

*Table 3.* Experiment 2 outcomes (3-seed mean $\pm$ std).

### Head constraints under SGD

Under SGD, both the global and per-row head constraints cause training loss to plateau around $0.013$ under this 80-epoch budget and learning rate (compared to $0.0007$ at baseline), while test accuracy remains unchanged ($98.23\%\text{–}98.24\%$ versus $98.23\%$). Test ECE falls by $63\%\text{–}64\%$ (from $0.0094$ to $0.0034\text{–}0.0035$), and both signed diagnostics sit near zero miscalibration (mean confidence minus accuracy $= +0.0002$, $T^*_{\mathrm{val}} = 1.03$). Across every metric and both optimizers, the global and per-row arms agree within seed variance, consistent with Experiment 1's small per-row gap.

### Upstream norm growth under Adam

Under Adam, the same head-only constraints fail to produce a higher loss plateau: training loss drops to $0.0001$, fifty times below baseline Adam ($0.0049$), and test predictions remain overconfident (mean confidence minus accuracy $= +0.0101$, $T^*_{\mathrm{val}} = 2.05\text{–}2.10$). Tracking the hidden layer shows why: while head-constrained SGD lets $\|(W_1, b_1)\|_F$ grow from $9.23$ to $21.1$, head-constrained Adam drives $\|(W_1, b_1)\|_F$ up to $75.2\text{–}76.4$ (above baseline Adam's $64.9$). Because a Linear+ReLU hidden layer is positively homogeneous, scaling $(W_1, b_1)$ scales logits even when $\|W\|_F$ is fixed. Although hidden-layer norm growth reflects feature adaptation alongside scaling, the combination of a $75\text{–}76$ body norm, $0.0001$ training loss, and $T^*_{\mathrm{val}} > 2$ shows Adam bypassing the head constraint through the upstream layer.

### Full-network constraint and under-confidence

The full-network arm (added after observing Adam's leakage) pins both layers and produces flat loss plateaus for both optimizers ($0.052$ for SGD, $0.087$ for Adam), at the cost of lower test accuracy ($0.3\%$ drop for SGD, $0.9\%$ for Adam) and higher test ECE ($0.0166$ and $0.0201$). The signed diagnostics show that both optimizers become under-confident across all seeds: mean confidence minus accuracy flips to $-0.0163 \pm 0.0012$ ($T^*_{\mathrm{val}} = 0.75$) for SGD and $-0.0195 \pm 0.0027$ ($T^*_{\mathrm{val}} = 0.77$) for Adam. The exact plateau heights depend on the chosen norm targets ($3.162$ and $9.23$) and learning rates, while the sign flip shows that overly tight norm constraints miscalibrate in the under-confident direction.

Finally, our advance prediction that norm constraints would close the Adam-versus-SGD loss gap reported in Oursland (2026) could not be tested on this supervised task because baseline SGD already achieved lower training loss than baseline Adam ($0.0007$ versus $0.0049$). Section 5 evaluates that question on the sparse autoencoder where the gap actually appears.
