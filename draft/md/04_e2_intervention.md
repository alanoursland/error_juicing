# 4. Experiment 2: Causal Norm Constraints and Upstream Scale Leakage

Experiment 1 shows that most late-training head travel is radial, but observational decomposition alone does not prove causality. In Experiment 2, we intervene directly by projecting parameter norms onto a fixed manifold after every optimizer step and observing how training loss, test accuracy, hidden-layer norms, and signed calibration respond.

We use the same MNIST MLP ($784 \to 256 \to 10$, 80 epochs, 3 seeds) crossed with two optimizers: plain SGD (learning rate $0.1$) and Adam (learning rate $10^{-3}$). We evaluate four arms:
1. *Baseline:* unconstrained training (initial head norm $\|W\|_F = 1.83$; initial hidden-layer norm $\|(W_1, b_1)\|_F = 9.23$).
2. *Global head constraint:* after each step, $\|W\|_F$ is projected to $\sqrt{10} \approx 3.162$ (fixing the head's global scale).
3. *Per-row head constraint:* after each step, each row $w_j$ of $W$ is projected to unit Euclidean norm (matching the total Frobenius norm $\sqrt{10}$ of the global arm while also removing per-class scale freedom).
4. *Full-network constraint:* per-row unit norm on the head plus joint projection of the hidden layer's $(W_1, b_1)$ to its initial norm $9.23$.

We apply these constraints via post-step projection of the iterate rather than weight-normalization reparametrization. Projection leaves the unconstrained gradient field intact and removes only the radial degree of freedom from the iterate, whereas reparametrization alters the gradient geometry through the chain rule.

To determine whether a model is overconfident or under-confident rather than merely miscalibrated, we log two signed diagnostics alongside standard ECE: the mean signed calibration gap (mean test confidence minus test accuracy, positive for overconfidence and negative for under-confidence) and a post-hoc optimal temperature $T^*_{\mathrm{val}}$ fit by minimizing negative log-likelihood on a 5,000-example validation split of the MNIST test set ($T^*_{\mathrm{val}} > 1$ indicates overconfidence; $T^*_{\mathrm{val}} < 1$ indicates under-confidence).

![Figure 2: intervention grid](fig_e2_intervention.png)

*Figure 2.* Causal norm constraints on MNIST MLP (80 epochs, 3 seeds). (A) Final training loss on a log scale. (B) Training loss trajectories. (C) Final test ECE. (D) Head norm $\|W\|_F$ trajectories confirming that all constrained arms remain pinned at $\sqrt{10} \approx 3.162$ while baseline norms grow from $1.83$ to $10.8\text{–}11.7$.

| Arm | Optimizer | Final train loss | Test acc | Test ECE | Mean conf $-$ acc | $T^*_{\mathrm{val}}$ | Final $\|(W_1, b_1)\|_F$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | SGD | $0.0007 \pm 0.0000$ | $0.9823 \pm 0.0004$ | $0.0094 \pm 0.0006$ | $+0.0092$ | $1.77$ | $14.71$ |
| Baseline | Adam | $0.0049 \pm 0.0013$ | $0.9803 \pm 0.0008$ | $0.0163 \pm 0.0010$ | $+0.0163$ | $4.37$ | $64.90$ |
| Global | SGD | $0.0129 \pm 0.0004$ | $0.9824 \pm 0.0011$ | $0.0034 \pm 0.0005$ | $+0.0002$ | $1.03$ | $21.05$ |
| Global | Adam | $0.0001 \pm 0.0000$ | $0.9841 \pm 0.0001$ | $0.0102 \pm 0.0001$ | $+0.0101$ | $2.10$ | $75.18$ |
| Row | SGD | $0.0133 \pm 0.0004$ | $0.9823 \pm 0.0009$ | $0.0035 \pm 0.0006$ | $+0.0002$ | $1.03$ | $21.13$ |
| Row | Adam | $0.0001 \pm 0.0000$ | $0.9840 \pm 0.0005$ | $0.0103 \pm 0.0005$ | $+0.0101$ | $2.05$ | $76.41$ |
| Full | SGD | $0.0519 \pm 0.0009$ | $0.9793 \pm 0.0011$ | $0.0166 \pm 0.0011$ | $-0.0163$ | $0.75$ | $9.23$ |
| Full | Adam | $0.0874 \pm 0.0025$ | $0.9714 \pm 0.0018$ | $0.0201 \pm 0.0023$ | $-0.0195$ | $0.77$ | $9.23$ |

*Table 3.* Experiment 2 results (3-seed mean $\pm$ std).

### Head constraints floor loss and calibrate SGD

Under plain SGD, removing the head's radial degree of freedom produces the causal effect predicted by Section 2. Both the global and per-row head constraints halt late loss descent at a floor around $0.013$ ($18\times$ above baseline's $0.0007$) while test accuracy remains virtually unchanged ($98.23\text{–}98.24\%$ versus $98.23\%$). Simultaneously, test ECE drops by 63% to 64% (from $0.0094$ to $0.0034\text{–}0.0035$), and the signed diagnostics land directly on calibration (mean confidence minus accuracy $= +0.0002$, $T^*_{\mathrm{val}} = 1.03$).

Comparing the global and per-row arms answers a structural question: the two constraints are indistinguishable across every logged metric for both SGD and Adam. Consistent with Experiment 1's small per-row gap ($0.0057$), constraining per-class norms adds nothing measurable beyond fixing a single global scale.

### Upstream scale leakage under Adam

Applying the exact same head constraints under Adam produces the opposite outcome: instead of plateauing at a higher floor, Adam drives the training loss down to $0.0001$, fifty times *lower* than its own unconstrained baseline ($0.0049$), and remains clearly overconfident (mean confidence minus accuracy $= +0.0101$, $T^*_{\mathrm{val}} = 2.05\text{–}2.10$).

Tracking the hidden-layer norm $\|(W_1, b_1)\|_F$ exposes the mechanism directly. Because a Linear+ReLU layer is positively homogeneous, scaling $(W_1, b_1)$ by $\alpha$ scales the hidden activations $h$ by $\alpha$, which in turn scales the logits $z = Wh$ by $\alpha$ even when $\|W\|_F$ is pinned. While head-constrained SGD lets the body norm grow moderately from $9.23$ to $21.1$, head-constrained Adam drives $\|(W_1, b_1)\|_F$ up to $75.2\text{–}76.4$ (even higher than baseline Adam's $64.9$, and $3.6\times$ higher than constrained SGD). In any network with homogeneous upstream layers, constraining only the final layer does not constrain the function's output scale; an aggressive optimizer simply relocates the scale growth one layer back.

### Over-constraining the whole network induces under-confidence

Pinning both the head and the body in the full-network arm closes the upstream leak and forces both optimizers onto flat loss floors ($0.052$ for SGD, $0.087$ for Adam). However, test accuracy declines slightly ($0.3\%$ for SGD and $0.9\%$ for Adam) and test ECE worsens relative to baseline ($0.0166$ and $0.0201$). The signed calibration diagnostics confirm why: both optimizers cross to the under-confident side across all three seeds, with mean confidence minus accuracy flipping to $-0.0163$ ($T^*_{\mathrm{val}} = 0.75$) for SGD and $-0.0195$ ($T^*_{\mathrm{val}} = 0.77$) for Adam.

Two experimental details should be kept in mind when interpreting the full-network arm. First, pinning the body to $1.0\times$ its initialization norm ($9.23$) while pinning the head to $1.73\times$ its initialization norm ($3.162$) sets an arbitrary overall scale that turns out to be too small for optimal calibration. Second, we did not re-tune the learning rates for the full-network manifold, and Section 5 shows that manifold projection shifts the optimal SGD learning rate. Even with those caveats, the sign flip in $T^*_{\mathrm{val}}$ establishes an important theme that recurs in Section 7: suppressing output scale too strongly miscalibrates in the opposite direction just as leaving it unchecked causes overconfidence.

Finally, we originally hoped to test whether norm constraints close the Adam-versus-SGD loss anomaly reported by Oursland (2026) on this supervised task. However, the anomaly's premise (Adam achieving lower training loss than SGD at baseline) does not occur here: baseline SGD reaches lower loss than baseline Adam ($0.0007$ versus $0.0049$). We therefore turn next to the unsupervised sparse autoencoder testbed where that anomaly actually appears.
