# 4. E2 — the intervention

E1 is correlational. E2 removes the radial degree of freedom and measures what
happens to the loss, upstream norms, and signed calibration.

![Figure 2: intervention grid](fig_e2_intervention.png)

**Figure 2.** Same MNIST MLP, 80 epochs, 3 seeds, SGD (lr 0.1) and Adam
(lr 1e-3). Arms: *baseline* (init head $\|W\|_F = 1.83$, body $\|(W_1,b_1)\|_F = 9.23$);
*global* ($\|W\|_F$ projected to $\sqrt{10} \approx 3.162$ after every step —
a fixed global scale); *row* (head rows projected to unit norm); *full* (row
constraint plus body $(W_1, b_1)$ jointly projected to its init norm $9.23$).
**A.** Final train loss (log). **B.** Loss curves. **C.** Final test ECE.
**D.** Constraint check: the head norm is pinned at $3.162$ in all constrained
arms while the baseline grows $1.83 \to 10.8\text{–}11.7$.

All constraints are post-step projections of the iterate, not weight-norm
reparametrizations. The distinction matters to optimization-side readers:
projection leaves the gradient field untouched and removes the radial degree
of freedom from the iterate, whereas reparametrization alters the gradient
geometry via the chain rule. We test the former.

## Results

| arm | opt | final train loss | test acc | test ECE | conf − acc | $T^*_{\mathrm{val}}$ | $\|(W_1, b_1)\|$ end |
|---|---|---|---|---|---:|---:|---:|
| baseline | sgd | 0.0007 ± 0.0000 | 0.9823 ± 0.0004 | 0.0094 ± 0.0006 | +0.0092 | 1.77 | 14.71 |
| baseline | adam | 0.0049 ± 0.0013 | 0.9803 ± 0.0008 | 0.0163 ± 0.0010 | +0.0163 | 4.37 | 64.90 |
| global | sgd | 0.0129 ± 0.0004 | 0.9824 ± 0.0011 | **0.0034 ± 0.0005** | **+0.0002** | **1.03** | 21.05 |
| global | adam | 0.0001 ± 0.0000 | 0.9841 ± 0.0001 | 0.0102 ± 0.0001 | +0.0101 | 2.10 | **75.18** |
| row | sgd | 0.0133 ± 0.0004 | 0.9823 ± 0.0009 | **0.0035 ± 0.0006** | **+0.0002** | **1.03** | 21.13 |
| row | adam | 0.0001 ± 0.0000 | 0.9840 ± 0.0005 | 0.0103 ± 0.0005 | +0.0101 | 2.05 | **76.41** |
| full | sgd | 0.0519 ± 0.0009 | 0.9793 ± 0.0011 | 0.0166 ± 0.0011 | **−0.0163** | **0.75** | 9.23 |
| full | adam | 0.0874 ± 0.0025 | 0.9714 ± 0.0018 | 0.0201 ± 0.0023 | **−0.0195** | **0.77** | 9.23 |

*(Signed calibration `conf − acc` is mean confidence minus test accuracy;
$T^*_{\mathrm{val}}$ is post-hoc optimal temperature fit on a 5k validation
half of the test set.)*

**The causal claim holds where the constraint binds (P6: pass for SGD).**
Under either head constraint, SGD's train loss plateaus at a floor $18\times$
above baseline while test accuracy is unchanged ($98.23\text{–}98.24\%$) and
ECE improves by **63–64%** ($0.0094 \to 0.0034\text{–}0.0035$), landing
virtually at zero signed calibration error (`conf − acc = +0.0002`,
$T^*_{\mathrm{val}} = 1.03$). The `row` and `global` arms match within seed
noise on every metric (P8 answered, consistent with E1's gap of 0.0057):
per-row scale freedom adds nothing measurable beyond global temperature.

**Scale leaks through a single homogeneous layer, and Adam exploits it
(amendment A2).** Under the exact same head constraints, Adam reaches train
loss $0.0001$ — $50\times$ *lower* than its own unconstrained baseline — and
stays overconfident (`conf − acc = +0.0101`, $T^*_{\mathrm{val}} = 2.05\text{–}2.10$).
Direct measurement of the hidden layer explains how: while SGD lets the body
norm grow modestly ($9.23 \to 21.1$), Adam drives $\|(W_1, b_1)\|_F$ to
**$75.2\text{–}76.4$** (even higher than baseline Adam's $64.9$, and $3.6\times$
constrained SGD). Because Linear+ReLU is positively homogeneous (Lyu and Li,
2020), a single upstream layer re-creates the scale degree of freedom removed
from the head. A constraint on one layer of a deep homogeneous network is not
an intervention on the function's output scale.

**Closing the leak overshoots into measured under-confidence.** The `full` arm
pins both head and body ($3.162$ and $9.23$) and floors both optimizers, but
accuracy drops ($0.3\%$ SGD, $0.9\%$ Adam) and ECE worsens relative to
baseline. Signed calibration confirms that both optimizers cross to the
**under-confident** side across all seeds: `conf − acc` flips to **$-0.0163$**
($T^*_{\mathrm{val}} = 0.75$) for SGD and **$-0.0195$** ($T^*_{\mathrm{val}} = 0.77$)
for Adam. Note two caveats: the `full` arm pins the body at $1.0\times$ its
init norm (whereas `global`/`row` pin the head at $1.73\times$ init) and does
not re-tune the learning rate for the constrained manifold (Section 5 shows
that manifold projection alters optimal learning rates). Even so, the sign flip
is unmistakable: suppressing scale too aggressively miscalibrates in the
opposite direction, previewing E4's two-sided calibration law.

One registered prediction (P7: closing the Adam-vs-SGD loss gap from
arXiv:2601.06478) could not be evaluated here because its premise does not hold
in this supervised CE testbed — baseline SGD reaches lower loss than baseline
Adam ($0.0007$ vs. $0.0049$). Section 5 evaluates P7 on its intended
autoencoder testbed.
