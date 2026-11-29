# 10. Conclusion

Once a classifier separates its training data (or whenever its aggregate radial
derivative turns negative), cross-entropy contains a hard-decision-preserving
descent direction — pure output scale — that lowers loss indefinitely while
buying only confidence. We built a parameter-space radial/tangential
decomposition and estimator hierarchy to measure it, watched it absorb 85% of
late-training head travel on MNIST while accuracy stayed flat, removed it
causally to floor the loss and cut calibration error by 63–64% under SGD while
directly measuring Adam's scale leakage through a single homogeneous hidden
layer, resolved the predecessor SAE's Adam–SGD loss anomaly in closed form
(showing standardized feature quality is unchanged once a probe-scaling
artifact is removed), measured exact advection vs. diffusion and shift-null
drift across SGD, Adam, and AdamW, and evaluated six calibration training
recipes on a common held-out scale axis.

Across those experiments, one global scale degree of freedom accounts for most
of the observed pathology: per-row scale drift is negligible compared to global
scale ($\rho_{\mathrm{row}} - \rho_{\mathrm{global}} = 0.0057$), row and
global constraints coincide, and a single held-out post-hoc temperature removes
54–85% of every CIFAR-10 arm's miscalibration. Yet volume control is a
two-sided dial rather than a switch — over-suppression in E2's full constraint
and E4's label smoothing produces measured under-confidence ($T^* < 1$), and
label smoothing additionally introduces an irreducible shape residual that no
scalar temperature repairs.

Several registered predictions failed or split across estimators (P2, P4-full,
P9-disp, P10, P11a, P11c), and auditing the experiments directly uncovered
subtle measurement traps — unsigned radial integrals, unnormalized linear
probes, raw-vs-deployed temperature fits, and unseparated high-LR Adam runs.
Addressing each trap directly replaced convenient narratives with tighter,
verified mechanisms: the scale degree of freedom in log-sum-exp objectives is
measurable, removable, and quantifiable as a two-sided dial on confidence.
