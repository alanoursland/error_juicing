# Related work: four literatures, one missing volume term

Position for each: what they observed, what they fixed, what they did not derive.
The paper's claim is that all four observe the same object — the unconstrained
scale (volume) degree of freedom of an LSE objective — and that the
gradient–responsibility identity derives it rather than observes it.

## 1. Calibration

- Guo, Pleiss, Sun, Weinberger (2017), *On Calibration of Modern Neural Networks*.
  Observed: modern networks are overconfident; NLL overfits while accuracy
  saturates ("NLL overfitting"); miscalibration worsens as weight decay decreases.
  Fixed: post-hoc temperature scaling — a single learned α on the logits.
- Mukhoti, Kulharia, Sanyal, Golodetz, Torr, Dokania (2020), *Calibrating Deep
  Neural Networks using Focal Loss*. Observed: cross-entropy induces weight
  magnification; focal loss damps it (and explicitly cites Guo et al. 2017).
- Tian, Yung, Hsu, Kira (NeurIPS 2021), *A Geometric Perspective towards Neural
  Calibration via Sensitivity Decomposition* (arXiv:2110.14577). Decomposes
  softmax sensitivity into norm and angular components and links norm growth to
  miscalibration. Closest geometric neighbor to our E4 analysis; our additions
  are the parameter-space generator decomposition, the estimator hierarchy,
  causal interventions with leakage analysis, and the optimizer transport split.

Position: temperature scaling is exactly an after-the-fact correction of the scale
DOF — it adjusts the one parameter our decomposition isolates, and its empirical
success is evidence that late training motion was predominantly radial. Neither
paper decomposes the training dynamics or identifies which optimizer steps produce
the magnification. We derive the magnification from ∂L/∂z = p − y (post-separation
sign analysis, theory.md §2) and measure its share of the step budget.

## 2. OOD detection

- Wei, Xie, Cheng, Feng, An, Li (ICML 2022), *Mitigating Neural Network
  Overconfidence with Logit Normalization (LogitNorm)*. Observed: logit norm ‖z‖
  grows throughout training and keeps growing after accuracy saturates, causing
  overconfidence that breaks OOD scores. Fixed: train with z/‖z‖ at fixed
  temperature — constraining the norm during training.

Position: LogitNorm is the logit-level intervention of our E2, discovered
empirically for a different downstream goal. Their ‖z‖-growth curve is our
secondary E4 metric. They do not connect to the implicit-bias theory, do not
decompose weight motion, and treat the norm constraint as a trick rather than a
restored volume term.

## 3. Implicit bias theory

- Soudry, Hoffer, Nacson, Gunasekar, Srebro (2018), *The Implicit Bias of Gradient
  Descent on Separable Data*. Proved: for linear predictors on linearly separable
  data with logistic-family (exponential-tail) losses, GD's weight norm diverges
  like log t, the direction converges to the max-margin solution at rate
  O(1/log t), and the loss → 0.
- Ji, Telgarsky (2019): risk and parameter convergence refinements of the same
  phenomenon.
- Lyu, Li (2020), *Gradient Descent Maximizes the Margin of Homogeneous Neural
  Networks*: extends norm-divergence + margin-direction results to deep
  homogeneous nets — the reason scale can hide in any layer (theory.md §6) and
  the justification for our logit-level measurements.
- Poggio, Banburski, Liao (2020), *Theoretical issues in deep networks* /
  *Complexity control by gradient descent in deep networks* (PNAS / Nature Comm.
  2020): norm divergence under separability with normalized outputs determining
  margin and generalization.

## 3b. Grokking, radial suppression, and optimizer-side projection

- Prieto, Barsbey, Mediano, Birdal (ICLR 2025), *Grokking at the Edge of
  Numerical Stability* (ICLR 2025, §§4–5). Defines **naïve loss minimization
  (NLM)** as decreasing cross-entropy after memorization by uniformly scaling
  logits along the current weight direction without altering discrete
  predictions; measures gradient-weight cosine alignment approaching 0.9 in
  output layers; introduces **$\perp$Grad** to project out the radial gradient
  component and prevent floating-point Softmax Collapse. Direct conceptual and
  mathematical predecessor in the grokking literature; our paper adds the
  stochastic three-estimator hierarchy (per-step vs. full-batch vs. epoch),
  global vs. per-row nesting, shift-null drift, upstream layer leakage under
  Adam, advection vs. quadratic step-energy accounting, and CIFAR-10
  calibration regularizers.
- Gupta, Ramanath, Shi, Ramachandran, Zhou, Zhou, Keerthi (2021), *Logit
  Attenuating Weight Normalization (LAWN)* (arXiv:2108.05839). Analyzes how a
  final homogeneous subnetwork lets weights and logits grow while training loss
  approaches zero, notes adaptive optimizers suffer more than SGD, and
  constrains layer norms via tangent projections and renormalization (including
  an Adam variant) for generalization and calibration.
- Tiwari, Chauhan, Singh (June 2026), *Radial Suppression Accelerates
  Algorithmic Generalization* (arXiv:2606.32000; ICML 2026 Workshop).
  Contemporaneous preprint developing a radial-angular decomposition and
  squared radial-energy fraction vs. $1/d$ random baseline in **activation
  space** for grokking tasks, with a hypersphere norm penalty.
- Lee, Basil, Liu, Gore (September 2026), *Optimizer-dependent training
  dynamics converge to the same one-third optimal data scaling*. Decomposes
  single-layer softmax teacher-student loss into radial (norm-growth) and
  tangential (alignment) components, showing Adam decouples them relative to
  SGD (faster radial rate, slower tangential rate) while preserving the
  universal $D^{-1/3}$ optimal data scaling envelope.
- Heo, Chun, Oh, Han, Yun, Kim, Uh, Ha (ICLR 2021), *AdamP: Slowing Down the
  Slowdown for Momentum Optimizers on Scale-invariant Weights* (arXiv:2006.08217).
  Projects out radial updates on BatchNorm-scale-invariant weights (where the
  radial loss gradient is zero — unlike the classification head where scaling
  changes probabilities and loss).
- Wan, Zhu, Zhang, Sun (NeurIPS 2021), *Spherical Motion Dynamics: Learning
  Dynamics of Normalized Neural Network using SGD and Weight Decay*. Models
  the equilibrium between weight decay and diffusive norm growth on
  scale-invariant layers.

Position — **handle with the most care; a reviewer will check**. Their theorem is
the special case of our decomposition: linear model, separable data, gradient
descent — there, "radial component persists, tangential decays" is proved. We do
not claim novelty over the theorem. The claims that go beyond it: (i) the
decomposition as a *measurement instrument* for nonlinear networks and arbitrary
optimizers; (ii) the causal intervention (E2) — their analysis has no intervention;
(iii) optimizer asymmetry (E3) — their result is GD-specific, and Adam's implicit
bias is known to differ (Wang et al., on Adam's bias, can be cited if needed); (iv)
the unification with calibration/OOD/metric-learning fixes (E4). E1's empirics must
*reproduce* their rate (drift on log-t axis) — agreement with the theorem is
presented as validation of the instrument, not as a finding.

## 4. Metric learning / face recognition

- Ranjan, Castillo, Chellappa (2017), *L2-constrained Softmax Loss*; Wang et al.
  (2017), *NormFace*; Wang et al. (2018), *CosFace*; Deng et al. (2019), *ArcFace*.
  Observed: softmax losses let feature and weight norms grow, inflating
  confidence without improving angular separation; verification quality lives in
  the angles. Fixed: normalize features and/or classifier weights to a sphere and
  operate at a fixed scale s — removing exactly the radial DOF, per-row (weight
  normalization) and globally (fixed s).

Position: this community engineered both of our E2 arms (per-row unit norm = their
weight normalization; fixed global temperature = their scale s) a decade ago,
justified geometrically. The implicit-EM reading explains *why* the sphere is the
right manifold: it is the constraint surface that removes the volume DOF the LSE
objective fails to price.

## 5. Predecessor series (same framework)

- arXiv:2410.19352 — linear+Abs layers compute Mahalanobis distance.
- arXiv:2411.17932 — perturbation evidence for distance-metric representations.
- arXiv:2502.02103 — distance vs intensity representations; OffsetL2; precedent
  for bias-free final layers.
- arXiv:2512.24780 — GD on LSE is implicit EM; the gradient–responsibility
  identity ∂L/∂d_j = −r_j this paper starts from.
- arXiv:2601.06478 — decoder-free SAE; LSE collapses without volume control;
  InfoMax as neural log-determinant; the Adam-vs-SGD loss-gap anomaly E2 must
  explain.

Position: this paper supplies the volume term's *scale* component. InfoMax (2601)
controls the activation distribution (variance, decorrelation) but leaves the
overall scale of the distance metric open; error juicing is what flows through
that opening.

## Citation hygiene

- Quote "inherently induces weight magnification" only with page reference to
  Mukhoti et al. (2020) — verify exact wording against the published version
  before the draft freezes.
- Verify the Guo et al. weight-decay observation wording (their §, "the network
  becomes miscalibrated as weight decay decreases") before quoting.
- Wei et al. 2022 figure showing ‖z‖ growth after accuracy saturation: cite the
  specific figure number in the draft.
