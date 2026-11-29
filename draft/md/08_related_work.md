# 8. Related work

Four lines of ML research have repeatedly confronted the same degree of freedom
— post-separation norm and logit-scale growth that sharpens confidence without
improving hard predictions — each treating the symptom locally with its own
terminology and fixes: calibration (Guo et al., 2017; Mukhoti et al., 2020; Bai
et al., 2021), out-of-distribution detection (Wei et al., 2022), implicit-bias
theory (Soudry et al., 2018; Ji and Telgarsky, 2019; Lyu and Li, 2020; Poggio
et al., 2020), and hyperspherical metric learning (Ranjan et al., 2017; Wang et
al., 2017, 2018; Deng et al., 2019). Several of these works cite adjacent
neighbors (Mukhoti et al. build directly on Guo et al.; Wei et al. engage the
calibration literature; Bai et al. bridge geometry and calibration), yet none
provides a parameter-space radial/tangential measurement instrument with an
estimator hierarchy, causal whole-network vs. head-only interventions, and
direct measurement of optimizer transport channels across objectives.

**Calibration and geometric sensitivity.** Guo et al. (2017) documented NLL
overfitting after accuracy saturates, linked miscalibration to decreasing
weight decay, and introduced post-hoc temperature scaling — adjusting the exact
one-dimensional global scale isolated by $\rho_{\mathrm{global}}$. Mukhoti et
al. (2020) observed that cross-entropy induces weight magnification and showed
that focal loss damps it. Closest to our geometric framing, **Bai et al.
(2021)** (*A Geometric Perspective towards Neural Calibration via Sensitivity
Decomposition*) decomposed softmax behavior into norm and angular components
and linked norm growth to miscalibration. Our paper complements Bai et al. in
four ways: we work in parameter space at the exact generator of logit scaling,
establish the per-step / full-batch / epoch-displacement estimator hierarchy,
test causal norm constraints (exposing single-layer leakage and two-sided
over-suppression), and quantify how different optimizers and regularizers move
along the radial axis.

**Out-of-distribution detection.** Wei et al. (2022) observed that logit norms
grow throughout training after accuracy saturates, degrading softmax OOD
scores, and introduced LogitNorm, which optimizes cross-entropy on
$z / (\tau \|z\|)$. Our E4 results sharpen this mechanism: because LogitNorm's
loss is strictly 0-homogeneous in $z$, it prices scale inside the training loss
while leaving the raw deployed norm completely unpriced — causing extreme norm
instability when run without weight decay, and explaining why published
LogitNorm recipes rely on weight decay to pin the deployed logit scale.

**Implicit bias theory.** Soudry et al. (2018) proved that for linear
classifiers on separable data under exponential-tail losses, gradient descent's
norm diverges like $\log t$ while its direction converges to the max-margin
solution at rate $O(1/\log t)$. Ji and Telgarsky (2019) refined these rates;
Lyu and Li (2020) and Poggio et al. (2020) extended norm divergence and
margin-direction convergence to deep homogeneous networks. The linear separable
theorem is the exact analytic special case of our decomposition: radial
component persists while tangential direction refines logarithmically. E1
validates our instrument against that regime; E2–E4 extend empirically to
nonlinear features, causal interventions, adaptive optimizers, and calibration
regularizers where GD margin theorems do not apply.

**Optimizer-side radial projection and spherical dynamics.** **Heo et al.
(2021)** (*AdamP*) observed that momentum optimizers induce excessive norm
growth on scale-invariant (BatchNorm) weights and projected out the radial
component of parameter updates; **Wan et al. (2021)** (*Spherical Motion
Dynamics*) modeled the equilibrium between weight decay and diffusive norm
growth on scale-invariant layers. Our work sits at the complementary boundary:
on BatchNorm-scale-invariant layers the radial loss gradient is identically
zero, so norm growth is purely diffusive (Pythagorean); on the softmax head,
post-separation cross-entropy creates a *nonzero radial descent gradient*,
yielding a competition between gradient-driven advection and step-energy
diffusion that depends on both optimizer and objective (Section 6).

**Metric learning.** L2-constrained softmax (Ranjan et al., 2017), NormFace
(Wang et al., 2017), CosFace (Wang et al., 2018), and ArcFace (Deng et al.,
2019) normalize weights and features onto hyperspheres with a fixed scale
factor $s$, recognizing that angular separation governs verification while
softmax rewards norm growth. Those methods engineered both the per-row unit
norm and fixed global scale of our E2 interventions for representation quality;
we connect them to calibration and show that constraining only the head fails
under Adam when upstream homogeneous layers remain free.

**Predecessor framework.** Earlier papers in this series developed distance
interpretations of neural activations (arXiv:2410.19352; 2411.17932;
2502.02103), derived the gradient–responsibility identity reading gradient
descent on LSE as implicit EM (arXiv:2512.24780), and introduced a
decoder-free sparse autoencoder regularized with variance and decorrelation
terms (arXiv:2601.06478). Section 5 resolves the Adam-vs-SGD loss anomaly
reported in arXiv:2601.06478 directly in closed form.
