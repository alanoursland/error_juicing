# 8. Related Work

The pathology studied in this paper, post-separation norm and logit-scale growth that sharpens confidence without improving hard predictions, has appeared repeatedly across four research communities. Although several papers connect adjacent communities, each area has largely developed its own terminology and remedies. Here we situate our decomposition, interventions, and optimizer measurements relative to each line of work.

### Calibration and geometric sensitivity

Guo et al. (2017) demonstrated that modern deep neural networks are systematically overconfident, observed that negative log-likelihood continues to worsen after accuracy saturates, linked miscalibration to reduced weight decay, and introduced post-hoc temperature scaling. Mukhoti et al. (2020) noted that cross-entropy induces weight magnification and showed that focal loss damps this growth. Closest to our geometric perspective, Bai et al. (2021) decomposed softmax sensitivity into norm and angular components and connected norm growth to miscalibration. Our work complements these studies in four ways: we isolate the exact parameter-space generator of logit scaling at the linear head, characterize the per-step, full-batch, and epoch-displacement estimator hierarchy, test causal norm constraints (revealing upstream layer leakage under Adam and signed under-confidence under full-network constraints), and separate scale error from shape residuals across six regularizers on held-out calibration splits.

### Out-of-distribution detection

Wei et al. (2022) observed that logit norms continue growing long after training accuracy saturates, degrading softmax-based out-of-distribution scores, and introduced LogitNorm to optimize cross-entropy on normalized logits $z / (\tau \|z\|_2)$. Our Experiment 4 results clarify how LogitNorm interacts with weight decay: because LogitNorm's loss is strictly 0-homogeneous in $z$, its gradient is orthogonal to $z$, leaving the raw deployed norm unconstrained when weight decay is turned off. Published LogitNorm recipes rely on standard weight decay to stabilize the deployed scale.

### Implicit bias of gradient descent

Soudry et al. (2018) proved that for linear classifiers trained by gradient descent on linearly separable data with exponential-tail losses, the parameter norm diverges as $O(\log t)$ while the normalized direction converges to the maximum-margin separator at rate $O(1/\log t)$. Ji and Telgarsky (2019) refined these convergence rates, and Lyu and Li (2020) and Poggio et al. (2020) extended norm divergence and margin-direction convergence to deep homogeneous neural networks. That linear-separable theorem is the analytic special case of our radial/tangential decomposition: asymptotically, radial growth persists while tangential direction refines logarithmically. Experiment 1 confirms that our empirical instrument reproduces this regime on a nonlinear MLP, while Experiments 2 through 4 study causal interventions, adaptive optimizers, and calibration regularizers beyond gradient-descent margin theorems.

### Optimizer-side radial projection and spherical dynamics

Heo et al. (2021) introduced AdamP after observing that momentum optimizers cause excessive norm growth on BatchNorm-scale-invariant weights, and projected out the radial component of parameter updates. Wan et al. (2021) modeled the spherical-motion equilibrium between weight decay and diffusive norm growth on scale-invariant layers. Our softmax-head analysis sits at the complementary boundary: on BatchNorm-scale-invariant layers the radial loss gradient is identically zero, so norm growth is purely diffusive (Pythagorean); on the classification head, post-separation cross-entropy creates a nonzero outward radial gradient, producing a competition between advection and diffusion that depends on the optimizer, learning rate, and weight decay (Section 6).

### Hyperspherical metric learning

In face verification and metric learning, L2-constrained softmax (Ranjan et al., 2017), NormFace (Wang et al., 2017), CosFace (Wang et al., 2018), and ArcFace (Deng et al., 2019) normalize classifier weights and features onto hyperspheres with a fixed temperature scale $s$, recognizing that verification depends on angular separation rather than norm growth. Those methods implemented both the per-row unit norm and fixed global scale of our Experiment 2 interventions for representation quality. Our results connect those architectural constraints directly to probability calibration and show why constraining only the head fails under Adam when upstream homogeneous layers remain free.

### Predecessor implicit-EM series

Earlier papers in this line of work developed distance-metric interpretations of neural activations (Oursland, 2024a, 2024b, 2025a), derived the gradient-responsibility identity reading gradient descent on log-sum-exp losses as implicit EM (Oursland, 2025b), and introduced the decoder-free sparse autoencoder studied in Section 5 (Oursland, 2026). Section 5 resolves the Adam-versus-SGD loss anomaly reported in Oursland (2026) directly in closed form.
