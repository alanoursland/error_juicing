# LSE Volume Control: Error Juicing in Log-Sum-Exp Objectives

Draft sections, restructured into a continuous supervised arc (Sections 3–6)
followed by the unsupervised sparse-autoencoder case study and constructive
post-training scaling sweeps (Section 7). All figures regenerate from committed
metrics via `src/fig_*.py`.

Title: *Error Juicing: A Radial/Tangential Decomposition of Scale Dynamics in
Log-Sum-Exp Objectives.*

## Sections

1. [Introduction](01_introduction.md)
2. [Geometry and Measurement of Output Scaling](02_theory.md)
3. [Measuring Radial Motion in Minibatch Training](03_e1_decomposition.md)
4. [Optimizer Transport Accounting: SGD, Adam, and AdamW](04_e3_optimizers.md)
5. [Norm Constraints, Upstream Leakage, and Under-Confidence](05_e2_intervention.md)
6. [Calibration Regularizers on CIFAR-10 ResNet-18](06_e4_fixes.md)
7. [Beyond Cross-Entropy: Sparse Autoencoder Accounting and Constructive Sweeps](07_e2b_sae.md)
8. [Related Work](08_related_work.md)
9. [Limitations and Open Questions](09_limitations.md)
10. [Conclusion](10_conclusion.md)

## Figure inventory

| Fig | File | Section |
|-----|------|---------|
| 1 | fig_e1_thesis.{png,pdf} | Section 3 (MNIST MLP, SGD) |
| 1s | fig_e1_estimators.{png,pdf} | Supplement (per-seed E1 estimators) |
| 2 | fig_e3_optimizer.{png,pdf} | Section 4 (SGD, Adam, AdamW transport) |
| 3 | fig_e2_intervention.{png,pdf} | Section 5 (Norm constraints & leakage) |
| 4 | fig_e4_fixes.{png,pdf} | Section 6 (CIFAR-10 fix taxonomy) |
| 5 | fig_e4_corrected.{png,pdf} | Section 6 (Held-out post-hoc $T^*_{\mathrm{dep}}$) |
| 6 | fig_e2b_sae.{png,pdf} | Section 7 (Sparse autoencoder accounting) |
| 7 | fig_manual_juicing.{png,pdf} | Section 7.3 (Post-training $\alpha$-sweeps) |
