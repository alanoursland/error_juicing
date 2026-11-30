# Measuring and Accounting for Output-Scale Dynamics in Stochastic Training

Complete Markdown draft, organized as a continuous supervised arc (Sections 3–6)
followed by the unsupervised sparse-autoencoder case study and frozen-model
rescaling sweeps (Section 7), with supplementary appendix and verified BibTeX.
All figures regenerate from committed metrics via `src/fig_*.py`.

Title: *Measuring and Accounting for Output-Scale Dynamics in Stochastic
Training.*

## Sections

- [Abstract](00_abstract.md)
1. [Introduction](01_introduction.md)
2. [Geometry and Measurement of Output Scaling](02_theory.md)
3. [Measuring Radial Motion in Minibatch Training](03_e1_decomposition.md)
4. [Optimizer Transport Accounting: SGD, Adam, and AdamW](04_e3_optimizers.md)
5. [Norm Constraints, Upstream Leakage, and Under-Confidence](05_e2_intervention.md)
6. [Calibration Regularizers on CIFAR-10 ResNet-18](06_e4_fixes.md)
7. [Beyond Cross-Entropy: Sparse Autoencoder Accounting and Rescaling Frozen Models](07_e2b_sae.md)
8. [Related Work](08_related_work.md)
9. [Limitations and Open Questions](09_limitations.md)
10. [Conclusion](10_conclusion.md)
- [Appendix](11_appendix.md)
- [References](12_references.md) ([BibTeX](refs.bib))

## Figure inventory

| Fig | File | Section |
|-----|------|---------|
| 1 | fig_e1_thesis.{png,pdf} | Section 3 (MNIST MLP: timescales, batch curve, drift) |
| 2 | fig_e3_optimizer.{png,pdf} | Section 4 (SGD, Adam, AdamW transport) |
| 3 | fig_e2_intervention.{png,pdf} | Section 5 (Norm constraints & leakage) |
| 4 | fig_e4_fixes.{png,pdf} | Section 6 (CIFAR-10 fix taxonomy) |
| 5 | fig_e4_corrected.{png,pdf} | Section 6 (Held-out post-hoc $T^*_{\mathrm{dep}}$) |
| 6 | fig_e2b_sae.{png,pdf} | Section 7 (Sparse autoencoder accounting) |
| 7 | fig_manual_juicing.{png,pdf} | Section 7.3 (Rescaling frozen models) |
| A1 | fig_e1_estimators.{png,pdf} | Appendix B (per-seed E1 radial curves) |
