# Appendix

## A. Pre-registered predictions and outcomes

Before running each experiment, we registered twelve falsifiable predictions with explicit metrics and falsification criteria in the companion repository's pre-registration log. Original prediction texts were never edited; three dated amendments (A1–A3) added diagnostic measurements when initial runs exposed missing observables or metric defects. Table A1 summarizes all twelve predictions and their final verdicts.

| ID | Section | Registered prediction | Verdict | Summary of outcome |
|---|---|---|---|---|
| P1 | Sec. 3 | $\|W\|_F$ grows without plateauing ($> 1\%$ final-quarter growth) | Pass | $\|W\|_F: 1.83 \to 11.60$ ($3.05 \pm 0.01\%$ final-quarter growth; post-sep linear in $\log t$, $R^2 = 0.9977$). |
| P2 | Sec. 3 | $\rho_{\mathrm{global}}$ inflects sharply upward at zero training error | Fail | $\rho_{\mathrm{disp}}$ rises smoothly from epoch 0 ($0.31 \to 0.68$ by epoch 10) because accuracy exceeds $95\%$ in epoch 1. |
| P3 | Sec. 3 | Windowed direction drift $\|\hat{W}(t) - \hat{W}(t-k)\|_F$ decays toward zero | Pass | Drift falls $0.55 \to 0.0005$ (late log-log slopes $-0.98, -0.98, -1.05$). |
| P4 | Sec. 3 | Mean final-quarter $\rho_{\mathrm{global}} > 0.5$ | Split | Passes on $\rho_{\mathrm{disp}} = 0.846$; fails on $\rho_{\mathrm{full}} = 0.321$ and $\rho_{\mathrm{step}} = 0.00156$. |
| P5 | Sec. 3 | $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ everywhere with nonzero gap | Pass | Zero violations in $\sim 210{,}000$ checks; small gap ($0.0057$ disp., $0.0313$ full). |
| P6 | Sec. 5 | Head constraints yield loss plateau, unchanged acc, $\ge 30\%$ ECE drop | Split | Passes for SGD (loss $0.013$, acc $98.24\%$, ECE $-63\%\text{–}64\%$); fails for head-only Adam (loss $0.0001$, hidden norm $75\text{–}76$); full arm lowers acc ($0.3\%\text{–}0.9\%$) and under-calibrates ($T^*_{\mathrm{val}} = 0.75\text{–}0.77$). |
| P7 | Sec. 5 / 7 | Constraint shrinks Adam-versus-SGD loss gap below $25\%$ of baseline | N/A (Sec. 5); Pass (Sec. 7) | On supervised MNIST, baseline SGD already beat baseline Adam; on the SAE (Sec. 7), retuned constrained SGD shrinks the gap to $8.9\%$ ($220.8 \to 19.6$), and frozen norm-matching cuts it to $5.7\%\text{–}14.7\%$. |
| P8 | Sec. 5 | Exploratory: global versus per-row head constraint | Global | Global and per-row arms agree within seed variance across every metric and both optimizers. |
| P9 | Sec. 4 | Post-separation $\rho_{\mathrm{step}}(\mathrm{Adam}) > 1.5\times \rho_{\mathrm{step}}(\mathrm{SGD})$ | Split | Passes on $\rho_{\mathrm{step}}$ ($4.6\times\text{–}17\times$ higher for Adam); fails on $\rho_{\mathrm{disp}}$ (SGD stays highest across all tested LRs). |
| P10 | Sec. 6 | Final CIFAR-10 ECE correlates with legacy unsigned $R$ (Spearman $\ge 0.8$) | Fail | Spearman $+0.31$: legacy $R$ was unsigned (counting norm shrinkage positively) and miscalibration is two-sided (label smoothing is under-confident). |
| P11 | Sec. 6 | LogitNorm/WD suppress $R$ most; joint temperature is an outlier | Fail | Unsigned $R$ misclassified WD ($55.4\%$ shrinking) and LogitNorm without WD ($R = 48{,}452$); joint temperature closely tracked baseline ($T^*_{\mathrm{dep}} = 3.34$ vs. $3.53$). |
| P12 | Sec. 7 | SAE anomaly reproduces; high $\rho_{\mathrm{disp}}$; constraint closes gap at unchanged probe acc | Pass (after LR retune & probe fix) | Baseline Adam reaches $-998.2$, $\rho_{\mathrm{disp}} > 0.94$ for both; retuned constrained SGD closes gap to $8.9\%$; standardized or L-BFGS probing matches accuracy within $0.3\%$. |

*Table A1.* Summary of pre-registered predictions P1–P12 and outcomes.

### Amendment summary

- *A1 (after the first E1 run):* Added epoch-end full-batch gradient $\rho_{\mathrm{full}}$ and epoch-displacement $\rho_{\mathrm{disp}}$ logging alongside per-step $\rho_{\mathrm{step}}$ after observing $\rho_{\mathrm{step}} \approx 0.0016$ during sustained norm growth.
- *A2 (after the first E2 head-only grid):* Added the two-layer full-network constraint arm after head-constrained Adam drove training loss to $0.0001$.
- *A3 (technical audit):* Corrected post-hoc temperature fitting in Section 6 to operate on deployed logits $z_{\mathrm{dep}}$ with a deterministic 5k/5k split; replaced the unsigned logit radial step with signed class-centered displacement; added hidden-layer norm and signed calibration logging to Section 5; added exact step/epoch linear drift, quadratic energy, shift-null, and centered-head ($W_c$) logging plus separated Adam lr $10^{-4}$ to Section 4; added direct ReLU sparsity logging, exact endpoint norm-matching, and the $2 \times 2$ probe ablation to Section 7.

## B. Per-seed E1 trajectories, full batch-averaging grid, and unit tests

Figure A1 shows the per-seed E1 trajectories underlying Figure 1A. Table A2 lists all ten $m$-values from the frozen-checkpoint batch-averaging and moving-trajectory experiment of Section 3.

![Figure A1: per-seed E1 radial measures](fig_e1_estimators.png)

*Figure A1.* Per-seed radial share trajectories ($\rho_{\mathrm{disp}}$, $\rho_{\mathrm{full}}$, and smoothed per-step $\rho_{\mathrm{step}}$) across seeds $\{0, 1, 2\}$ on the MNIST MLP under plain SGD (150 epochs); vertical dashed lines mark zero training error (epochs 31, 34, and 37).

| $m$ (batches or steps) | Frozen avg (raw) | Frozen avg ($W_c$) | Moving trajectory (raw) | Moving trajectory ($W_c$) |
|---:|---:|---:|---:|---:|
| $1$ | $0.00159 \pm 0.00004$ | $0.00159 \pm 0.00004$ | $0.00151 \pm 0.00019$ | $0.00151 \pm 0.00019$ |
| $2$ | $0.00285 \pm 0.00008$ | $0.00286 \pm 0.00008$ | $0.00258 \pm 0.00034$ | $0.00258 \pm 0.00034$ |
| $4$ | $0.00530 \pm 0.00014$ | $0.00532 \pm 0.00014$ | $0.00541 \pm 0.00042$ | $0.00542 \pm 0.00042$ |
| $8$ | $0.01010 \pm 0.00021$ | $0.01012 \pm 0.00021$ | $0.00935 \pm 0.00031$ | $0.00937 \pm 0.00031$ |
| $16$ | $0.01951 \pm 0.00055$ | $0.01956 \pm 0.00056$ | $0.01783 \pm 0.00064$ | $0.01787 \pm 0.00064$ |
| $32$ | $0.03832 \pm 0.00090$ | $0.03841 \pm 0.00091$ | $0.04234 \pm 0.00218$ | $0.04244 \pm 0.00219$ |
| $64$ | $0.07397 \pm 0.00285$ | $0.07414 \pm 0.00285$ | $0.10060 \pm 0.00351$ | $0.10084 \pm 0.00351$ |
| $128$ | $0.14237 \pm 0.01145$ | $0.14271 \pm 0.01146$ | $0.20402 \pm 0.01079$ | $0.20451 \pm 0.01086$ |
| $256$ | $0.26362 \pm 0.04366$ | $0.26424 \pm 0.04372$ | $0.49373 \pm 0.01630$ | $0.49491 \pm 0.01633$ |
| $468$ | $0.38020 \pm 0.08470$ | $0.38108 \pm 0.08483$ | $0.84037 \pm 0.02016$ | $0.84238 \pm 0.02034$ |

*Table A2.* Frozen-checkpoint $m$-batch gradient averaging (epoch 149, 20 random permutations per seed) versus moving-trajectory SGD displacement $W_m - W_0$ (epochs 140–149), 3-seed mean $\pm$ std.

All geometric routines were verified in double precision (tolerance $10^{-10}$) across eight unit-test suites: orthogonality of radial and tangential projections, Pythagorean norm conservation, $\rho_{\mathrm{row}} \ge \rho_{\mathrm{global}}$ nesting, scale invariance under $W \to \alpha W$, Euler's identity $\langle \nabla_W L, W\rangle_F = \sum_k p_k z_k - z_y$, exact squared-norm transport $\|W + \Delta W\|_F^2 - \|W\|_F^2 = 2\langle W, \Delta W\rangle_F + \|\Delta W\|_F^2$, row-centering shift-null orthogonality, and signed class-centered logit radial displacement.

## C. Full row-centered head-weight transport table (Section 4)

Table A3 reports every transport quantity from Section 4 recomputed on the row-centered head $W_c = W - \mathbf{1}\bar{w}^\top$ and centered updates $\Delta W_c$ (3-seed means over epochs 60–79).

| Optimizer | lr | $\rho_{\mathrm{disp}}(W_c)$ | $\rho_{\mathrm{step}}(W_c)$ | $\Delta\|W_c\|_F^2$/ep | Adv (step, $W_c$) | Quad (step, $W_c$) | Adv (ep, $W_c$) | Quad (ep, $W_c$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGD | $0.05$ | $0.785$ | $0.00127$ | $+0.473$ | $+0.471$ | $+0.002$ | $+0.472$ | $+0.001$ |
| SGD | $0.1$ | $0.832$ | $0.00154$ | $+0.413$ | $+0.413$ | $+0.001$ | $+0.413$ | $+0.000$ |
| Adam | $10^{-4}$ | $0.761$ | $0.02582$ | $+0.981$ | $+0.981$ | $+0.000$ | $+0.976$ | $+0.005$ |
| Adam | $3 \times 10^{-4}$ | $0.353$ | $0.01579$ | $+0.507$ | $+0.504$ | $+0.003$ | $+0.492$ | $+0.016$ |
| Adam | $10^{-3}$ | $0.141$ | $0.00674$ | $+0.360$ | $+0.349$ | $+0.011$ | $+0.286$ | $+0.074$ |
| AdamW | $10^{-4}$ | $0.748$ | $0.02352$ | $+0.938$ | $+0.938$ | $+0.000$ | $+0.933$ | $+0.005$ |
| AdamW | $3 \times 10^{-4}$ | $0.193$ | $0.00604$ | $+0.418$ | $+0.415$ | $+0.003$ | $+0.402$ | $+0.016$ |
| AdamW | $10^{-3}$ | $0.096$ | $0.02195$ | $+0.226$ | $+0.194$ | $+0.032$ | $-0.027$ | $+0.252$ |

*Table A3.* Final-quarter head-weight transport recomputed on row-centered weights $W_c = W - \mathbf{1}\bar{w}^\top$ (3-seed means).

## D. SAE $2 \times 2$ linear-probe ablation and constrained-SGD learning-rate sweep

Table A4 presents the full $2 \times 2$ linear-probe factorial ablation from Section 7.2, crossing feature standardization (raw versus z-score standardized using training-set mean and standard deviation) against probe optimizer (20 unshuffled epochs of Adam at lr $10^{-2}$, batch size $1024$, versus zero-initialized L-BFGS with strong Wolfe line search, up to 200 iterations and $L_2 = 10^{-4}$).

| SAE arm | Raw + 20-ep Adam | Standardized + 20-ep Adam | Raw + L-BFGS | Standardized + L-BFGS |
|---|---:|---:|---:|---:|
| Baseline SGD (lr $0.01$) | $0.9214 \pm 0.0023$ | $0.9366 \pm 0.0019$ | $0.9365 \pm 0.0017$ | $0.9366 \pm 0.0022$ |
| Baseline Adam (lr $10^{-3}$) | $0.8937 \pm 0.0015$ | $0.9326 \pm 0.0025$ | $0.9334 \pm 0.0027$ | $0.9339 \pm 0.0027$ |
| Constrained SGD (lr $0.003$) | $0.9322 \pm 0.0011$ | $0.9332 \pm 0.0004$ | $0.9331 \pm 0.0011$ | $0.9339 \pm 0.0012$ |
| Constrained Adam (lr $10^{-3}$) | $0.9345 \pm 0.0009$ | $0.9355 \pm 0.0015$ | $0.9352 \pm 0.0010$ | $0.9363 \pm 0.0013$ |

*Table A4.* $2 \times 2$ linear-probe test accuracy ablation on frozen SAE activations (3-seed mean $\pm$ std).

Table A5 gives the constrained-SGD learning-rate sweep (100 epochs, seeds $\{1, 2, 3\}$) demonstrating why transferring SGD's unconstrained learning rate ($0.01$) onto the norm-$4.6$ sphere stalls optimization.

| Constrained SGD lr | Final loss | Std L-BFGS probe | Raw Adam probe |
|---:|---:|---:|---:|
| $0.003$ | $-285.7 \pm 26.3$ | $0.9369 \pm 0.002$ | $0.9355$ |
| $0.01$ (transferred) | $+85.1 \pm 150.7$ | $0.8477 \pm 0.065$ | $0.8459$ |
| $0.03$ | $+216.7 \pm 48.0$ | $0.7536 \pm 0.073$ | $0.7530$ |
| $0.1$ | $+191.0 \pm 20.4$ | $0.7974 \pm 0.018$ | $0.7974$ |

*Table A5.* Constrained-SGD learning-rate sweep on the norm-$4.6$ sphere (3-seed mean $\pm$ std; compare constrained Adam at $-305.3 \pm 0.3$).
