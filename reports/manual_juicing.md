# Constructive test — post-training manual juicing ($\alpha$-sweep)

Date: 2026-11-28. Script: `src/manual_juicing.py`; metrics:
`results/manual_juicing.json`; figure: `src/fig_manual_juicing.py`
(`reports/fig_manual_juicing.{png,pdf}`).

## Setup

After training finishes and all weights are frozen (zero additional gradient
steps), sweep a single scalar multiplier $\alpha$:
- **E2 MNIST MLP** (3 seeds of `baseline/sgd` [separated, 0.000% train err] and
  `global/sgd` [constrained, 0.12% train err]): $W \to \alpha W$,
  $\alpha \in [0.1, 20]$.
- **E2b MNIST SAE** (3 seeds of `constrained/adam` and `constrained/sgd lr=0.003`):
  $(W, b) \to \alpha (W, b)$, $\alpha \in [0.5, 1000]$.
- **E4 CIFAR-10 ResNet-18** (loaded directly from saved checkpoints
  `results/e4/e4_*_seed*.ckpt`, 3 seeds each of `baseline`, `weight_decay`,
  `focal`, `label_smoothing`): $z \to \alpha z$, $\alpha \in [0.08, 12]$.

## Results (3-seed means)

| testbed / arm | train loss ($\alpha \approx 1$) | train loss (large $\alpha$) | test acc span | min test ECE (at $\alpha^*$) |
|---|---:|---:|---:|---|
| E2 `baseline/sgd` (err = 0.000%) | 0.00087 | **0.00e+00** ($\alpha \ge 11.3$) | `0.0e+00` | 0.0044 ($\alpha^* = 0.66$) |
| E2 `global/sgd` (err = 0.121%) | 0.01389 | 0.00412 min ($\alpha = 2.49$) $\to$ 0.0187 ($\alpha = 20$) | `0.0e+00` | 0.0038 ($\alpha^* = 0.97$) |
| E2b `constrained/adam` | −284.4 | **−1071.4** ($\alpha = 1000$; beats baseline Adam −998.2) | `1.0e-04` (probe) | — |
| E2b `constrained/sgd (0.003)` | −267.7 | **−1027.0** ($\alpha = 1000$; beats baseline Adam −998.2) | `1.0e-04` (probe) | — |
| E4 `baseline` | 0.00020 | 0.00046 ($\alpha = 12$) | `0.0e+00` | 0.0065 ($\alpha^* = 0.28$) |
| E4 `weight_decay` | 0.00127 | **3.22e−05** ($\alpha = 12$) | `0.0e+00` | 0.0088 ($\alpha^* = 0.69$) |
| E4 `focal` | 0.01759 | 0.00060 ($\alpha = 12$) | `0.0e+00` | 0.0096 ($\alpha^* = 0.69$) |
| E4 `label_smoothing` | 0.10480 | **8.90e−06** ($\alpha = 12$) | `0.0e+00` | 0.0289 ($\alpha^* = 1.40$) |

## Key takeaways

1. **Post-training scalar multiplication reproduces — and beats — the entire
   juicing loss drop with zero training.** Separated `E2 baseline/sgd` plunges
   to exact float32 underflow (`0.00e+00`), `E4 weight_decay` drops to
   `3.22e-05` (`0.000000` on seed 0), and frozen constrained E2b models
   (`constrained/adam` and `constrained/sgd`) beat unconstrained baseline
   Adam's `-998.2` loss (`-1071.4` and `-1027.0`) at $\alpha = 1000$.
2. **Hard accuracy and standardized linear-probe accuracy are strictly
   invariant** (`0.0e+00` across all 29 $\alpha$ values on every classifier;
   `1.0e-04` numerical tolerance across a $1000\times$ sweep on the SAE).
3. **Pre- vs. post-separation regime verified constructively:** `E2 global/sgd`
   (0.12% remaining train error) drops to a finite optimal scale ($\alpha = 2.49$)
   and then rebounds, directly illustrating §2.2's sign condition alongside
   separated `E2 baseline/sgd`.
4. **E4's two-sided U-curve and shape floor appear directly on one axis:**
   every arm sweeps out a U-curve in test ECE; `weight_decay` and `focal` sit
   near their troughs, `baseline` sits on the overconfident right wall, and
   `label_smoothing` sits on the under-confident left wall ($\alpha^* = 1.40 > 1$)
   with an elevated floor (`0.0289` vs. `0.0065–0.0096`).
