# 5. Experiment 2b: Closed-Form Scale Accounting in a Sparse Autoencoder

Oursland (2026) trained a decoder-free sparse autoencoder on raw $[0, 1]$ MNIST pixels using a single Linear($784 \to 64$)+ReLU encoder (with bias) and a combined log-sum-exp, activation variance, and decorrelation objective, reporting that Adam descended to much lower loss than SGD indefinitely despite comparable feature quality. This section analyzes that objective under uniform scaling, tests a joint encoder norm constraint, and examines linear-probe sensitivity to activation scale.

## 5.1 Scaling analysis of the three loss terms

Let $a_i = \mathrm{ReLU}(W x_i + b) \in \mathbb{R}_{\ge 0}^{K}$ ($K = 64$) be the hidden activations on a minibatch of $B = 128$ examples. The loss is $\mathcal{L}(a) = \mathcal{L}_{\mathrm{LSE}}(a) + \mathcal{L}_{\mathrm{var}}(a) + \mathcal{L}_{\mathrm{tc}}(a)$, where
$$\mathcal{L}_{\mathrm{LSE}}(a) = -\sum_{i=1}^B \log \sum_{j=1}^K \exp(-a_{ij}), \qquad \mathcal{L}_{\mathrm{var}}(a) = -\sum_{j=1}^K \log(\mathrm{var}(a_j) + 10^{-6}),$$
and $\mathcal{L}_{\mathrm{tc}}(a)$ sums the squared off-diagonal entries of the feature correlation matrix.

By positive homogeneity of ReLU, scaling $(W, b) \to \alpha (W, b)$ ($\alpha > 0$) gives $a \to \alpha a$. Each term behaves differently:
1. *Decorrelation ($\mathcal{L}_{\mathrm{tc}}$):* scale-invariant (up to the $10^{-8}$ denominator stabilizer).
2. *Log-sum-exp ($\mathcal{L}_{\mathrm{LSE}}$):* differentiating with respect to $\alpha$ gives
$$\frac{\partial \mathcal{L}_{\mathrm{LSE}}(\alpha a)}{\partial \alpha} = +\sum_{i=1}^B \sum_{j=1}^K r_{ij} a_{ij} \ge 0, \qquad r_{ij} = \frac{\exp(-\alpha a_{ij})}{\sum_{l=1}^K \exp(-\alpha a_{il})}.$$
Because $a_{ij} \ge 0$, the LSE term *opposes* scale growth. When an example has at least one inactive ReLU unit ($\min_j a_{ij} = 0$), $-\log \sum_j \exp(-\alpha a_{ij})$ saturates as $\alpha \to \infty$ to $-\log(\#\text{inactive units}_i)$. Evaluating all 60,000 MNIST training images across every trained model verifies that $100.0\%$ of examples have at least one inactive unit (means of $47.0\text{–}48.7$ inactive out of $64$ in unconstrained runs and $23.5\text{–}31.4$ in constrained runs).
3. *Variance ($\mathcal{L}_{\mathrm{var}}$):* since $\mathrm{var}(\alpha a_j) = \alpha^2 \mathrm{var}(a_j)$, scaling produces an unbounded additive decrease of $-2K \log \alpha = -128 \log \alpha$ (once $\alpha^2 \mathrm{var}(a_j) \gg 10^{-6}$), because small variance is penalized without a matching upper bound.

Thus, unlike supervised cross-entropy where LSE itself creates the outward radial gradient, in this autoencoder the LSE term pulls inward (baseline Adam's LSE component is $-493$, higher than constrained Adam's $-508$) while the unbounded $-\log \mathrm{var}$ term supplies the persistent logarithmic outward pull.

![Figure 3: the SAE anomaly and its removal](fig_e2b_sae.png)

*Figure 3.* Decoder-free SAE on raw $[0, 1]$ MNIST pixels (100 epochs, seeds $\{1, 2, 3\}$). (A) Total loss for unconstrained baselines, constrained Adam (lr $10^{-3}$), constrained SGD at the transferred lr ($0.01$, stalled), and constrained SGD retuned to lr $0.003$. (B) Encoder norm $\|(W, b)\|_2$ trajectories. (C) Joint epoch-displacement $\rho_{\mathrm{disp}}$ for baselines. (D) Loss components for baseline Adam.

## 5.2 Empirical results, manifold learning rate, and linear-probe scaling

We train for 100 epochs on seeds $\{1, 2, 3\}$ (matching Oursland, 2026), projecting $\|(W, b)\|_2$ to its initialization value ($4.6$) after each step in the constrained arms. Downstream feature quality is evaluated with two linear probes on frozen activations: a *standardized probe* (z-score normalized using training-set mean and standard deviation, zero-initialized linear head, L-BFGS with strong Wolfe line search for up to 200 iterations and $L_2$ weight decay $10^{-4}$) and a *raw probe* (unnormalized activations trained for 20 unshuffled epochs with Adam, lr $10^{-2}$, batch size $1024$).

| Arm | Optimizer | Final loss | $\|(W, b)\|_2$ | $\rho_{\mathrm{disp}}$ | Inactive / 64 | Probe acc (std) | Probe acc (raw) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | SGD (lr $0.01$) | $-777.4 \pm 45.0$ | $335$ | $0.979$ | $48.7$ ($100\% \ge 1$) | $0.9367 \pm 0.001$ | $0.9198$ |
| Baseline | Adam (lr $10^{-3}$) | $-998.2 \pm 0.4$ | $1477$ | $0.944$ | $47.0$ ($100\% \ge 1$) | $0.9341 \pm 0.002$ | $0.8935$ |
| Constrained | SGD (lr $0.01$) | $+85.1 \pm 150.7$ | $4.6$ | $0.005$ | $52.7$ ($100\% \ge 1$) | $0.8477 \pm 0.065$ | $0.8459$ |
| Constrained | SGD (lr $0.003$) | $-285.7 \pm 26.3$ | $4.6$ | $0.008$ | $31.4$ ($100\% \ge 1$) | $0.9369 \pm 0.002$ | $0.9355$ |
| Constrained | Adam (lr $10^{-3}$) | $-305.3 \pm 0.3$ | $4.6$ | $0.020$ | $23.5$ ($100\% \ge 1$) | $0.9358 \pm 0.002$ | $0.9348$ |

*Table 4.* Sparse autoencoder outcomes (3-seed mean $\pm$ std).

Baseline Adam reaches $-998.2 \pm 0.4$ (matching $-999 \pm 1$ in Oursland, 2026) and baseline SGD reaches $-777.4 \pm 45.0$, with both optimizers showing high radial epoch displacement ($\rho_{\mathrm{disp}} = 0.944$ and $0.979$). Because the zero point of this multi-term loss is arbitrary, it is more meaningful to compare additive shifts than ratios of the raw loss value: for baseline Adam, the norm grows by $\alpha \approx 320$, yielding an analytic variance shift of $-2K \log(320) \approx -739$, which exceeds the entire $-693$ gap between baseline Adam ($-998$) and constrained Adam ($-305$). Adding $+2K\log(\|(W,b)\|_{\mathrm{end}}/\|(W,b)\|_{\mathrm{init}})$ back puts baseline Adam at $-259 \pm 1$ and baseline SGD at $-228 \pm 42$, with the remaining $\sim 45$ difference versus the constrained plateaus accounted for by shifts in the saturated LSE and decorrelation terms.

Under the joint norm constraint, both optimizers plateau by epoch 2 (Figure 3A). Transferring SGD's unconstrained learning rate ($0.01$) onto the fixed-norm sphere causes SGD to stall at $+85 \pm 151$ (and larger rates $0.03$ and $0.1$ worsen to $+217$ and $+191$ as large steps followed by projection inject angular noise). Retuning constrained SGD to learning rate $0.003$ yields a plateau of $-285.7 \pm 26.3$ against constrained Adam's $-305.3 \pm 0.3$, reducing the Adam-versus-SGD loss gap from $220.8$ to $19.6$ ($8.9\%$ of the baseline gap).

Comparing the last two columns of Table 4 shows the sensitivity of linear probes to feature scale. Although linear separability is invariant to scaling $a$ by $320$, the unnormalized 20-epoch Adam probe drops baseline Adam to $0.8935$ because large activations saturate its initial softmax. On the scale-invariant standardized L-BFGS probe, all four converged models agree within $0.3\%$ ($0.9341$ to $0.9369$). The optimizer loss gap in Oursland (2026) is therefore predominantly accounted for by the unbounded variance-scale term rather than a difference in learned representation quality.
