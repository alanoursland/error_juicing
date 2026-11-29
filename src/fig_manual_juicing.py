"""Regenerate the constructive manual-juicing figure from results/manual_juicing.json.

Outputs reports/fig_manual_juicing.{png,pdf}:
  panel A: E2 MNIST MLP (W -> alpha*W on frozen weights): train loss plunges
           arbitrarily toward 0 on separated baseline/sgd (rebounds on
           unseparated global/sgd), while test ECE traces a U-curve and test
           accuracy stays identically constant.
  panel B: E2b MNIST SAE ((W,b) -> alpha*(W,b) on frozen constrained models):
           total loss plunges past baseline SGD (-777) and baseline Adam (-998)
           with zero extra training while standardized probe accuracy is flat.
  panel C: E4 CIFAR-10 ResNet-18 (saved checkpoints, z -> alpha*z): every arm
           traces a test ECE U-curve (dots mark deployed alpha=1) with label
           smoothing's elevated 2x shape floor, at strictly constant accuracy.

Usage: python src/fig_manual_juicing.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

data = json.load(open("results/manual_juicing.json"))

fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15.5, 4.5))

# --- Panel A: E2 MNIST MLP ---
e2 = data["e2"]
alphas_e2 = np.array(e2["baseline"][0]["alpha"])
for arm, col, lbl in [("baseline", "C0", "separated (baseline/sgd)"),
                      ("global", "C1", "constrained (global/sgd, 0.12% err)")]:
    tl = np.array([r["train_loss"] for r in e2[arm]])
    axA.plot(alphas_e2, tl.mean(0), color=col, lw=1.8, label=f"train loss: {lbl}")
axA.axvline(1.0, color="gray", lw=0.8, ls=":")
axA.set_xscale("log")
axA.set_yscale("log")
axA.set_xlabel(r"post-training scale multiplier $\alpha$ ($W \to \alpha W$)")
axA.set_ylabel("train loss (log)", color="C0")
axA.set_title("A. E2 MLP: manual juicing drives loss → 0\n(separated) vs. finite min (0.12% err)")

axA2 = axA.twinx()
ece_g = np.array([r["test_ece"] for r in e2["global"]]).mean(0)
acc_g = np.array([r["test_acc"] for r in e2["global"]]).mean(0)
axA2.plot(alphas_e2, ece_g, color="C3", lw=1.5, ls="--", label="test ECE (global/sgd)")
axA2.set_ylabel("test ECE (dashed)", color="C3")
axA2.set_ylim(0, max(0.06, ece_g.max() * 1.15))

lines1, labels1 = axA.get_legend_handles_labels()
lines2, labels2 = axA2.get_legend_handles_labels()
axA.legend(lines1 + lines2, labels1 + labels2, fontsize=6.8, loc="lower left")

# --- Panel B: E2b MNIST SAE ---
e2b = data["e2b"]
alphas_sae = np.array(e2b["constrained_adam"][0]["alpha"])
for key, col, lbl in [("constrained_adam", "C1", "frozen constrained/adam"),
                      ("constrained_sgd", "C0", "frozen constrained/sgd (lr 0.003)")]:
    tot = np.array([r["total"] for r in e2b[key]])
    axB.plot(alphas_sae, tot.mean(0), color=col, lw=1.8, label=lbl)
    axB.fill_between(alphas_sae, tot.mean(0) - tot.std(0), tot.mean(0) + tot.std(0),
                     color=col, alpha=0.15, lw=0)
axB.axhline(-777.4, color="C0", lw=1.0, ls=":", label="baseline SGD final (-777)")
axB.axhline(-998.2, color="C1", lw=1.0, ls=":", label="baseline Adam final (-998)")
axB.set_xscale("log")
axB.set_xlabel(r"post-training scale multiplier $\alpha$ ($(W,b) \to \alpha(W,b)$)")
axB.set_ylabel("total SAE loss (per-batch sum)")
axB.set_title("B. E2b SAE: 1 scalar multiply beats\nbaseline Adam (-998) at flat probe acc")

axB2 = axB.twinx()
pa = np.array(e2b["constrained_adam"][0]["probe_alphas"])
ps_adam = np.array([r["probe_std"] for r in e2b["constrained_adam"]]).mean(0)
axB2.plot(pa, ps_adam, color="C2", marker="o", ms=4, lw=1.4, ls="--",
          label="std. linear probe acc")
axB2.set_ylabel("standardized probe acc", color="C2")
axB2.set_ylim(0.85, 0.98)

l1, lb1 = axB.get_legend_handles_labels()
l2, lb2 = axB2.get_legend_handles_labels()
axB.legend(l1 + l2, lb1 + lb2, fontsize=6.6, loc="lower left")

# --- Panel C: E4 CIFAR-10 ResNet-18 (all six arms) ---
e4 = data["e4"]
alphas_e4 = np.array(e4["baseline"][0]["alpha"])
idx_1 = int(np.argmin(np.abs(alphas_e4 - 1.0)))
arm_order = [
    ("weight_decay", "C0", "weight decay"),
    ("focal", "C1", "focal"),
    ("baseline", "C2", "baseline"),
    ("temperature", "C4", "temperature (deployed)"),
    ("logitnorm", "C5", "LogitNorm (no WD)"),
    ("label_smoothing", "C3", "label smoothing"),
]
for arm, col, lbl in arm_order:
    if arm not in e4:
        continue
    ec = np.array([r["test_ece"] for r in e4[arm]])
    axC.plot(alphas_e4, ec.mean(0), color=col, lw=1.6, label=lbl)
    axC.scatter([alphas_e4[idx_1]], [ec.mean(0)[idx_1]], color=col, s=42, zorder=5,
                edgecolor="k", lw=0.7)
axC.axvline(1.0, color="gray", lw=0.8, ls=":")
axC.set_xscale("log")
axC.set_xlabel(r"post-training scale multiplier $\alpha$ ($z_{\mathrm{dep}} \to \alpha z_{\mathrm{dep}}$)")
axC.set_ylabel("test ECE (CIFAR-10)")
axC.set_title("C. E4 ResNet-18 (all 6 arms): test ECE U-curves\n(dots = deployed α=1; test acc constant)")
axC.legend(fontsize=6.8, loc="upper right")

fig.tight_layout()
fig.savefig("reports/fig_manual_juicing.png", dpi=180)
fig.savefig("reports/fig_manual_juicing.pdf")
print("wrote reports/fig_manual_juicing.{png,pdf}")

# Console summary
print("\n=== Manual-juicing summary ===")
for arm in ["baseline", "global"]:
    tl = np.array([r["train_loss"] for r in e2[arm]]).mean(0)
    ac = np.array([r["test_acc"] for r in e2[arm]])
    ec = np.array([r["test_ece"] for r in e2[arm]]).mean(0)
    span = float(np.max(ac.max(1) - ac.min(1)))
    i1 = int(np.argmin(np.abs(alphas_e2 - 1.0)))
    print(f"E2 {arm:<8}  tr_loss(a=1)={tl[i1]:.5f}  min_tr_loss={tl.min():.2e} (at a={alphas_e2[np.argmin(tl)]:.2f})  "
          f"tr_loss(a=20)={tl[-1]:.2e}  min_ece={ec.min():.4f} (at a={alphas_e2[np.argmin(ec)]:.2f})  acc_span={span:.1e}")

for key in ["constrained_adam", "constrained_sgd"]:
    tot = np.array([r["total"] for r in e2b[key]]).mean(0)
    ps = np.array([r["probe_std"] for r in e2b[key]])
    i1 = int(np.argmin(np.abs(alphas_sae - 1.0)))
    i320 = int(np.argmin(np.abs(alphas_sae - 320.0)))
    print(f"E2b {key:<16}  loss(a=1)={tot[i1]:.1f}  loss(a~320)={tot[i320]:.1f}  loss(a=1000)={tot[-1]:.1f}  "
          f"probe_std_mean={ps.mean():.4f}  probe_span={float(np.max(ps.max(1)-ps.min(1))):.1e}")

for arm in ["baseline", "weight_decay", "focal", "label_smoothing", "temperature", "logitnorm"]:
    if arm not in e4:
        continue
    tl = np.array([r["train_loss"] for r in e4[arm]]).mean(0)
    ec = np.array([r["test_ece"] for r in e4[arm]]).mean(0)
    ac = np.array([r["test_acc"] for r in e4[arm]])
    span = float(np.max(ac.max(1) - ac.min(1)))
    print(f"E4 {arm:<16}  tr_loss(a=1)={tl[idx_1]:.5f}  tr_loss(a=12)={tl[-1]:.2e}  "
          f"ece(a=1)={ec[idx_1]:.4f}  min_ece={ec.min():.4f} (at a={alphas_e4[np.argmin(ec)]:.2f})  acc_span={span:.1e}")
