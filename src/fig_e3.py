"""Regenerate E3 figures from committed metrics (results/e3/*.json).

Outputs reports/fig_e3_optimizer.{png,pdf}:
  panel A: epoch-displacement rho_global per optimizer x lr
  panel B: exact step-level transport decomposition (advection 2<W,dW> vs
           diffusion ||dW||^2, summing identically to d||W||^2/epoch) in the
           last quarter of training
  panel C: ||W||_F growth per optimizer x lr

Usage: python src/fig_e3.py
"""

import glob
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

runs = defaultdict(list)  # (optimizer, lr) -> [metrics]
for p in sorted(glob.glob("results/e3/e3_*.json")):
    d = json.load(open(p))
    runs[(d["config"]["optimizer"], d["config"]["lr"])].append(d["metrics"])
assert runs, "no E3 metrics found"

OPT_COLOR = {"sgd": "C0", "adam": "C1", "adamw": "C2"}
LS_BY_RANK = [":", "--", "-"]

fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15, 4.4))

lrs_by_opt = defaultdict(list)
for opt, lr in sorted(runs):
    lrs_by_opt[opt].append(lr)

for (opt, lr), ms in sorted(runs.items()):
    rank = lrs_by_opt[opt].index(lr)
    ls = LS_BY_RANK[rank + (len(LS_BY_RANK) - len(lrs_by_opt[opt]))]
    rd = np.array([m["ep_rho_disp_global"] for m in ms])
    axA.plot(rd.mean(0), color=OPT_COLOR[opt], lw=1.4, ls=ls,
             label=f"{opt} {lr:g}")
axA.set_xlabel("epoch")
axA.set_ylabel(r"$\rho_{\mathrm{disp}}$ (epoch displacement, global)")
axA.set_title("A. Radial share of realized epoch travel")
axA.legend(fontsize=7, ncol=2)

labels, adv_m, diff_m, tot_m = [], [], [], []
for (opt, lr), ms in sorted(runs.items()):
    q = len(ms[0]["ep_dw2_total"]) // 4
    adv = np.array([np.mean(m["ep_adv_epoch"][-q:]) for m in ms])
    dif = np.array([np.mean(m["ep_diff_epoch"][-q:]) for m in ms])
    tot = np.array([np.mean(m["ep_dw2_total"][-q:]) for m in ms])
    labels.append(f"{opt}\n{lr:g}")
    adv_m.append(adv.mean())
    diff_m.append(dif.mean())
    tot_m.append(tot.mean())

x = np.arange(len(labels))
w = 0.27
axB.bar(x - w, adv_m, w, label=r"linear drift $2\langle W,\Delta W_{\mathrm{ep}}\rangle$", color="C0")
axB.bar(x, diff_m, w, label=r"quadratic $\|\Delta W_{\mathrm{ep}}\|^2$", color="C3")
axB.bar(x + w, tot_m, w, label=r"net $\Delta\|W\|^2/\mathrm{ep}$", color="0.35")
axB.axhline(0, color="k", lw=0.7)
axB.set_xticks(x, labels, fontsize=7)
axB.set_ylabel(r"$\Delta\|W\|_F^2$ / epoch (last 25%)")
axB.set_title("B. Linear radial drift vs. quadratic energy")
axB.legend(fontsize=7)

for (opt, lr), ms in sorted(runs.items()):
    rank = lrs_by_opt[opt].index(lr)
    ls = LS_BY_RANK[rank + (len(LS_BY_RANK) - len(lrs_by_opt[opt]))]
    wn = np.array([m["w_norm"] for m in ms])
    axC.plot(wn.mean(0), color=OPT_COLOR[opt], lw=1.1, ls=ls,
             label=f"{opt} {lr:g}")
axC.set_xlabel("step")
axC.set_ylabel(r"$\|W\|_F$")
axC.set_title("C. Head norm growth")
axC.legend(fontsize=7, ncol=2)

fig.tight_layout()
fig.savefig("reports/fig_e3_optimizer.png", dpi=180)
fig.savefig("reports/fig_e3_optimizer.pdf")
print("wrote reports/fig_e3_optimizer.{png,pdf}")

print(f"\n{'opt':<6}{'lr':<8}{'err_end':<9}{'ep_err0':<8}{'rho_disp':<14}"
      f"{'rho_step':<10}{'dw2/ep':<9}{'adv_s':<9}{'diff_s':<9}"
      f"{'adv_e':<9}{'diff_e':<9}{'shift%':<8}{'|W|end':<8}{'ECE':<8}{'acc'}")
for (opt, lr), ms in sorted(runs.items()):
    rd = np.array([m["ep_rho_disp_global"] for m in ms])
    rs = np.array([m["rho_step_global"] for m in ms])
    q = rd.shape[1] // 4
    qs = rs.shape[1] // 4
    err_end = np.mean([m["ep_train_err"][-1] for m in ms])
    ep0 = np.mean([sum(1 for e in m["ep_train_err"] if e == 0) for m in ms])
    dw2 = np.mean([np.mean(m["ep_dw2_total"][-q:]) for m in ms])
    adv_s = np.mean([np.mean(m["ep_adv_steps"][-q:]) for m in ms])
    diff_s = np.mean([np.mean(m["ep_diff_steps"][-q:]) for m in ms])
    adv_e = np.mean([np.mean(m["ep_adv_epoch"][-q:]) for m in ms])
    diff_e = np.mean([np.mean(m["ep_diff_epoch"][-q:]) for m in ms])
    sh = 100 * np.mean([m["ep_shift_frac"][-1] for m in ms])
    wn = np.mean([m["w_norm"][-1] for m in ms])
    ec = np.mean([m["ep_test_ece"][-1] for m in ms])
    ac = np.mean([m["ep_test_acc"][-1] for m in ms])
    print(f"{opt:<6}{lr:<8g}{err_end:<9.5f}{ep0:<8.1f}"
          f"{rd[:,-q:].mean():.4f}+-{rd[:,-q:].mean(1).std():.3f}  "
          f"{rs[:,-qs:].mean():<10.5f}{dw2:<+9.3f}{adv_s:<+9.3f}{diff_s:<+9.3f}"
          f"{adv_e:<+9.3f}{diff_e:<+9.3f}{sh:<8.2f}{wn:<8.2f}{ec:<8.4f}{ac:.4f}")
