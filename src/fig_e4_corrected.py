"""E4 deployment-corrected calibration figure (results/e4/ece_corrected.json).

Panels:
  A: deployed ECE vs signed log T*_dep (post-hoc optimal temperature fit on
     z_dep on the 5k cal-val split). Sign separates over-confident
     (log T*_dep > 0) from under-confident (log T*_dep < 0) arms.
  B: held-out 5k eval ECE before vs after post-hoc temperature scaling, per arm.
     Annotation shows the scale-attributable share of miscalibration.

Usage: python src/fig_e4_corrected.py
"""

import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

recs = [r for r in json.load(open("results/e4/ece_corrected.json"))]
by_arm = defaultdict(list)
for r in recs:
    by_arm[r["arm"]].append(r)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

for i, (arm, rs) in enumerate(sorted(by_arm.items())):
    x = [r["log_Tstar_dep"] for r in rs]
    y = [r["ece_deployed_eval"] for r in rs]
    ax1.scatter(x, y, color=f"C{i}", s=40, label=arm)
ax1.axvline(0, color="gray", lw=0.8, ls=":")
ax1.text(0.55, 0.92, "overconfident →", transform=ax1.transAxes, fontsize=8)
ax1.text(0.03, 0.06, "← underconfident", fontsize=8, transform=ax1.transAxes)
ax1.set_xlabel(r"signed deployed $\log T^{*}_{\mathrm{dep}}$ (fit on 5k val split)")
ax1.set_ylabel("held-out test ECE (5k eval split)")
ax1.set_title("A. Two-sided miscalibration on the deployed scale axis")
ax1.legend(fontsize=7, loc="upper left")

arms = sorted(by_arm)
xpos = np.arange(len(arms))
dep = [np.mean([r["ece_deployed_eval"] for r in by_arm[a]]) for a in arms]
fix = [np.mean([r["ece_at_Tstar_eval"] for r in by_arm[a]]) for a in arms]
ax2.bar(xpos - 0.2, dep, 0.4, label="deployed ECE (5k eval)", color="C0")
ax2.bar(xpos + 0.2, fix, 0.4, label=r"ECE at val-fit $T^{*}_{\mathrm{dep}}$", color="C1")
for x, d, f in zip(xpos, dep, fix):
    ax2.text(x, max(d, f) + 0.002, f"{100*(d-f)/d:.0f}%", ha="center", fontsize=7)
ax2.set_xticks(xpos, [a.replace("_", "\n") for a in arms], fontsize=7)
ax2.set_ylabel("held-out test ECE (5k eval)")
ax2.set_title("B. One global scalar repairs most of every arm\n"
              "(percent shown: held-out scale-attributable share)")
ax2.legend(fontsize=8)

fig.tight_layout()
fig.savefig("reports/fig_e4_corrected.png", dpi=180)
fig.savefig("reports/fig_e4_corrected.pdf")
print("wrote reports/fig_e4_corrected.{png,pdf}")

print(f"\n{'arm':<16}{'ece_10k':<9}{'conf-acc':<10}{'ece_5k':<9}{'ece@T*5k':<10}"
      f"{'rem5k%':<8}{'rem10k%':<9}{'T*_dep':<8}{'logT*':<8}{'|z_dep|'}")
all_e, all_x, over_e, over_x = [], [], [], []
for a in arms:
    rs = by_arm[a]
    f = lambda k: float(np.mean([r[k] for r in rs]))
    rem5 = 100 * (f("ece_deployed_eval") - f("ece_at_Tstar_eval")) / f("ece_deployed_eval")
    rem10 = 100 * (f("ece_deployed") - f("ece_at_Tstar_full")) / f("ece_deployed")
    print(f"{a:<16}{f('ece_deployed'):<9.4f}{f('conf_minus_acc'):<+10.4f}"
          f"{f('ece_deployed_eval'):<9.4f}{f('ece_at_Tstar_eval'):<10.4f}"
          f"{rem5:<8.0f}{rem10:<9.0f}{f('T_star_dep'):<8.2f}"
          f"{f('log_Tstar_dep'):<+8.3f}{f('z_norm_dep'):.1f}")
    all_e.append(f("ece_deployed_eval"))
    all_x.append(abs(f("log_Tstar_dep")))
    if f("T_star_dep") >= 1.0:
        over_e.append(f("ece_deployed_eval"))
        over_x.append(abs(f("log_Tstar_dep")))

print(f"\nSpearman(ece_eval, |log T*_dep|) all arms:        {spearman(all_e, all_x):+.3f}")
print(f"Spearman(ece_eval, |log T*_dep|) overconf arms:   {spearman(over_e, over_x):+.3f}")
