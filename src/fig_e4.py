"""Regenerate the E4 figure from committed metrics (results/e4/*.json).

Panels:
  A: deployed test ECE vs registered unsigned R (epochs 1-159, log x) --
     shows why P10's unsigned metric failed (shrinkage and logitnorm's
     wd=0 instability inflate R).
  B: deployed test ECE vs post-transient unsigned R (epochs >= 40).
  C: deployed test ECE vs deployed test ||z_dep|| (from ece_corrected.json,
     i.e., z/T_learned for temperature arm) -- shows the clean U-shape on
     the actual deployed confidence scale.

Prints Spearman statistics for both the registered and corrected axes.
Smoke runs excluded.

Usage: python src/fig_e4.py
"""

import glob
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# Load deployment-corrected ECE and deployed ||z|| so temperature arm uses z/T
corr = {}
for r in json.load(open("results/e4/ece_corrected.json")):
    corr[(r["arm"], int(r["seed"]))] = r

points = defaultdict(list)  # arm -> [(R_all, R_post40, z_dep, ece_dep, acc)]
for p in sorted(glob.glob("results/e4/e4_*.json")):
    d = json.load(open(p))
    if d["config"].get("smoke"):
        continue
    arm = d["config"]["arm"]
    seed = int(d["config"]["seed"])
    m = d["metrics"]
    R_all = float(np.sum(m["ep_R_increment"]))       # all 159 transitions (ep 0->1 .. 158->159)
    R_post = float(np.sum(m["ep_R_increment"][40:]))  # post-transient (ep 40->41 .. 158->159)
    c = corr.get((arm, seed))
    z_dep = c["z_norm_dep"] if c else m["ep_z_norm"][-1]
    ece_dep = c["ece_deployed"] if c else m["ep_test_ece"][-1]
    acc = c["acc"] if c else m["ep_test_acc"][-1]
    points[arm].append((R_all, R_post, z_dep, ece_dep, acc))
assert points, "no (non-smoke) E4 metrics found; run src/run_e4_all.py first"

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for i, (arm, pts) in enumerate(sorted(points.items())):
    pts = np.array(pts)
    for ax, col in zip(axes, [0, 1, 2]):
        ax.scatter(pts[:, col], pts[:, 3], label=arm, color=f"C{i}", s=36)
axes[0].set_xlabel("unsigned radial logit motion R (ep 0->159)")
axes[1].set_xlabel(r"post-transient R (epochs $\geq$ 40)")
axes[2].set_xlabel(r"deployed test $\|z_{\mathrm{dep}}\|$")
for ax, t in zip(axes, ["A. Registered R (unsigned metric)",
                        "B. Transient removed (ep >= 40)",
                        "C. Deployed confidence scale (U-shape)"]):
    ax.set_ylabel("deployed test ECE")
    ax.set_title(t)
    ax.set_xscale("log")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("reports/fig_e4_fixes.png", dpi=180)
fig.savefig("reports/fig_e4_fixes.pdf")
print("wrote reports/fig_e4_fixes.{png,pdf}")

arms = sorted(points)
print(f"\n{'arm':<18}{'R (0-159)':<12}{'R_post40':<12}{'|z_dep|':<10}{'ECE_dep':<10}{'acc'}")
for a in arms:
    pts = np.array(points[a])
    print(f"{a:<18}{pts[:,0].mean():<12.1f}{pts[:,1].mean():<12.1f}"
          f"{pts[:,2].mean():<10.1f}{pts[:,3].mean():<10.4f}{pts[:,4].mean():.4f}")

for label, col in [("R (all 159)", 0), ("R post-transient", 1),
                   ("deployed |z|", 2)]:
    Rm = [np.mean([p[col] for p in points[a]]) for a in arms]
    Em = [np.mean([p[3] for p in points[a]]) for a in arms]
    sub = [a for a in arms if a != "temperature"]
    Rs = [np.mean([p[col] for p in points[a]]) for a in sub]
    Es = [np.mean([p[3] for p in points[a]]) for a in sub]
    print(f"Spearman(ECE_dep, {label:<17}): all arms {spearman(Rm, Em):+.3f}   "
          f"ex-temperature {spearman(Rs, Es):+.3f}")
