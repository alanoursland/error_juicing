"""Recompute deployment-corrected calibration from E4 checkpoints.

Run on the machine with results/e4/e4_*_seed*.ckpt:
  python src/e4_recompute_ece.py

For every checkpoint, computes on the CIFAR-10 test set (10k examples) using a
deterministic 50/50 split (5k calibration-validation set to fit T*, 5k held-out
evaluation set to measure post-hoc ECE without test leakage), PLUS full-10k
diagnostics for comparison:
  - ece_raw:             ECE of raw logits z (full 10k)
  - ece_deployed:        ECE of deployed logits z_dep (z / T_learned for
                         temperature arm, z otherwise; full 10k)
  - conf_minus_acc:      signed calibration gap mean(conf) - acc on z_dep
  - T_star_dep:          post-hoc optimal temperature fit on z_dep (5k val split)
  - log_Tstar_dep:       signed deployed scale gap log(T_star_dep)
  - ece_deployed_eval:   deployed ECE on the 5k held-out eval split
  - ece_at_Tstar_eval:   ECE of z_dep / T_star_dep on the 5k held-out eval split
  - T_star_dep_full:     diagnostic T* fit on full 10k z_dep
  - ece_at_Tstar_full:   diagnostic ECE of z_dep / T_star_dep_full on full 10k
  - T_star_raw_full:     T* fit on raw z (for cross-check: T_star_raw / T_learned == T_star_dep)
  - z_norm / z_norm_dep / z_norm_dep_centered: logit norm diagnostics
  - logitnorm_normed_ece: for logitnorm arms, ECE if deployed as z / ||z|| / tau

Writes results/e4/ece_corrected.json.
"""

import glob
import json
import math
import os
import re

import torch
import yaml

from common import ece, fit_temperature, mean_conf_minus_acc
from e4_fixes import cifar10_tensors, make_resnet18, _MEAN, _STD


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, xte, yte = cifar10_tensors(smoke=False, device=dev)
    xte_n = ((xte.float() / 255) - _MEAN.to(dev)) / _STD.to(dev)
    yte_c = yte.cpu()

    # Deterministic 50/50 split of the 10k test set: 5k cal-val, 5k held-out eval
    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(yte_c), generator=gen)
    val_idx, eval_idx = perm[:5000], perm[5000:]

    out = []
    for ck_path in sorted(glob.glob("results/e4/e4_*_seed*.ckpt")):
        name = os.path.basename(ck_path)
        if "smoke" in name:
            continue
        arm, seed = re.match(r"e4_(.+)_seed(\d+)\.ckpt", name).groups()
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model = make_resnet18().to(dev)
        model.load_state_dict(ck["model"])
        model.eval()
        with torch.no_grad():
            z = torch.cat([model(xte_n[k:k + 512]).cpu()
                           for k in range(0, len(xte_n), 512)])
        T_learned = float(ck["temp"].exp())
        z_dep = z / T_learned if arm == "temperature" else z
        z_dep_c = z_dep - z_dep.mean(dim=1, keepdim=True)

        # Held-out protocol: fit T* on 5k val split of z_dep, evaluate on 5k eval split
        T_star_dep_val = fit_temperature(z_dep[val_idx], yte_c[val_idx])
        ece_dep_eval = ece(z_dep[eval_idx], yte_c[eval_idx])
        ece_Tstar_eval = ece(z_dep[eval_idx] / T_star_dep_val, yte_c[eval_idx])

        # Full-10k diagnostic fit on z_dep (and raw z for cross-check)
        T_star_dep_full = fit_temperature(z_dep, yte_c)
        ece_Tstar_full = ece(z_dep / T_star_dep_full, yte_c)
        T_star_raw_full = fit_temperature(z, yte_c)

        # For logitnorm arms, also check normalized deployment z / ||z|| / tau
        ln_normed_ece = None
        if "logitnorm" in arm:
            cfg_path = f"configs/e4/{arm}.yaml"
            tau = yaml.safe_load(open(cfg_path))["tau"] if os.path.exists(cfg_path) else 0.04
            z_ln = z / (z.norm(dim=1, keepdim=True) + 1e-7) / tau
            ln_normed_ece = ece(z_ln, yte_c)

        rec = {
            "arm": arm,
            "seed": int(seed),
            "epoch": int(ck["epoch"]),
            "acc": float((z_dep.argmax(1) == yte_c).float().mean()),
            "ece_raw": ece(z, yte_c),
            "T_learned": T_learned,
            "ece_deployed": ece(z_dep, yte_c),
            "conf_minus_acc": mean_conf_minus_acc(z_dep, yte_c),
            "T_star_dep": T_star_dep_val,
            "log_Tstar_dep": math.log(T_star_dep_val),
            "ece_deployed_eval": ece_dep_eval,
            "ece_at_Tstar_eval": ece_Tstar_eval,
            "T_star_dep_full": T_star_dep_full,
            "log_Tstar_dep_full": math.log(T_star_dep_full),
            "ece_at_Tstar_full": ece_Tstar_full,
            "T_star_raw_full": T_star_raw_full,
            "z_norm_raw": float(z.norm(dim=1).mean()),
            "z_norm_dep": float(z_dep.norm(dim=1).mean()),
            "z_norm_dep_centered": float(z_dep_c.norm(dim=1).mean()),
            "logitnorm_normed_ece": ln_normed_ece,
        }
        out.append(rec)
        print(f"{arm:<16} s{seed} acc={rec['acc']:.4f} ece_dep={rec['ece_deployed']:.4f} "
              f"conf-acc={rec['conf_minus_acc']:+.4f} T*_val={T_star_dep_val:.2f} "
              f"ece_eval={ece_dep_eval:.4f}->{ece_Tstar_eval:.4f} "
              f"T*_full={T_star_dep_full:.2f} |z_dep|={rec['z_norm_dep']:.1f}",
              flush=True)

    with open("results/e4/ece_corrected.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote results/e4/ece_corrected.json ({len(out)} runs)")


if __name__ == "__main__":
    main()
