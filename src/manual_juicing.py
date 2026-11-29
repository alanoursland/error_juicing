"""Constructive post-training manual-juicing sweep (alpha-scaling frozen models).

Demonstrates the paper's thesis directly with zero additional gradient steps:
given frozen trained models, sweep a single scalar multiplier alpha on outputs
(z -> alpha * z, equivalently W -> alpha * W for bias-free heads, or
(W, b) -> alpha * (W, b) for the ReLU SAE):

  1. E4 ResNet-18 (loaded directly from saved checkpoints results/e4/*.ckpt,
     3 seeds x 4 arms: baseline, weight_decay, focal, label_smoothing):
     sweeps alpha in [0.1, 10] on frozen logits. Shows train loss, strictly
     constant accuracy, and the exact test ECE U-curve (with label smoothing's
     elevated shape floor) across alpha.
  2. E2 MNIST MLP (3 seeds of baseline/sgd [separated, err=0] and global/sgd
     [constrained, err~0.12%]): sweeps alpha in [0.1, 20]. Contrasts the
     post-separation regime (baseline/sgd train loss -> 0 arbitrarily as
     alpha -> inf) with the finite-optimum pre-separation regime (global/sgd
     train loss drops then rebounds due to ~0.12% misclassified examples),
     while accuracy stays identically constant and test ECE traces the U-curve.
  3. E2b MNIST SAE (3 seeds of constrained/adam and constrained/sgd lr=0.003):
     sweeps alpha in [0.5, 1000] on frozen (W, b). Total loss plunges straight
     from -305 past baseline SGD (-777) and baseline Adam (-998) down to ~-1200
     following -2K log(alpha), while standardized linear-probe accuracy stays
     identically constant.

Writes results/manual_juicing.json.

Usage:
  python src/manual_juicing.py
"""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    MLP,
    ece,
    mean_conf_minus_acc,
    mnist_tensors,
    project_global_norm,
    r5,
    save_json,
    set_seed,
)
from e2b_sae import combined_loss, mnist_raw, probe_accuracy_standardized
from e4_fixes import _MEAN, _STD, cifar10_tensors, make_resnet18


def sweep_classifier(ztr, ytr, zte, yte, alphas):
    """Evaluate frozen logits z -> alpha * z across scalar multipliers alpha."""
    out = {k: [] for k in [
        "alpha", "train_loss", "train_acc", "test_loss", "test_acc",
        "test_ece", "conf_minus_acc",
    ]}
    for a in alphas:
        ztr_a = ztr * a
        zte_a = zte * a
        out["alpha"].append(r5(float(a)))
        out["train_loss"].append(r5(float(F.cross_entropy(ztr_a, ytr))))
        out["train_acc"].append(r5(float((ztr_a.argmax(1) == ytr).float().mean())))
        out["test_loss"].append(r5(float(F.cross_entropy(zte_a, yte))))
        out["test_acc"].append(r5(float((zte_a.argmax(1) == yte).float().mean())))
        out["test_ece"].append(r5(ece(zte_a, yte)))
        out["conf_minus_acc"].append(r5(mean_conf_minus_acc(zte_a, yte)))
    return out


def run_e4_sweep(dev):
    """Load saved E4 checkpoints directly (zero retraining) and sweep alpha."""
    print("=== E4 manual-juicing sweep (from saved checkpoints) ===", flush=True)
    xtr, ytr, xte, yte = cifar10_tensors(smoke=False, device=dev)
    mean, std = _MEAN.to(dev), _STD.to(dev)
    xtr_n = ((xtr.float() / 255) - mean) / std
    xte_n = ((xte.float() / 255) - mean) / std
    ytr_c, yte_c = ytr.cpu(), yte.cpu()

    alphas = np.geomspace(0.08, 12.0, 29)
    arms = ["baseline", "weight_decay", "focal", "label_smoothing",
            "logitnorm", "temperature"]
    res = {}
    for arm in arms:
        res[arm] = []
        for seed in [0, 1, 2]:
            ck = torch.load(f"results/e4/e4_{arm}_seed{seed}.ckpt",
                            map_location=dev, weights_only=False)
            model = make_resnet18().to(dev)
            model.load_state_dict(ck["model"])
            model.eval()
            T_learned = float(ck["temp"].exp()) if arm == "temperature" else 1.0
            with torch.no_grad():
                ztr = torch.cat([model(xtr_n[k:k + 512]).cpu()
                                 for k in range(0, len(xtr_n), 512)]) / T_learned
                zte = torch.cat([model(xte_n[k:k + 512]).cpu()
                                 for k in range(0, len(xte_n), 512)]) / T_learned
            sw = sweep_classifier(ztr, ytr_c, zte, yte_c, alphas)
            res[arm].append(sw)
        tr_err = 1.0 - np.mean([r["train_acc"][0] for r in res[arm]])
        ece_min = np.mean([min(r["test_ece"]) for r in res[arm]])
        acc_span = max(max(r["test_acc"]) - min(r["test_acc"]) for r in res[arm])
        print(f"  E4 {arm:<16} unaug_tr_err={tr_err:.5f}  "
              f"tr_loss(a=0.08..12)={res[arm][0]['train_loss'][0]:.4f}->{res[arm][0]['train_loss'][-1]:.6f}  "
              f"min_ece={ece_min:.4f}  acc_span={acc_span:.1e}", flush=True)
    return res


def train_and_sweep_e2(arm, seed, dev):
    """Train one E2 MNIST MLP run (matching e2_intervention.py) and sweep alpha."""
    t0 = time.time()
    set_seed(seed)
    xtr, ytr = mnist_tensors(train=True)
    xte, yte = mnist_tensors(train=False)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    xte, yte = xte.to(dev), yte.to(dev)
    n, batch = len(xtr), 128

    model = MLP(hidden=256).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    W = model.head.weight
    K = W.shape[0]
    if arm == "global":
        project_global_norm(W.data, math.sqrt(K))

    for _ in range(80):
        perm = torch.randperm(n).to(dev)
        model.train()
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            F.cross_entropy(model(xtr[idx]), ytr[idx]).backward()
            opt.step()
            if arm == "global":
                project_global_norm(W.data, math.sqrt(K))

    model.eval()
    with torch.no_grad():
        ztr = torch.cat([model(xtr[j:j + 4096]).cpu() for j in range(0, n, 4096)])
        zte = torch.cat([model(xte[j:j + 4096]).cpu() for j in range(0, len(xte), 4096)])
    alphas = np.geomspace(0.1, 20.0, 29)
    sw = sweep_classifier(ztr, ytr.cpu(), zte, yte.cpu(), alphas)
    print(f"  E2 {arm:<8} s{seed}  tr_err={1-sw['train_acc'][0]:.5f}  "
          f"tr_loss(a=1)={float(F.cross_entropy(ztr, ytr.cpu())):.5f}  "
          f"tr_loss(a=20)={sw['train_loss'][-1]:.2e}  "
          f"min_ece={min(sw['test_ece']):.4f}  ({time.time()-t0:.1f}s)", flush=True)
    return sw


def train_and_sweep_e2b(opt_name, lr, seed, dev):
    """Train one constrained E2b SAE run (matching e2b_sae.py) and sweep alpha."""
    t0 = time.time()
    set_seed(seed)
    xtr, ytr, xte, yte = mnist_raw(dev)
    n, batch = len(xtr), 128

    enc = torch.nn.Linear(784, 64).to(dev)
    opt = (torch.optim.SGD(enc.parameters(), lr=lr) if opt_name == "sgd"
           else torch.optim.Adam(enc.parameters(), lr=lr))
    norm0 = float((enc.weight.detach().norm() ** 2 + enc.bias.detach().norm() ** 2).sqrt())

    for _ in range(100):
        perm = torch.randperm(n).to(dev)
        for i in range(0, n - batch + 1, batch):
            x = xtr[perm[i:i + batch]]
            opt.zero_grad()
            total, _, _, _ = combined_loss(F.relu(enc(x)))
            total.backward()
            opt.step()
            with torch.no_grad():
                s = norm0 / (enc.weight.norm() ** 2 + enc.bias.norm() ** 2).sqrt()
                enc.weight.mul_(s)
                enc.bias.mul_(s)

    # Freeze activations at alpha = 1 (exact homogeneity: ReLU(alpha*(Wx+b)) = alpha*ReLU(Wx+b))
    with torch.no_grad():
        ftr = F.relu(enc(xtr))
        fte = F.relu(enc(xte))

    alphas = np.geomspace(0.5, 1000.0, 25)
    probe_alphas = [1.0, 10.0, 73.0, 320.0, 1000.0]
    sw = {k: [] for k in ["alpha", "wb_norm", "total", "lse", "var", "tc"]}
    for a in alphas:
        a = float(a)
        # Evaluate mean per-batch loss across the full train set (batch 128, matching e2b_sae)
        sums = torch.zeros(4, device=dev)
        nb = 0
        with torch.no_grad():
            for i in range(0, n - batch + 1, batch):
                tot, lse, var, tc = combined_loss(ftr[i:i + batch] * a)
                sums[0] += tot; sums[1] += lse; sums[2] += var; sums[3] += tc
                nb += 1
        vals = (sums / nb).cpu().tolist()
        sw["alpha"].append(r5(a))
        sw["wb_norm"].append(r5(norm0 * a))
        sw["total"].append(r5(vals[0]))
        sw["lse"].append(r5(vals[1]))
        sw["var"].append(r5(vals[2]))
        sw["tc"].append(r5(vals[3]))

    # Verify scale invariance of standardized probe across selected alpha values
    sw["probe_alphas"] = probe_alphas
    sw["probe_std"] = [
        r5(probe_accuracy_standardized(ftr * a, ytr, fte * a, yte))
        for a in probe_alphas
    ]
    print(f"  E2b constrained/{opt_name:<4} lr={lr:g} s{seed}  "
          f"loss(a=1)={sw['total'][sw['alpha'].index(min(sw['alpha'], key=lambda x: abs(x-1)))]:.1f}  "
          f"loss(a=320)~={sw['total'][-4]:.1f}  loss(a=1000)={sw['total'][-1]:.1f}  "
          f"probe_std={sw['probe_std']}  ({time.time()-t0:.1f}s)", flush=True)
    return sw


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    e4_res = run_e4_sweep(dev)

    print("\n=== E2 manual-juicing sweep (training + sweeping on GPU) ===", flush=True)
    e2_res = {}
    for arm in ["baseline", "global"]:
        e2_res[arm] = [train_and_sweep_e2(arm, s, dev) for s in [0, 1, 2]]

    print("\n=== E2b manual-juicing sweep (training + sweeping on GPU) ===", flush=True)
    e2b_res = {
        "constrained_adam": [train_and_sweep_e2b("adam", 1e-3, s, dev) for s in [1, 2, 3]],
        "constrained_sgd": [train_and_sweep_e2b("sgd", 0.003, s, dev) for s in [1, 2, 3]],
    }

    save_json("results/manual_juicing.json", {
        "e4": e4_res,
        "e2": e2_res,
        "e2b": e2b_res,
    })
    print(f"\nsaved results/manual_juicing.json  total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
