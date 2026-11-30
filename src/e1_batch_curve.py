"""E1 follow-up -- frozen-checkpoint batch-averaging curve vs. moving trajectory.

Isolates static minibatch noise cancellation (averaging m = 1..468 minibatch
gradients at a frozen late checkpoint, which asymptotes to rho_full) from
intra-epoch trajectory motion (cumulative SGD displacement W_m - W_0 over
m = 1..468 steps starting from the same checkpoint, which climbs past rho_full
to rho_disp). Also checks row-centered head weights W_c = W - 1 w_bar^T.

Usage:
  python src/e1_batch_curve.py --device cuda --out results/e1/batch_curve.json
"""

import argparse
import time

import torch
import torch.nn.functional as F

from common import (
    MLP,
    center_rows,
    mnist_tensors,
    r5,
    rho_global,
    save_json,
    set_seed,
)

M_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 468]


@torch.no_grad()
def per_example_head_grads(model, xtr, ytr):
    """Compute per-example hidden activations H and logit errors E = P - Y.
    For any subset idx, the minibatch head gradient is (E[idx].T @ H[idx]) / len(idx).
    """
    model.eval()
    n = len(xtr)
    H_list, E_list = [], []
    for j in range(0, n, 4096):
        h = model.body(xtr[j:j + 4096])
        z = model.head(h)
        p = z.softmax(1)
        p[torch.arange(len(z), device=z.device), ytr[j:j + 4096]] -= 1.0
        H_list.append(h)
        E_list.append(p)
    return torch.cat(H_list, dim=0), torch.cat(E_list, dim=0)


@torch.no_grad()
def frozen_batch_curve(model, xtr, ytr, batch_size=128, n_perms=20, eval_seed=123):
    """Average m = 1..468 minibatch gradients at fixed parameters across n_perms
    random dataset shuffles; return mean rho_global (raw and row-centered)."""
    W = model.head.weight.detach()
    Wc = center_rows(W)
    H, E = per_example_head_grads(model, xtr, ytr)
    n = len(xtr)
    nb = n // batch_size  # 468 for n=60000, batch=128

    # Exact full-set gradient
    G_full = (E.T @ H) / n
    rho_full_raw = rho_global(G_full, W)
    rho_full_cen = rho_global(center_rows(G_full), Wc)

    raw_acc = {m: [] for m in M_GRID}
    cen_acc = {m: [] for m in M_GRID}

    gen = torch.Generator(device="cpu").manual_seed(eval_seed)
    for _ in range(n_perms):
        perm = torch.randperm(n, generator=gen).to(xtr.device)
        # Compute all nb minibatch gradients for this permutation
        G_sum = torch.zeros_like(W)
        # For m=1 we average across all nb batches to reduce variance cleanly;
        # for general m we average over all floor(nb / m) disjoint blocks of size m
        grads = []
        for b in range(nb):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            gb = (E[idx].T @ H[idx]) / batch_size
            grads.append(gb)
        G_all = torch.stack(grads, dim=0)  # (nb, K, d)
        for m in M_GRID:
            nblk = nb // m
            # Reshape into (nblk, m, K, d) and average over m
            gm = G_all[:nblk * m].view(nblk, m, W.shape[0], W.shape[1]).mean(dim=1)
            # Vectorized rho_global against W and Wc
            w_hat = W / W.norm()
            wc_hat = Wc / Wc.norm()
            num = (gm * w_hat).sum(dim=(1, 2)) ** 2
            den = (gm * gm).sum(dim=(1, 2)).clamp(min=1e-30)
            raw_acc[m].append(float((num / den).mean().cpu()))

            gmc = gm - gm.mean(dim=1, keepdim=True)
            num_c = (gmc * wc_hat).sum(dim=(1, 2)) ** 2
            den_c = (gmc * gmc).sum(dim=(1, 2)).clamp(min=1e-30)
            cen_acc[m].append(float((num_c / den_c).mean().cpu()))

    return {
        "rho_full_raw": r5(rho_full_raw),
        "rho_full_centered": r5(rho_full_cen),
        "frozen_raw": {str(m): r5(sum(raw_acc[m]) / len(raw_acc[m])) for m in M_GRID},
        "frozen_centered": {str(m): r5(sum(cen_acc[m]) / len(cen_acc[m])) for m in M_GRID},
    }


def run_seed(seed, epochs, lr, batch, hidden, dev, n_perms):
    set_seed(seed)
    xtr, ytr = mnist_tensors(train=True)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    n = len(xtr)

    model = MLP(hidden=hidden).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    W = model.head.weight

    # Track moving-trajectory cumulative displacement over final 10 epochs (140..149)
    # and frozen-checkpoint curve at epoch 140 (start of window) and epoch 149 (end).
    traj_raw = {m: [] for m in M_GRID}
    traj_cen = {m: [] for m in M_GRID}
    frozen_snapshots = {}

    t0 = time.time()
    for epoch in range(epochs):
        if epoch == epochs - 10:
            frozen_snapshots[f"ep{epoch}"] = frozen_batch_curve(
                model, xtr, ytr, batch_size=batch, n_perms=n_perms, eval_seed=100 + seed
            )
        W_start = W.detach().clone()
        Wc_start = center_rows(W_start)
        perm = torch.randperm(n).to(dev)  # CPU randperm matches e1_decomposition.py
        model.train()
        record_traj = epoch >= epochs - 10
        step_in_ep = 0
        for i in range(0, n - batch + 1, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            step_in_ep += 1
            if record_traj and step_in_ep in traj_raw:
                dW = W.detach() - W_start
                traj_raw[step_in_ep].append(rho_global(dW, W_start))
                traj_cen[step_in_ep].append(rho_global(center_rows(dW), Wc_start))

    frozen_snapshots[f"ep{epochs - 1}"] = frozen_batch_curve(
        model, xtr, ytr, batch_size=batch, n_perms=n_perms, eval_seed=200 + seed
    )
    w_norm_end = float(W.detach().norm().cpu())
    w_norm_cen_end = float(center_rows(W.detach()).norm().cpu())
    dt = time.time() - t0
    print(f"seed {seed} done ({dt:.1f}s): |W|={w_norm_end:.2f} |Wc|={w_norm_cen_end:.2f} "
          f"frozen[1]={frozen_snapshots[f'ep{epochs-1}']['frozen_raw']['1']:.5f} "
          f"frozen[468]={frozen_snapshots[f'ep{epochs-1}']['frozen_raw']['468']:.4f} "
          f"traj[468]={sum(traj_raw[468])/len(traj_raw[468]):.4f}", flush=True)

    return {
        "seed": seed,
        "w_norm_end": r5(w_norm_end),
        "w_norm_centered_end": r5(w_norm_cen_end),
        "frozen": frozen_snapshots,
        "trajectory_last10_raw": {str(m): r5(sum(traj_raw[m]) / len(traj_raw[m])) for m in M_GRID},
        "trajectory_last10_centered": {str(m): r5(sum(traj_cen[m]) / len(traj_cen[m])) for m in M_GRID},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="results/e1/batch_curve.json")
    args = ap.parse_args()

    dev = torch.device(args.device)
    per_seed = [
        run_seed(s, args.epochs, args.lr, args.batch, args.hidden, dev, args.perms)
        for s in args.seeds
    ]

    # Aggregate means/stds across seeds
    import numpy as np
    ep_end_key = f"ep{args.epochs - 1}"
    ep_mid_key = f"ep{args.epochs - 10}"
    summary = {"m_grid": M_GRID}
    for name, getter in [
        ("frozen_ep149_raw", lambda r, m: r["frozen"][ep_end_key]["frozen_raw"][str(m)]),
        ("frozen_ep149_centered", lambda r, m: r["frozen"][ep_end_key]["frozen_centered"][str(m)]),
        ("frozen_ep140_raw", lambda r, m: r["frozen"][ep_mid_key]["frozen_raw"][str(m)]),
        ("trajectory_last10_raw", lambda r, m: r["trajectory_last10_raw"][str(m)]),
        ("trajectory_last10_centered", lambda r, m: r["trajectory_last10_centered"][str(m)]),
    ]:
        summary[name + "_mean"] = [r5(float(np.mean([getter(r, m) for r in per_seed]))) for m in M_GRID]
        summary[name + "_std"] = [r5(float(np.std([getter(r, m) for r in per_seed]))) for m in M_GRID]

    print("\nSummary (3-seed mean):")
    print(f"{'m':>5}  {'frozen_raw':>10}  {'frozen_cen':>10}  {'traj_raw':>10}  {'traj_cen':>10}")
    for i, m in enumerate(M_GRID):
        print(f"{m:5d}  {summary['frozen_ep149_raw_mean'][i]:10.5f}  "
              f"{summary['frozen_ep149_centered_mean'][i]:10.5f}  "
              f"{summary['trajectory_last10_raw_mean'][i]:10.5f}  "
              f"{summary['trajectory_last10_centered_mean'][i]:10.5f}")

    save_json(args.out, {"config": vars(args), "per_seed": per_seed, "summary": summary})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
