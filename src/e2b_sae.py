"""E2b -- the intervention on the 2601 decoder-free SAE (second testbed).

Reimplements the core of arXiv:2601.06478's encoder_study minimally and
faithfully (Linear 784->64 with bias + ReLU; loss = LSE + variance +
decorrelation, all lambda = 1.0; raw [0,1] MNIST pixels).

Diagnostics added to close methodological gaps:
  - Sparsity verification: logs ep_frac_has_zero (fraction of examples with
    min_j a_ij == 0) and ep_mean_inactive (mean count of inactive units out
    of 64), verifying the saturation condition of the LSE term directly.
  - Scale-invariant linear probe: reports BOTH probe_acc_raw (original
    unnormalized 20-epoch Adam probe) AND probe_acc_std (z-score standardized
    L-BFGS multinomial logistic regression probe, invariant to feature scale).

Predictions addressed: P7 (on its intended testbed), P12.

Usage:
  python src/e2b_sae.py --arm baseline --optimizer adam --seed 1 --out results/e2b/
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA_DIR, r5, rho_global, save_json, set_seed

_DATA = None


def mnist_raw(device):
    """MNIST as raw [0,1] flattened pixels (matches encoder_study data.py)."""
    global _DATA
    if _DATA is None:
        import torchvision

        tr = torchvision.datasets.MNIST(DATA_DIR, train=True, download=True)
        te = torchvision.datasets.MNIST(DATA_DIR, train=False, download=True)
        _DATA = (tr.data.float().div(255.0).flatten(1).to(device),
                 tr.targets.clone().to(device),
                 te.data.float().div(255.0).flatten(1).to(device),
                 te.targets.clone().to(device))
    return _DATA


def combined_loss(a):
    """LSE + variance + decorrelation, lambdas = 1.0 (encoder_study losses.py).

    Returns (total, lse, var, tc); LSE is the per-batch SUM, matching theirs.
    Note: d(lse)/d(alpha) = +sum_{i,j} r_{ij} a_{ij} >= 0 (LSE opposes growth);
    the unbounded outward payout -2K log(alpha) comes from the variance term.
    """
    eye = torch.eye(a.shape[1], device=a.device, dtype=a.dtype)
    lse = -torch.logsumexp(-a, dim=1).sum()
    var = -(a.var(dim=0) + 1e-6).log().sum()
    ac = a - a.mean(dim=0, keepdim=True)
    cov = (ac.T @ ac) / (a.shape[0] - 1)
    std = a.std(dim=0) + 1e-8
    corr = cov / (std[:, None] * std[None, :])
    off = corr - eye
    tc = (off * (1 - eye)).pow(2).sum()
    return lse + var + tc, lse, var, tc


def probe_accuracy_raw(feats_tr, ytr, feats_te, yte, epochs=20):
    """Original unnormalized 20-epoch Adam probe (sensitive to activation scale)."""
    torch.manual_seed(0)
    dev = feats_tr.device
    probe = nn.Linear(feats_tr.shape[1], 10).to(dev)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-2)
    for _ in range(epochs):
        for i in range(0, len(feats_tr), 1024):
            opt.zero_grad()
            F.cross_entropy(probe(feats_tr[i:i + 1024]), ytr[i:i + 1024]).backward()
            opt.step()
    with torch.no_grad():
        return float((probe(feats_te).argmax(1) == yte).float().mean())


def probe_accuracy_standardized(feats_tr, ytr, feats_te, yte, l2=1e-4):
    """Scale-invariant linear probe: z-score standardized features + L-BFGS
    multinomial logistic regression to convergence."""
    ftr = feats_tr.detach().float()
    fte = feats_te.detach().float()
    mu = ftr.mean(dim=0, keepdim=True)
    sd = ftr.std(dim=0, keepdim=True).clamp(min=1e-6)
    xtr = (ftr - mu) / sd
    xte = (fte - mu) / sd

    torch.manual_seed(0)
    probe = nn.Linear(xtr.shape[1], 10).to(xtr.device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    opt = torch.optim.LBFGS(probe.parameters(), lr=1.0, max_iter=200,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(probe(xtr), ytr) + 0.5 * l2 * (probe.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return float((probe(xte).argmax(1) == yte).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["baseline", "constrained"], required=True)
    ap.add_argument("--optimizer", choices=["sgd", "adam"], required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=None,
                    help="default: 0.01 sgd / 1e-3 adam (2601 optima)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--out", default="results/e2b/")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    lr_explicit = args.lr is not None
    lr = args.lr if lr_explicit else (0.01 if args.optimizer == "sgd" else 1e-3)

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    dev = torch.device(args.device)
    xtr, ytr, xte, yte = mnist_raw(dev)
    n = len(xtr)

    enc = nn.Linear(784, args.hidden).to(dev)  # with bias, matching encoder_study
    opt = (torch.optim.SGD(enc.parameters(), lr=lr) if args.optimizer == "sgd"
           else torch.optim.Adam(enc.parameters(), lr=lr))

    def wb():
        return torch.cat([enc.weight.detach().flatten(), enc.bias.detach()])

    norm0 = float(wb().norm())

    @torch.no_grad()
    def project():
        s = norm0 / (enc.weight.norm() ** 2 + enc.bias.norm() ** 2).sqrt()
        enc.weight.mul_(s)
        enc.bias.mul_(s)

    m = {k: [] for k in [
        "ep_loss", "ep_lse", "ep_var", "ep_tc",      # mean per-batch components
        "ep_wb_norm", "ep_rho_disp_joint",           # scale DOF tracking
        "ep_frac_has_zero", "ep_mean_inactive",      # ReLU sparsity verification
    ]}
    t0 = time.time()

    for epoch in range(args.epochs):
        wb_start = wb().clone()
        perm = torch.randperm(n).to(dev)
        sums = torch.zeros(4, device=dev)
        nb = 0
        for i in range(0, n - args.batch + 1, args.batch):
            x = xtr[perm[i:i + args.batch]]
            opt.zero_grad()
            a = F.relu(enc(x))
            total, lse, var, tc = combined_loss(a)
            total.backward()
            opt.step()
            if args.arm == "constrained":
                project()
            sums[0] += total.detach()
            sums[1] += lse.detach()
            sums[2] += var.detach()
            sums[3] += tc.detach()
            nb += 1
        for k, v in zip(["ep_loss", "ep_lse", "ep_var", "ep_tc"], (sums / nb).cpu()):
            m[k].append(r5(float(v)))
        d = (wb() - wb_start)[None, :]
        m["ep_rho_disp_joint"].append(r5(rho_global(d, wb_start[None, :])))
        m["ep_wb_norm"].append(r5(float(wb().norm())))
        with torch.no_grad():
            a_all = F.relu(enc(xtr))
            inactive = (a_all == 0)
            m["ep_frac_has_zero"].append(r5(float(inactive.any(dim=1).float().mean())))
            m["ep_mean_inactive"].append(r5(float(inactive.sum(dim=1).float().mean())))

    with torch.no_grad():
        ftr = F.relu(enc(xtr))
        fte = F.relu(enc(xte))
    acc_raw = probe_accuracy_raw(ftr, ytr, fte, yte)
    acc_std = probe_accuracy_standardized(ftr, ytr, fte, yte)
    print(f"{args.arm}/{args.optimizer} lr={lr:g} s{args.seed}  "
          f"loss={m['ep_loss'][-1]:7.1f} |Wb|={m['ep_wb_norm'][-1]:6.1f} "
          f"rho={m['ep_rho_disp_joint'][-1]:.3f} "
          f"has0={m['ep_frac_has_zero'][-1]:.4f} inact={m['ep_mean_inactive'][-1]:.1f}/64 "
          f"probe_raw={acc_raw:.4f} probe_std={acc_std:.4f} ({time.time() - t0:.1f}s)",
          flush=True)

    tag = (f"e2b_{args.arm}_{args.optimizer}_lr{lr:g}_seed{args.seed}"
           if lr_explicit else f"e2b_{args.arm}_{args.optimizer}_seed{args.seed}")
    save_json(f"{args.out.rstrip('/')}/{tag}.json",
              {"config": {**vars(args), "lr": lr, "wb_norm_init": norm0},
               "metrics": m,
               "probe_acc": acc_std,
               "probe_acc_std": acc_std,
               "probe_acc_raw": acc_raw})


if __name__ == "__main__":
    main()
