"""E2 -- the intervention (causal proof).

Same setup as E1. Four arms mirroring the rho_row/rho_global distinction and
whole-network scale leakage, crossed with {SGD, Adam}:

  baseline   no constraint
  row        rows of W projected to unit norm after every step
  global     ||W||_F projected to sqrt(K) after every step (fixed global
             temperature; sqrt(K) matches the row arm's total Frobenius
             budget so the two arms differ only in per-row freedom)
  full       row constraint on the head PLUS the body layer's (W1, b1)
             jointly projected to its init norm (closes body leakage).

All constraints are post-step projections, NOT weight-norm reparametrization.
Logs head norm, body norm (measuring leakage directly), unsigned ECE, signed
calibration gap (mean confidence - accuracy), and post-hoc T* on a 50/50 split
of the test set.

Predictions addressed: P6, P7, P8.

Usage:
  python src/e2_intervention.py --arm row --optimizer adam --seed 0 --out results/e2/
"""

import argparse
import math
import time

import torch
import torch.nn.functional as F

from common import (
    MLP,
    ece,
    fit_temperature,
    mean_conf_minus_acc,
    mnist_tensors,
    project_global_norm,
    project_rows_unit,
    r5,
    responsibility_entropy,
    rho_global,
    rho_row,
    save_json,
    set_seed,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["baseline", "row", "global", "full"],
                    required=True)
    ap.add_argument("--optimizer", choices=["sgd", "adam"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=None,
                    help="default: 0.1 for sgd, 1e-3 for adam")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--out", default="results/e2/")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    lr = args.lr if args.lr is not None else (0.1 if args.optimizer == "sgd" else 1e-3)

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    dev = torch.device(args.device)

    xtr, ytr = mnist_tensors(train=True)
    xte, yte = mnist_tensors(train=False)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    xte, yte = xte.to(dev), yte.to(dev)
    n = len(xtr)

    model = MLP(hidden=args.hidden).to(dev)
    opt = (torch.optim.SGD(model.parameters(), lr=lr) if args.optimizer == "sgd"
           else torch.optim.Adam(model.parameters(), lr=lr))
    W = model.head.weight
    K = W.shape[0]

    W1 = model.body[1].weight
    b1 = model.body[1].bias

    def body_norm():
        return float((W1.detach().norm() ** 2 + b1.detach().norm() ** 2) ** 0.5)

    body_norm0 = body_norm()

    @torch.no_grad()
    def project_body():
        s = body_norm0 / (W1.norm() ** 2 + b1.norm() ** 2).sqrt()
        W1.mul_(s)
        b1.mul_(s)

    def apply_constraint():
        if args.arm in ("row", "full"):
            project_rows_unit(W.data)
        elif args.arm == "global":
            project_global_norm(W.data, math.sqrt(K))
        if args.arm == "full":
            project_body()

    # apply the constraint at init too, so the iterate starts on the manifold
    apply_constraint()

    m = {k: [] for k in [
        "rho_global", "rho_row", "w_norm", "loss",                       # per step
        "ep_train_loss", "ep_train_err", "ep_test_acc", "ep_test_ece",
        "ep_conf_minus_acc", "ep_body_norm", "ep_entropy",
    ]}
    t0 = time.time()

    for epoch in range(args.epochs):
        perm = torch.randperm(n).to(dev)
        model.train()
        rg_buf, rr_buf, wn_buf, ls_buf = [], [], [], []
        for i in range(0, n - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            loss.backward()
            G = W.grad.detach()
            Wd = W.detach()
            den = (G * G).sum().clamp(min=1e-30)
            c_g = (G * Wd).sum() / Wd.norm()
            rg_buf.append(c_g * c_g / den)
            Wn = Wd / Wd.norm(dim=1, keepdim=True)
            c_r = (G * Wn).sum(dim=1)
            rr_buf.append((c_r * c_r).sum() / den)
            wn_buf.append(Wd.norm())
            ls_buf.append(loss.detach())
            opt.step()
            apply_constraint()
        m["rho_global"].extend(r5(x) for x in torch.stack(rg_buf).cpu().tolist())
        m["rho_row"].extend(r5(x) for x in torch.stack(rr_buf).cpu().tolist())
        m["w_norm"].extend(r5(x) for x in torch.stack(wn_buf).cpu().tolist())
        m["loss"].extend(r5(x) for x in torch.stack(ls_buf).cpu().tolist())

        model.eval()
        with torch.no_grad():
            ztr = torch.cat([model(xtr[j:j + 4096]) for j in range(0, n, 4096)])
            zte = torch.cat([model(xte[j:j + 4096]) for j in range(0, len(xte), 4096)])
        m["ep_train_loss"].append(r5(float(F.cross_entropy(ztr, ytr))))
        m["ep_train_err"].append(r5(float((ztr.argmax(1) != ytr).float().mean())))
        m["ep_test_acc"].append(r5(float((zte.argmax(1) == yte).float().mean())))
        m["ep_test_ece"].append(r5(ece(zte, yte)))
        m["ep_conf_minus_acc"].append(r5(mean_conf_minus_acc(zte, yte)))
        m["ep_body_norm"].append(r5(body_norm()))
        m["ep_entropy"].append(r5(responsibility_entropy(ztr)))

    # Signed post-hoc calibration diagnostics on deterministic 50/50 split of test set
    zte_c, yte_c = zte.cpu(), yte.cpu()
    gen = torch.Generator().manual_seed(0)
    perm_te = torch.randperm(len(yte_c), generator=gen)
    val_idx, eval_idx = perm_te[:5000], perm_te[5000:]
    T_star_val = fit_temperature(zte_c[val_idx], yte_c[val_idx])
    T_star_full = fit_temperature(zte_c, yte_c)
    cal = {
        "conf_minus_acc": mean_conf_minus_acc(zte_c, yte_c),
        "T_star_val": T_star_val,
        "ece_eval": ece(zte_c[eval_idx], yte_c[eval_idx]),
        "ece_at_Tstar_eval": ece(zte_c[eval_idx] / T_star_val, yte_c[eval_idx]),
        "T_star_full": T_star_full,
        "ece_at_Tstar_full": ece(zte_c / T_star_full, yte_c),
        "body_norm_init": body_norm0,
        "body_norm_end": body_norm(),
    }

    print(f"{args.arm}/{args.optimizer} s{args.seed}  "
          f"loss={m['ep_train_loss'][-1]:.4f} acc={m['ep_test_acc'][-1]:.4f} "
          f"ece={m['ep_test_ece'][-1]:.4f} conf-acc={cal['conf_minus_acc']:+.4f} "
          f"T*={T_star_val:.2f} |body|={body_norm0:.1f}->{cal['body_norm_end']:.1f} "
          f"({time.time() - t0:.1f}s)", flush=True)

    tag = f"e2_{args.arm}_{args.optimizer}_seed{args.seed}"
    save_json(f"{args.out.rstrip('/')}/{tag}.json",
              {"config": {**vars(args), "lr": lr}, "metrics": m, "calibration": cal})


if __name__ == "__main__":
    main()
