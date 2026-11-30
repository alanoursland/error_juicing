"""E3 -- optimizer asymmetry and advection vs. diffusion.

SGD vs Adam vs AdamW, same MLP architecture, lr grid (including clearly
separated Adam/AdamW learning rates).

Logs:
  - Per step: rho_step_global, rho_step_row, rho_grad_global, w_norm, loss
  - Per epoch:
      * ep_rho_disp_global, ep_rho_disp_row (and centered version)
      * exact norm-squared transport decomposition (theory.md S4.1):
          ep_dw2_total  = ||W_end||^2 - ||W_start||^2
          ep_adv_epoch  = 2<W_start, dW_ep>,      ep_diff_epoch = ||dW_ep||^2
          ep_adv_steps  = sum_t 2<W_t, dW_t>,     ep_diff_steps = sum_t ||dW_t||^2
      * softmax shift-invariance diagnostic:
          ep_shift_frac       = fraction of ||W||_F^2 in the 1 u^T subspace
          ep_w_norm_centered  = ||W - mean_row(W)||_F
      * ep_train_loss, ep_train_err, ep_test_acc, ep_test_ece, ep_conf_minus_acc

Prediction addressed: P9 and its replacement transport-mechanism analysis.

Usage:
  python src/e3_optimizer.py --optimizer adam --lr 3e-4 --seed 0 --out results/e3/
"""

import argparse
import time

import torch
import torch.nn.functional as F

from common import (
    MLP,
    center_rows,
    ece,
    mean_conf_minus_acc,
    mnist_tensors,
    norm_sq_decomposition,
    r5,
    rho_global,
    rho_row,
    save_json,
    set_seed,
    shift_fraction,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--out", default="results/e3/")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    dev = torch.device(args.device)

    xtr, ytr = mnist_tensors(train=True)
    xte, yte = mnist_tensors(train=False)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    xte, yte = xte.to(dev), yte.to(dev)
    n = len(xtr)

    model = MLP(hidden=args.hidden).to(dev)
    opt = {
        "sgd": lambda p: torch.optim.SGD(p, lr=args.lr),
        "adam": lambda p: torch.optim.Adam(p, lr=args.lr),
        "adamw": lambda p: torch.optim.AdamW(p, lr=args.lr),  # default wd 0.01
    }[args.optimizer](model.parameters())
    W = model.head.weight

    m = {k: [] for k in [
        "rho_step_global", "rho_step_row", "rho_step_centered", "rho_grad_global",
        "w_norm", "loss",
        "ep_train_loss", "ep_train_err", "ep_test_acc",                  # per epoch
        "ep_test_ece", "ep_conf_minus_acc",
        "ep_rho_disp_global", "ep_rho_disp_row", "ep_rho_disp_centered",
        "ep_dw2_total", "ep_adv_epoch", "ep_diff_epoch",
        "ep_adv_steps", "ep_diff_steps",
        "ep_dw2_centered", "ep_adv_epoch_centered", "ep_diff_epoch_centered",
        "ep_adv_steps_centered", "ep_diff_steps_centered",
        "ep_shift_frac", "ep_w_norm_centered",
    ]}
    t0 = time.time()

    for epoch in range(args.epochs):
        W_start = W.detach().clone()
        adv_steps_sum = torch.zeros((), device=dev)
        diff_steps_sum = torch.zeros((), device=dev)
        adv_steps_cen_sum = torch.zeros((), device=dev)
        diff_steps_cen_sum = torch.zeros((), device=dev)
        rsg_buf, rsr_buf, rsc_buf, rgg_buf, wn_buf, ls_buf = [], [], [], [], [], []
        perm = torch.randperm(n).to(dev)
        model.train()
        for i in range(0, n - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            loss.backward()
            W_before = W.detach().clone()
            G = W.grad.detach()
            gden = (G * G).sum().clamp(min=1e-30)
            cg = (G * W_before).sum() / W_before.norm()
            rgg_buf.append(cg * cg / gden)
            opt.step()
            dW = W.detach() - W_before
            adv_steps_sum = adv_steps_sum + 2.0 * (W_before * dW).sum()
            diff_steps_sum = diff_steps_sum + (dW * dW).sum()
            dden = (dW * dW).sum().clamp(min=1e-30)
            cd = (dW * W_before).sum() / W_before.norm()
            rsg_buf.append(cd * cd / dden)
            Wc_before = W_before - W_before.mean(dim=0, keepdim=True)
            dWc = dW - dW.mean(dim=0, keepdim=True)
            adv_steps_cen_sum = adv_steps_cen_sum + 2.0 * (Wc_before * dWc).sum()
            diff_steps_cen_sum = diff_steps_cen_sum + (dWc * dWc).sum()
            ddenc = (dWc * dWc).sum().clamp(min=1e-30)
            cdc = (dWc * Wc_before).sum() / Wc_before.norm()
            rsc_buf.append(cdc * cdc / ddenc)
            Wn = W_before / W_before.norm(dim=1, keepdim=True)
            cr = (dW * Wn).sum(dim=1)
            rsr_buf.append((cr * cr).sum() / dden)
            wn_buf.append(W.detach().norm())
            ls_buf.append(loss.detach())
        m["rho_grad_global"].extend(r5(x) for x in torch.stack(rgg_buf).cpu().tolist())
        m["rho_step_global"].extend(r5(x) for x in torch.stack(rsg_buf).cpu().tolist())
        m["rho_step_row"].extend(r5(x) for x in torch.stack(rsr_buf).cpu().tolist())
        m["rho_step_centered"].extend(r5(x) for x in torch.stack(rsc_buf).cpu().tolist())
        m["w_norm"].extend(r5(x) for x in torch.stack(wn_buf).cpu().tolist())
        m["loss"].extend(r5(x) for x in torch.stack(ls_buf).cpu().tolist())
        adv_steps_sum = float(adv_steps_sum.cpu())
        diff_steps_sum = float(diff_steps_sum.cpu())
        adv_steps_cen_sum = float(adv_steps_cen_sum.cpu())
        diff_steps_cen_sum = float(diff_steps_cen_sum.cpu())

        dWe = W.detach() - W_start
        tot_e, adv_e, diff_e = norm_sq_decomposition(W_start, dWe)
        Wc_start, dWce = center_rows(W_start), center_rows(dWe)
        tot_ec, adv_ec, diff_ec = norm_sq_decomposition(Wc_start, dWce)
        m["ep_rho_disp_global"].append(r5(rho_global(dWe, W_start)))
        m["ep_rho_disp_row"].append(r5(rho_row(dWe, W_start)))
        m["ep_rho_disp_centered"].append(r5(rho_global(dWce, Wc_start)))
        m["ep_dw2_total"].append(r5(tot_e))
        m["ep_adv_epoch"].append(r5(adv_e))
        m["ep_diff_epoch"].append(r5(diff_e))
        m["ep_adv_steps"].append(r5(adv_steps_sum))
        m["ep_diff_steps"].append(r5(diff_steps_sum))
        m["ep_dw2_centered"].append(r5(tot_ec))
        m["ep_adv_epoch_centered"].append(r5(adv_ec))
        m["ep_diff_epoch_centered"].append(r5(diff_ec))
        m["ep_adv_steps_centered"].append(r5(adv_steps_cen_sum))
        m["ep_diff_steps_centered"].append(r5(diff_steps_cen_sum))
        m["ep_shift_frac"].append(r5(shift_fraction(W)))
        m["ep_w_norm_centered"].append(r5(float(center_rows(W.detach()).norm())))

        model.eval()
        with torch.no_grad():
            ztr = torch.cat([model(xtr[j:j + 4096]) for j in range(0, n, 4096)])
            zte = torch.cat([model(xte[j:j + 4096]) for j in range(0, len(xte), 4096)])
        m["ep_train_loss"].append(r5(float(F.cross_entropy(ztr, ytr))))
        m["ep_train_err"].append(r5(float((ztr.argmax(1) != ytr).float().mean())))
        m["ep_test_acc"].append(r5(float((zte.argmax(1) == yte).float().mean())))
        m["ep_test_ece"].append(r5(ece(zte, yte)))
        m["ep_conf_minus_acc"].append(r5(mean_conf_minus_acc(zte, yte)))

    q = args.epochs // 4
    print(f"{args.optimizer:<5} lr={args.lr:<7g} s{args.seed}  "
          f"err={m['ep_train_err'][-1]:.5f} rho_d={sum(m['ep_rho_disp_global'][-q:])/q:.3f} "
          f"dw2={sum(m['ep_dw2_total'][-q:])/q:+.3f} "
          f"adv_s={sum(m['ep_adv_steps'][-q:])/q:+.3f} diff_s={sum(m['ep_diff_steps'][-q:])/q:+.3f} "
          f"adv_e={sum(m['ep_adv_epoch'][-q:])/q:+.3f} diff_e={sum(m['ep_diff_epoch'][-q:])/q:+.3f} "
          f"shift={m['ep_shift_frac'][-1]:.4f} ({time.time() - t0:.1f}s)", flush=True)

    tag = f"e3_{args.optimizer}_lr{args.lr:g}_seed{args.seed}"
    save_json(f"{args.out.rstrip('/')}/{tag}.json",
              {"config": vars(args), "metrics": m})


if __name__ == "__main__":
    main()
