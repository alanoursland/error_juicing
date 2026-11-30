"""E2b follow-up -- exact term-by-term SAE endpoint norm-matching & 2x2 probe ablation.

1. Trains the two unconstrained baselines (Adam lr=1e-3, SGD lr=0.01) and the two
   converged constrained arms (Adam lr=1e-3, SGD lr=0.003) on seeds {1, 2, 3}
   in parallel across CPU workers (threads=1 per worker to avoid OpenMP overhead).
2. Evaluates exact mean per-batch loss components (total, LSE, var, tc) of the
   frozen unconstrained Adam and SGD endpoints at:
     - native final norms (~1477 for Adam, ~335 for SGD),
     - common norm = initialization norm (~4.6),
     - common norm = SGD's final norm (rescaling Adam down to SGD's norm),
     - common norm = Adam's final norm (rescaling SGD up to Adam's norm),
   and compares the exact variance-term change against the asymptotic -2K log(alpha).
3. Runs a full 2x2 linear-probe ablation (raw vs. z-score standardized x 20-ep Adam
   vs. converged L-BFGS) to separate feature normalization from probe optimization.

Usage:
  python src/e2b_endpoint_rescale.py --out results/e2b/endpoint_rescale.json
"""

import argparse
import concurrent.futures
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import r5, save_json, set_seed
from e2b_sae import combined_loss, mnist_raw, probe_accuracy_raw, probe_accuracy_standardized


def probe_adam(feats_tr, ytr, feats_te, yte, standardize=False, epochs=20):
    ftr = feats_tr.detach().float()
    fte = feats_te.detach().float()
    if standardize:
        mu = ftr.mean(dim=0, keepdim=True)
        sd = ftr.std(dim=0, keepdim=True).clamp(min=1e-6)
        ftr = (ftr - mu) / sd
        fte = (fte - mu) / sd
    return probe_accuracy_raw(ftr, ytr, fte, yte, epochs=epochs)


def probe_lbfgs(feats_tr, ytr, feats_te, yte, standardize=True, l2=1e-4):
    ftr = feats_tr.detach().float()
    fte = feats_te.detach().float()
    if standardize:
        return probe_accuracy_standardized(ftr, ytr, fte, yte, l2=l2)
    torch.manual_seed(0)
    probe = nn.Linear(ftr.shape[1], 10).to(ftr.device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    opt = torch.optim.LBFGS(probe.parameters(), lr=1.0, max_iter=200,
                            max_eval=250, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(probe(ftr), ytr) + 0.5 * l2 * (probe.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return float((probe(fte).argmax(1) == yte).float().mean())


def train_sae_worker(job):
    arm, optimizer, lr, seed, epochs, batch, hidden = job
    torch.set_num_threads(1)
    set_seed(seed)
    dev = torch.device("cpu")
    xtr, ytr, xte, yte = mnist_raw(dev)
    n = len(xtr)
    enc = nn.Linear(784, hidden).to(dev)
    opt = (torch.optim.SGD(enc.parameters(), lr=lr) if optimizer == "sgd"
           else torch.optim.Adam(enc.parameters(), lr=lr))

    def wb_norm():
        return float((enc.weight.detach().norm() ** 2 + enc.bias.detach().norm() ** 2).sqrt())

    norm0 = wb_norm()

    @torch.no_grad()
    def project():
        s = norm0 / (enc.weight.norm() ** 2 + enc.bias.norm() ** 2).sqrt()
        enc.weight.mul_(s)
        enc.bias.mul_(s)

    t0 = time.time()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n - batch + 1, batch):
            x = xtr[perm[i:i + batch]]
            opt.zero_grad()
            a = F.relu(enc(x))
            total, _, _, _ = combined_loss(a)
            total.backward()
            opt.step()
            if arm == "constrained":
                project()
    return (arm, optimizer, seed, enc.weight.detach().clone(), enc.bias.detach().clone(),
            norm0, wb_norm(), time.time() - t0)


@torch.no_grad()
def eval_terms_at_norm(W_raw, b_raw, target_norm, xtr, batch=128, eval_seed=0):
    cur_norm = float((W_raw.norm() ** 2 + b_raw.norm() ** 2).sqrt())
    alpha = target_norm / cur_norm
    W = W_raw * alpha
    b = b_raw * alpha
    n = len(xtr)
    gen = torch.Generator(device="cpu").manual_seed(eval_seed)
    perm = torch.randperm(n, generator=gen)
    sums = torch.zeros(4)
    near_floor_sum = 0.0
    zero_var_sum = 0.0
    nb = 0
    for i in range(0, n - batch + 1, batch):
        x = xtr[perm[i:i + batch]]
        a = F.relu(F.linear(x, W, b))
        tot, lse, var, tc = combined_loss(a)
        sums[0] += tot
        sums[1] += lse
        sums[2] += var
        sums[3] += tc
        v = a.var(dim=0)
        near_floor_sum += float((v < 1e-4).sum())
        zero_var_sum += float((v == 0).sum())
        nb += 1
    means = (sums / nb).tolist()
    return {
        "norm": r5(target_norm),
        "alpha": r5(alpha),
        "total": r5(means[0]),
        "lse": r5(means[1]),
        "var": r5(means[2]),
        "tc": r5(means[3]),
        "mean_units_var_lt_1e-4": r5(near_floor_sum / nb),
        "mean_units_var_zero": r5(zero_var_sum / nb),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/e2b/endpoint_rescale.json")
    args = ap.parse_args()

    t0 = time.time()
    jobs = []
    for s in args.seeds:
        jobs.append(("baseline", "adam", 1e-3, s, args.epochs, args.batch, args.hidden))
        jobs.append(("baseline", "sgd", 0.01, s, args.epochs, args.batch, args.hidden))
        jobs.append(("constrained", "adam", 1e-3, s, args.epochs, args.batch, args.hidden))
        jobs.append(("constrained", "sgd", 0.003, s, args.epochs, args.batch, args.hidden))

    trained = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for arm, opt_name, s, W, b, n0, n_end, dt in ex.map(train_sae_worker, jobs):
            trained[(arm, opt_name, s)] = (W, b, n0, n_end)
            print(f"trained {arm}/{opt_name} s{s}: |Wb|={n_end:.1f} ({dt:.1f}s)", flush=True)
    print(f"All 12 SAE trainings done in {time.time() - t0:.1f}s; running eval + 2x2 probes...", flush=True)

    torch.set_num_threads(4)
    dev = torch.device("cpu")
    xtr, ytr, xte, yte = mnist_raw(dev)

    per_seed = []
    probes_all = {k: [] for k in ["base_adam", "base_sgd", "cons_adam", "cons_sgd"]}

    for s in args.seeds:
        W_ba, b_ba, n0_a, n_ba = trained[("baseline", "adam", s)]
        W_bs, b_bs, n0_s, n_bs = trained[("baseline", "sgd", s)]
        W_ca, b_ca, _, _ = trained[("constrained", "adam", s)]
        W_cs, b_cs, _, _ = trained[("constrained", "sgd", s)]

        ba_native = eval_terms_at_norm(W_ba, b_ba, n_ba, xtr, args.batch)
        bs_native = eval_terms_at_norm(W_bs, b_bs, n_bs, xtr, args.batch)
        ba_at_sgd = eval_terms_at_norm(W_ba, b_ba, n_bs, xtr, args.batch)
        bs_at_adam = eval_terms_at_norm(W_bs, b_bs, n_ba, xtr, args.batch)
        ba_at_init = eval_terms_at_norm(W_ba, b_ba, n0_a, xtr, args.batch)
        bs_at_init = eval_terms_at_norm(W_bs, b_bs, n0_s, xtr, args.batch)

        K = args.hidden
        asymp_adam_to_sgd = -2 * K * math.log(n_bs / n_ba)
        exact_adam_to_sgd = ba_at_sgd["var"] - ba_native["var"]
        asymp_sgd_to_adam = -2 * K * math.log(n_ba / n_bs)
        exact_sgd_to_adam = bs_at_adam["var"] - bs_native["var"]

        per_seed.append({
            "seed": s,
            "norm_init": r5(n0_a),
            "norm_base_adam": r5(n_ba),
            "norm_base_sgd": r5(n_bs),
            "base_adam_native": ba_native,
            "base_sgd_native": bs_native,
            "base_adam_at_sgd_norm": ba_at_sgd,
            "base_sgd_at_adam_norm": bs_at_adam,
            "base_adam_at_init_norm": ba_at_init,
            "base_sgd_at_init_norm": bs_at_init,
            "delta_var_adam_to_sgd_exact": r5(exact_adam_to_sgd),
            "delta_var_adam_to_sgd_asymp": r5(asymp_adam_to_sgd),
            "delta_var_sgd_to_adam_exact": r5(exact_sgd_to_adam),
            "delta_var_sgd_to_adam_asymp": r5(asymp_sgd_to_adam),
        })

        for key, (W, b) in [("base_adam", (W_ba, b_ba)), ("base_sgd", (W_bs, b_bs)),
                            ("cons_adam", (W_ca, b_ca)), ("cons_sgd", (W_cs, b_cs))]:
            with torch.no_grad():
                ftr = F.relu(F.linear(xtr, W, b))
                fte = F.relu(F.linear(xte, W, b))
            probes_all[key].append({
                "seed": s,
                "raw_adam": r5(probe_adam(ftr, ytr, fte, yte, standardize=False)),
                "std_adam": r5(probe_adam(ftr, ytr, fte, yte, standardize=True)),
                "raw_lbfgs": r5(probe_lbfgs(ftr, ytr, fte, yte, standardize=False)),
                "std_lbfgs": r5(probe_lbfgs(ftr, ytr, fte, yte, standardize=True)),
            })
        print(f"eval + probes seed {s} done ({time.time() - t0:.1f}s)", flush=True)

    def m_std(vals):
        return r5(float(np.mean(vals))), r5(float(np.std(vals)))

    print("\n=== Exact term-by-term rescaling (3-seed mean) ===")
    for label, key in [
        ("Base Adam (native ~1477)", "base_adam_native"),
        ("Base SGD  (native ~335) ", "base_sgd_native"),
        ("Base Adam @ SGD norm    ", "base_adam_at_sgd_norm"),
        ("Base SGD  @ Adam norm   ", "base_sgd_at_adam_norm"),
        ("Base Adam @ init ~4.6   ", "base_adam_at_init_norm"),
        ("Base SGD  @ init ~4.6   ", "base_sgd_at_init_norm"),
    ]:
        tot = np.mean([r[key]["total"] for r in per_seed])
        lse = np.mean([r[key]["lse"] for r in per_seed])
        var = np.mean([r[key]["var"] for r in per_seed])
        tc = np.mean([r[key]["tc"] for r in per_seed])
        nf = np.mean([r[key]["mean_units_var_lt_1e-4"] for r in per_seed])
        print(f"{label}  total={tot:8.2f}  lse={lse:7.2f}  var={var:8.2f}  tc={tc:6.2f}  var<1e-4:{nf:.2f}")

    gap_native = np.mean([r["base_sgd_native"]["total"] - r["base_adam_native"]["total"] for r in per_seed])
    gap_at_sgd = np.mean([r["base_sgd_native"]["total"] - r["base_adam_at_sgd_norm"]["total"] for r in per_seed])
    gap_at_adam = np.mean([r["base_sgd_at_adam_norm"]["total"] - r["base_adam_native"]["total"] for r in per_seed])
    gap_at_init = np.mean([r["base_sgd_at_init_norm"]["total"] - r["base_adam_at_init_norm"]["total"] for r in per_seed])
    print(f"\nSGD - Adam total gap: native={gap_native:+.2f}, @SGD_norm={gap_at_sgd:+.2f}, "
          f"@Adam_norm={gap_at_adam:+.2f}, @init_norm={gap_at_init:+.2f}")
    print(f"Adam->SGD var shift: exact={np.mean([r['delta_var_adam_to_sgd_exact'] for r in per_seed]):+.2f}, "
          f"asymp={np.mean([r['delta_var_adam_to_sgd_asymp'] for r in per_seed]):+.2f}")
    print(f"SGD->Adam var shift: exact={np.mean([r['delta_var_sgd_to_adam_exact'] for r in per_seed]):+.2f}, "
          f"asymp={np.mean([r['delta_var_sgd_to_adam_asymp'] for r in per_seed]):+.2f}")

    print("\n=== 2x2 Linear Probe Ablation (3-seed mean) ===")
    print(f"{'arm':<12}{'raw_adam':>10}{'std_adam':>10}{'raw_lbfgs':>10}{'std_lbfgs':>10}")
    probe_summary = {}
    for key in ["base_adam", "base_sgd", "cons_adam", "cons_sgd"]:
        row = {}
        for col in ["raw_adam", "std_adam", "raw_lbfgs", "std_lbfgs"]:
            mu, sd = m_std([p[col] for p in probes_all[key]])
            row[col] = {"mean": mu, "std": sd}
        probe_summary[key] = row
        print(f"{key:<12}{row['raw_adam']['mean']:10.4f}{row['std_adam']['mean']:10.4f}"
              f"{row['raw_lbfgs']['mean']:10.4f}{row['std_lbfgs']['mean']:10.4f}")

    save_json(args.out, {
        "config": vars(args),
        "per_seed": per_seed,
        "probes_per_seed": probes_all,
        "probe_summary": probe_summary,
    })
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
