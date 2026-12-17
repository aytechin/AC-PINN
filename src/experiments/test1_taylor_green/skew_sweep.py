"""Energy-consistency study on the Taylor-Green vortex.

Compares the standard convective form  (u.grad)u  with Temam's skew-symmetric
form  (u.grad)u + 0.5 (div u) u  inside the artificial-compressibility residual,
across a range of eps and several random seeds.  For every trained model we
report

  * the mean relative-L2 velocity error against the exact solution,
  * the RMS velocity divergence,
  * the spurious energy source S = 0.5 int (div u)|u|^2, which theory predicts
    is O(eps) for the standard form and identically zero for the skew form,
  * the residual of the augmented energy budget under the appropriate identity.

Run from the repo root:
    python src/experiments/test1_taylor_green/skew_sweep.py --epochs 3000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(SRC, ".."))

from ac_pinn.continuation import EpsSchedule  # noqa: E402
from ac_pinn.ac_equations import taylor_green, TG_DOMAIN  # noqa: E402
from ac_pinn.train import Trainer, TrainConfig  # noqa: E402
from utils import metrics  # noqa: E402
from utils.energy import energy_budget  # noqa: E402
import run as tg  # noqa: E402


def quick_eval(model, nu, t_max, device, n=80, n_times=6):
    times = np.linspace(0.0, t_max, n_times)
    errs, divs = [], []
    for t in times:
        _, _, pred, exact, Xt = tg.eval_grid(model, nu, float(t), n=n, device=device)
        errs.append(metrics.field_errors(pred, exact)["vel"])
        divs.append(metrics.divergence_l2(model, Xt))
    return float(np.mean(errs)), float(np.mean(divs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--lbfgs", type=int, default=200)
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--t_max", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--eps", type=float, nargs="+", default=[1e-1, 1e-2, 1e-3])
    ap.add_argument("--out", type=str, default="skew_sweep.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rawdir = os.path.join(ROOT, "results", "raw", "test1")
    os.makedirs(rawdir, exist_ok=True)
    problem = tg.build_problem(args.nu, args.t_max, device)

    rows = []
    t_start = time.time()
    for eps in args.eps:
        for skew in [False, True]:
            for seed in args.seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                model = tg.build_model(args.nu, args.t_max, device, False,
                                       args.width, args.depth)
                cfg = TrainConfig(n_interior=6000, n_ic=1500, n_bc=1500, lr=1e-3,
                                  adaptive_weights=True, log_every=10 ** 9,
                                  lbfgs_steps=args.lbfgs, device=device,
                                  seed=seed, skew=skew)
                t0 = time.time()
                Trainer(model, problem, cfg).train(
                    EpsSchedule.constant(float(eps), args.epochs))
                dt = time.time() - t0

                err, div = quick_eval(model, args.nu, args.t_max, device)
                budgets = [energy_budget(model, t, float(eps), args.nu, n=96,
                                         nb=256, device=device)
                           for t in np.linspace(0.05, args.t_max, 5)]
                key = "rel_imbalance_skew" if skew else "rel_imbalance_std"
                row = {
                    "eps": float(eps), "skew": bool(skew), "seed": int(seed),
                    "vel_rel_l2": err, "div_rms": div,
                    "rel_spurious": float(np.mean([b["rel_spurious"] for b in budgets])),
                    "spurious": float(np.mean([abs(b["spurious"]) for b in budgets])),
                    "dissipation": float(np.mean([b["dissipation"] for b in budgets])),
                    "rel_imbalance": float(np.mean([b[key] for b in budgets])),
                    "train_time_s": dt,
                }
                rows.append(row)
                print(f"eps={eps:.1e} skew={int(skew)} seed={seed}  "
                      f"vel={err:.3e} div={div:.3e} "
                      f"|S|/D={row['rel_spurious']:.3e} "
                      f"imb={row['rel_imbalance']:.3e}  ({dt:.0f}s)", flush=True)

    out = os.path.join(rawdir, args.out)
    with open(out, "w") as f:
        json.dump({"rows": rows, "config": vars(args),
                   "total_time_s": time.time() - t_start}, f, indent=2)
    print(f"\nwrote {out}  ({time.time() - t_start:.0f}s total)")

    # summary table
    print("\n  eps      form      vel rel-L2         RMS div            |S|/D")
    for eps in args.eps:
        for skew in [False, True]:
            sel = [r for r in rows if r["eps"] == eps and r["skew"] == skew]
            if not sel:
                continue
            f = lambda k: (np.mean([r[k] for r in sel]), np.std([r[k] for r in sel]))
            ev, es = f("vel_rel_l2"); dv, ds = f("div_rms"); sv, ss = f("rel_spurious")
            print(f"{eps:8.1e}  {'skew' if skew else 'std ':4s}  "
                  f"{ev:.2e}+-{es:.1e}  {dv:.2e}+-{ds:.1e}  {sv:.2e}+-{ss:.1e}")


if __name__ == "__main__":
    main()
