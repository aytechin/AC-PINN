"""Revision sweep for Test 1 (Taylor-Green vortex).

Same protocol as sweep.py (fixed eps, 4000 Adam + 200 L-BFGS, 3 seeds), with
three changes requested in the review:

  * eps = 0 is included.  The residual  eps p_t + div u  then reduces to the
    plain divergence constraint, i.e. the conventional incompressible PINN,
    trained under exactly the same conditions as the AC-PINN.
  * every trained model is saved, so that the a posteriori quantities of
    Theorem 4 (residual integrals, Gronwall constant, boundary misfit) can be
    evaluated afterwards on an independent quadrature grid (apost_eval.py);
  * the random seed is set before the network is initialised, so each run is
    reproducible on its own, and the wall time and the loss history of every
    run are recorded.

Run from the repo root:
    python src/experiments/test1_taylor_green/sweep_rev.py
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
from ac_pinn.train import Trainer, TrainConfig  # noqa: E402
from run import build_problem, build_model  # noqa: E402
from sweep import eval_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, nargs="+",
                    default=[1e-1, 2.512e-2, 6.31e-3, 1.585e-3, 3.98e-4, 1e-4, 0.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--lbfgs_steps", type=int, default=200)
    ap.add_argument("--n_interior", type=int, default=4000)
    ap.add_argument("--n_ic", type=int, default=1200)
    ap.add_argument("--n_bc", type=int, default=1200)
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--t_max", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--w_cont_inv_eps", action="store_true",
                    help="weight the continuity residual by 1/eps (Theorem 4)")
    ap.add_argument("--out", type=str, default="sweep_rev")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rawdir = os.path.join(ROOT, "results", "raw", "test1", args.out)
    os.makedirs(os.path.join(rawdir, "models"), exist_ok=True)
    problem = build_problem(args.nu, args.t_max, device)
    out_json = os.path.join(rawdir, "results.json")
    rows = json.load(open(out_json))["rows"] if os.path.exists(out_json) else []
    done = {(r["eps"], r["seed"]) for r in rows}

    t_start = time.time()
    for eps in args.eps:
        for seed in args.seeds:
            if (float(eps), seed) in done:
                continue
            torch.manual_seed(seed); np.random.seed(seed)
            model = build_model(args.nu, args.t_max, device, False,
                                args.width, args.depth)
            cfg = TrainConfig(n_interior=args.n_interior, n_ic=args.n_ic,
                              n_bc=args.n_bc, lr=1e-3, adaptive_weights=True,
                              log_every=100, lbfgs_steps=args.lbfgs_steps,
                              device=device, seed=seed,
                              cont_weight=(1.0 / eps if (args.w_cont_inv_eps and eps > 0)
                                           else 1.0))
            tr = Trainer(model, problem, cfg)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            hist = tr.train(EpsSchedule.constant(float(eps), args.epochs))
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            vel, div = eval_metrics(model, args.nu, args.t_max, device)
            name = f"eps{eps:.3e}_seed{seed}.pt"
            torch.save(model.state_dict(), os.path.join(rawdir, "models", name))
            rows.append({"eps": float(eps), "seed": seed, "vel_rel_l2": vel,
                         "div_rms": div, "train_time_s": dt, "model": name,
                         "w_ic": tr.weights.ic, "w_bc": tr.weights.bc,
                         "hist_epoch": hist["epoch"], "hist_pde": hist["pde"],
                         "hist_ic": hist["ic"], "hist_bc": hist["bc"]})
            print(f"eps={eps:.2e} seed={seed} vel={vel:.3e} div={div:.3e} "
                  f"time={dt:.0f}s  [{time.time()-t_start:.0f}s]", flush=True)
            with open(out_json, "w") as f:
                json.dump({"rows": rows, "config": vars(args)}, f)

    print("\n   eps      vel mean +- std        div mean +- std     time [s]")
    for eps in args.eps:
        sel = [r for r in rows if r["eps"] == float(eps)]
        v = [r["vel_rel_l2"] for r in sel]; d = [r["div_rms"] for r in sel]
        tt = [r["train_time_s"] for r in sel]
        print(f"{eps:9.2e}  {np.mean(v):.3e} +- {np.std(v):.1e}   "
              f"{np.mean(d):.3e} +- {np.std(d):.1e}   {np.mean(tt):6.0f}")


if __name__ == "__main__":
    main()
