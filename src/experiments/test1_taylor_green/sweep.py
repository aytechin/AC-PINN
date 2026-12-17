"""Publication-grade epsilon-sweep for Test 1 (Taylor-Green vortex).

Trains several independent fixed-epsilon models *per* epsilon value, across
multiple random seeds, with a longer Adam budget plus an L-BFGS polish, then
aggregates mean +/- std of the velocity relative-L2 error and the RMS divergence.
Produces an error-bar curve suitable for the paper.

This isolates the artificial-compressibility trade-off cleanly: unlike the quick
sweep baked into run.py (single seed, 3000 epochs), here each point is a converged
average so the small-epsilon tail is no longer dominated by optimisation noise.

Run from the repo root:
    python src/experiments/test1_taylor_green/sweep.py                 # full
    python src/experiments/test1_taylor_green/sweep.py --quick         # smoke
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
ROOT = os.path.abspath(os.path.join(SRC, ".."))

from ac_pinn.continuation import EpsSchedule  # noqa: E402
from ac_pinn.train import Trainer, TrainConfig  # noqa: E402
from utils import metrics  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reuse the exact problem/model/eval definitions from the main experiment.
sys.path.insert(0, os.path.dirname(__file__))
from run import build_problem, build_model, eval_grid  # noqa: E402


def eval_metrics(model, nu, t_max, device, n_times=6, grid=80):
    """Mean velocity rel-L2 and mean RMS divergence over the time window
    (no figures written)."""
    times = np.linspace(0.0, t_max, n_times)
    vel, div = [], []
    for t in times:
        _, _, pred, exact, Xt = eval_grid(model, nu, t, n=grid, device=device)
        vel.append(metrics.field_errors(pred, exact)["vel"])
        div.append(metrics.divergence_l2(model, Xt))
    return float(np.mean(vel)), float(np.mean(div))


def train_one(problem, args, eps, seed, device):
    model = build_model(args.nu, args.t_max, device, args.fourier, args.width, args.depth)
    cfg = TrainConfig(
        n_interior=args.n_interior, n_ic=args.n_ic, n_bc=args.n_bc, lr=1e-3,
        adaptive_weights=not args.no_adaptive, log_every=10**9,   # silent
        lbfgs_steps=args.lbfgs_steps, device=device, seed=seed,
    )
    sched = EpsSchedule.constant(float(eps), args.epochs)
    Trainer(model, problem, cfg).train(sched)
    return eval_metrics(model, args.nu, args.t_max, device)


def plot_sweep(eps, vel_mean, vel_std, div_mean, div_std, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.errorbar(eps, vel_mean, yerr=vel_std, marker="o", capsize=3, lw=1.5,
                label="velocity rel-$L_2$")
    ax.errorbar(eps, div_mean, yerr=div_std, marker="s", capsize=3, lw=1.5,
                label="RMS divergence")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"artificial compressibility $\varepsilon$")
    ax.set_ylabel("error")
    ax.set_title(r"Test 1: error vs. $\varepsilon$ (mean $\pm$ std over seeds)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--t_max", type=float, default=1.0)
    ap.add_argument("--n_eps", type=int, default=6)
    ap.add_argument("--eps_hi", type=float, default=1e-1)
    ap.add_argument("--eps_lo", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=6000)
    ap.add_argument("--lbfgs_steps", type=int, default=300)
    ap.add_argument("--n_interior", type=int, default=5000)
    ap.add_argument("--n_ic", type=int, default=1200)
    ap.add_argument("--n_bc", type=int, default=1200)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--fourier", action="store_true")
    ap.add_argument("--no_adaptive", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.n_eps, args.seeds, args.epochs, args.lbfgs_steps = 3, [0, 1], 800, 0
        args.n_interior, args.width, args.depth = 2048, 64, 4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir = os.path.join(ROOT, "paper", "figures", "test1")
    rawdir = os.path.join(ROOT, "results", "raw", "test1")
    os.makedirs(outdir, exist_ok=True); os.makedirs(rawdir, exist_ok=True)

    eps_values = np.geomspace(args.eps_hi, args.eps_lo, args.n_eps)
    problem = build_problem(args.nu, args.t_max, device)
    n_models = len(eps_values) * len(args.seeds)
    print(f"device={device}  eps points={list(np.round(eps_values,6))}  "
          f"seeds={args.seeds}  epochs={args.epochs}(+{args.lbfgs_steps} LBFGS)  "
          f"=> {n_models} models")

    t0 = time.time()
    per_eps = {}   # eps -> {"vel":[...seeds], "div":[...seeds]}
    for eps in eps_values:
        vels, divs = [], []
        for seed in args.seeds:
            v, d = train_one(problem, args, eps, seed, device)
            vels.append(v); divs.append(d)
            print(f"  eps={eps:.2e} seed={seed}  vel_l2={v:.3e}  div={d:.3e}  "
                  f"[{time.time()-t0:.0f}s]")
        per_eps[float(eps)] = {"vel": vels, "div": divs}

    vel_mean = [float(np.mean(per_eps[float(e)]["vel"])) for e in eps_values]
    vel_std = [float(np.std(per_eps[float(e)]["vel"])) for e in eps_values]
    div_mean = [float(np.mean(per_eps[float(e)]["div"])) for e in eps_values]
    div_std = [float(np.std(per_eps[float(e)]["div"])) for e in eps_values]

    plot_sweep(eps_values, vel_mean, vel_std, div_mean, div_std,
               os.path.join(outdir, "error_vs_eps.png"))

    result = {
        "eps": eps_values.tolist(), "seeds": args.seeds, "epochs": args.epochs,
        "lbfgs_steps": args.lbfgs_steps,
        "vel_mean": vel_mean, "vel_std": vel_std,
        "div_mean": div_mean, "div_std": div_std,
        "per_eps": per_eps, "runtime_s": time.time() - t0,
        "config": vars(args),
    }
    with open(os.path.join(rawdir, "eps_sweep.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n=== eps sweep ({time.time()-t0:.0f}s, {n_models} models) ===")
    print(f"{'eps':>10} {'vel_l2 mean+/-std':>22} {'div mean+/-std':>22}")
    for e, vm, vs, dm, ds in zip(eps_values, vel_mean, vel_std, div_mean, div_std):
        print(f"{e:10.2e} {vm:10.3e} +/- {vs:8.1e}   {dm:10.3e} +/- {ds:8.1e}")
    print(f"\nfigure -> {os.path.join(outdir, 'error_vs_eps.png')}")
    print(f"data   -> {os.path.join(rawdir, 'eps_sweep.json')}")


if __name__ == "__main__":
    main()
