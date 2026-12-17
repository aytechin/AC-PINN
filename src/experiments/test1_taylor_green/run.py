"""Test 1: Taylor-Green vortex (2D, decaying, unsteady).

The Taylor-Green vortex has a closed-form solution of the incompressible
Navier-Stokes equations, so it is the theory-validation test: we get clean
relative-L2 error vs. time and a divergence-error vs. eps sweep.

This script trains a baseline AC-PINN (plain, then optionally with adaptive
weighting + eps-continuation) and writes metrics, figures and checkpoints.

Run from the repo root:
    python src/experiments/test1_taylor_green/run.py --quick
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# Make `ac_pinn` and `utils` importable regardless of CWD.
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, SRC)
ROOT = os.path.abspath(os.path.join(SRC, ".."))

from ac_pinn.ac_equations import ScaledPINN, taylor_green, TG_DOMAIN  # noqa: E402
from ac_pinn.continuation import EpsSchedule  # noqa: E402
from ac_pinn.model import MLP  # noqa: E402
from ac_pinn.scaling import scaler_from_bounds  # noqa: E402
from ac_pinn.train import Problem, Trainer, TrainConfig  # noqa: E402
from utils import metrics, plotting  # noqa: E402


# --------------------------------------------------------------------------- #
# Problem definition
# --------------------------------------------------------------------------- #
def build_problem(nu: float, t_max: float, device: str) -> Problem:
    lo, hi = TG_DOMAIN
    dom = torch.tensor([[lo, lo, 0.0], [hi, hi, t_max]])

    def sample_interior(n):
        r = torch.rand(n, 3)
        X = dom[0] + r * (dom[1] - dom[0])
        return X

    def sample_ic(n):
        r = torch.rand(n, 3)
        X = dom[0] + r * (dom[1] - dom[0])
        X[:, 2] = 0.0
        Y = taylor_green(X, nu)
        return X, Y

    def sample_bc(n):
        # four spatial edges, random t; Dirichlet targets from the exact solution
        per = max(1, n // 4)
        r = torch.rand(per, 3)
        X = dom[0] + r * (dom[1] - dom[0])
        edges = []
        for axis, val in [(0, lo), (0, hi), (1, lo), (1, hi)]:
            E = X.clone()
            E[:, axis] = val
            edges.append(E)
        Xb = torch.cat(edges, dim=0)
        Yb = taylor_green(Xb, nu)
        return Xb, Yb

    return Problem(nu=nu, sample_interior=sample_interior,
                   sample_ic=sample_ic, sample_bc=sample_bc)


def build_model(nu: float, t_max: float, device: str, fourier: bool,
                width: int, depth: int) -> ScaledPINN:
    lo, hi = TG_DOMAIN
    in_scaler = scaler_from_bounds([lo, lo, 0.0], [hi, hi, t_max], device)
    # Output scales: velocity ~O(1), pressure ~O(0.5); use generous bounds.
    out_scaler = scaler_from_bounds([-1.0, -1.0, -0.5], [1.0, 1.0, 0.5], device)
    net = MLP(in_dim=3, out_dim=3, width=width, depth=depth,
              fourier=fourier, fourier_features=64, fourier_scale=1.0)
    return ScaledPINN(net, in_scaler, out_scaler).to(device)


# --------------------------------------------------------------------------- #
# Evaluation on a structured space-time grid
# --------------------------------------------------------------------------- #
def eval_grid(model, nu, t, n=100, device="cpu"):
    lo, hi = TG_DOMAIN
    xs = np.linspace(lo, hi, n)
    ys = np.linspace(lo, hi, n)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, t)], axis=1)
    Xt = torch.tensor(pts, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = model(Xt).cpu().numpy()
    exact = taylor_green(Xt, nu).cpu().numpy()
    return X.ravel(), Y.ravel(), pred, exact, Xt


def evaluate(model, nu, t_max, device, outdir, tag=""):
    times = np.linspace(0.0, t_max, 6)
    err_u, err_v, err_p, err_vel, div = [], [], [], [], []
    for t in times:
        x, y, pred, exact, Xt = eval_grid(model, nu, t, n=80, device=device)
        fe = metrics.field_errors(pred, exact)
        err_u.append(fe["u"]); err_v.append(fe["v"]); err_p.append(fe["p"])
        err_vel.append(fe["vel"])
        div.append(metrics.divergence_l2(model, Xt))

    # Field comparison at mid-time
    tmid = float(times[len(times) // 2])
    x, y, pred, exact, _ = eval_grid(model, nu, tmid, n=100, device=device)
    plotting.plot_field_comparison(
        x, y, pred, exact, ["u", "v", "p"],
        os.path.join(outdir, f"fields_t{tmid:.2f}{tag}.png"))

    plotting.plot_error_vs_time(
        times, {"u": err_u, "v": err_v, "p": err_p, "|vel|": err_vel},
        os.path.join(outdir, f"error_vs_time{tag}.png"))

    return {
        "times": times.tolist(),
        "err_u": err_u, "err_v": err_v, "err_p": err_p,
        "err_vel": err_vel, "divergence_rms": div,
        "final_vel_l2": err_vel[-1], "mean_vel_l2": float(np.mean(err_vel)),
        "mean_divergence": float(np.mean(div)),
    }


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fast smoke run")
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--t_max", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1e-3, help="target AC parameter")
    ap.add_argument("--eps_start", type=float, default=1e-1)
    ap.add_argument("--n_stages", type=int, default=4)
    ap.add_argument("--epochs_per_stage", type=int, default=5000)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--fourier", action="store_true")
    ap.add_argument("--no_continuation", action="store_true",
                    help="train at fixed target eps (baseline)")
    ap.add_argument("--no_adaptive", action="store_true")
    ap.add_argument("--eps_sweep", action="store_true",
                    help="also sweep eps to produce error-vs-eps curves")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="",
                    help="write outputs to a sub-folder (keeps canonical results)")
    args = ap.parse_args()

    if args.quick:
        args.epochs_per_stage = 800
        args.n_stages = 2
        args.width = 64
        args.depth = 4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir = os.path.join(ROOT, "paper", "figures", "test1", args.tag)
    rawdir = os.path.join(ROOT, "results", "raw", "test1", args.tag)
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(rawdir, exist_ok=True)
    print(f"device={device}  outdir={outdir}")

    problem = build_problem(args.nu, args.t_max, device)
    model = build_model(args.nu, args.t_max, device, args.fourier, args.width, args.depth)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params}")

    cfg = TrainConfig(
        n_interior=2048 if args.quick else 6000,
        n_ic=512 if args.quick else 1500,
        n_bc=512 if args.quick else 1500,
        lr=1e-3,
        adaptive_weights=not args.no_adaptive,
        log_every=200,
        lbfgs_steps=0 if args.quick else 500,
        device=device,
        seed=args.seed,
    )

    if args.no_continuation:
        schedule = EpsSchedule.constant(args.eps, args.epochs_per_stage * args.n_stages)
    else:
        schedule = EpsSchedule.geometric(args.eps_start, args.eps, args.n_stages,
                                         args.epochs_per_stage)
    print(f"eps schedule: {schedule.values}  ({schedule.total_epochs} epochs)")

    trainer = Trainer(model, problem, cfg)
    t0 = time.time()
    history = trainer.train(schedule)
    train_time = time.time() - t0
    print(f"training done in {train_time:.1f}s")

    plotting.plot_loss_history(history, os.path.join(outdir, "loss_history.png"))
    result = evaluate(model, args.nu, args.t_max, device, outdir)
    result["train_time_s"] = train_time
    result["n_params"] = n_params
    result["eps_target"] = args.eps
    result["config"] = vars(args)

    # Optional eps sweep: fine-tune short runs at each eps from the trained model.
    if args.eps_sweep:
        result["eps_sweep"] = run_eps_sweep(problem, args, device, outdir)

    torch.save(model.state_dict(), os.path.join(rawdir, "model.pt"))
    np.savez(os.path.join(rawdir, "history.npz"), **{k: np.array(v) for k, v in history.items()})
    with open(os.path.join(rawdir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== Test 1 summary ===")
    print(f"final velocity rel-L2 : {result['final_vel_l2']:.3e}")
    print(f"mean  velocity rel-L2 : {result['mean_vel_l2']:.3e}")
    print(f"mean  divergence rms  : {result['mean_divergence']:.3e}")
    print(f"metrics -> {os.path.join(rawdir, 'metrics.json')}")


def run_eps_sweep(problem, args, device, outdir):
    """Train independent short models across a range of eps; report error/divergence."""
    eps_values = np.geomspace(1e-1, 1e-4, 5)
    vel_l2, div_rms = [], []
    for eps in eps_values:
        model = build_model(args.nu, args.t_max, device, args.fourier, args.width, args.depth)
        cfg = TrainConfig(n_interior=4000, n_ic=1000, n_bc=1000, lr=1e-3,
                          adaptive_weights=not args.no_adaptive, log_every=100000,
                          lbfgs_steps=0, device=device, seed=args.seed)
        sched = EpsSchedule.constant(float(eps), 3000)
        Trainer(model, problem, cfg).train(sched)
        res = evaluate(model, args.nu, args.t_max, device, outdir, tag=f"_eps{eps:.0e}")
        vel_l2.append(res["mean_vel_l2"]); div_rms.append(res["mean_divergence"])
        print(f"  eps={eps:.1e}  vel-L2={res['mean_vel_l2']:.3e}  div={res['mean_divergence']:.3e}")
    plotting.plot_eps_sweep(eps_values.tolist(),
                            {"velocity rel-L2": vel_l2, "divergence rms": div_rms},
                            os.path.join(outdir, "error_vs_eps.png"))
    return {"eps": eps_values.tolist(), "vel_l2": vel_l2, "div_rms": div_rms}


if __name__ == "__main__":
    main()
