"""Test 2: Lid-driven cavity (2D, unsteady transient -> statistically steady).

Classical benchmark on the unit square [0,1]^2. The top lid moves with u=1, all
other walls are no-slip. Starting from rest, the AC-PINN evolves the flow toward
the steady state, which we compare against the Ghia et al. (1982) centerline
profiles. Re = 1/nu (U=L=1).

Pressure is defined only up to a constant, so we pin p=0 at the bottom-left corner
across all times to fix the gauge.

Run from the repo root:
    python src/experiments/test2_lid_driven_cavity/run.py --quick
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

from ac_pinn.ac_equations import ScaledPINN  # noqa: E402
from ac_pinn.continuation import EpsSchedule  # noqa: E402
from ac_pinn.model import MLP  # noqa: E402
from ac_pinn.scaling import scaler_from_bounds  # noqa: E402
from ac_pinn.train import Problem, Trainer, TrainConfig  # noqa: E402
from utils import plotting  # noqa: E402
import ghia1982 as ghia  # noqa: E402
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _lid_velocity(x, sharpness=50.0):
    """Smoothed lid profile: 1 in the interior, tapering to 0 at the corners to
    soften the corner singularities that otherwise wreck PINN training."""
    return torch.tanh(sharpness * x) * torch.tanh(sharpness * (1 - x))


def build_problem(nu: float, t_max: float, adaptive: bool = False,
                  wall_frac: float = 0.3, bl: float = 0.1) -> Problem:
    dom = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, t_max]])

    def _wall_clustered(n):
        """Points concentrated within ~`bl` of the four walls: pick a wall, a
        uniform tangential coordinate, and a normal offset with a cubic profile
        so density is highest at the wall (resolves the boundary layers)."""
        edge = torch.randint(0, 4, (n,))
        tang = torch.rand(n)
        d = bl * torch.rand(n) ** 3           # normal distance, clustered at 0
        x = torch.empty(n); y = torch.empty(n)
        # 0: bottom(y=0), 1: top(y=1), 2: left(x=0), 3: right(x=1)
        m = edge == 0; x[m], y[m] = tang[m], d[m]
        m = edge == 1; x[m], y[m] = tang[m], 1 - d[m]
        m = edge == 2; x[m], y[m] = d[m], tang[m]
        m = edge == 3; x[m], y[m] = 1 - d[m], tang[m]
        t = torch.rand(n) * t_max
        return torch.stack([x, y, t], 1)

    def sample_interior(n):
        if not adaptive:
            r = torch.rand(n, 3)
            return dom[0] + r * (dom[1] - dom[0])
        n_wall = int(wall_frac * n)
        uni = torch.rand(n - n_wall, 3) * torch.tensor([1.0, 1.0, t_max])
        return torch.cat([uni, _wall_clustered(n_wall)], 0)

    def sample_ic(n):
        # start from rest; lid target handled by BC. IC: u=v=0 everywhere.
        r = torch.rand(n, 3)
        X = dom[0] + r * (dom[1] - dom[0])
        X[:, 2] = 0.0
        Y = torch.zeros(n, 3)
        return X, Y

    def sample_bc(n):
        per = max(1, n // 4)
        t = torch.rand(per, 1) * t_max

        def edge(xfix=None, yfix=None):
            s = torch.rand(per, 1)
            x = torch.full((per, 1), xfix) if xfix is not None else s
            y = torch.full((per, 1), yfix) if yfix is not None else s
            return torch.cat([x, y, torch.rand(per, 1) * t_max], dim=1)

        top = edge(yfix=1.0)
        bot = edge(yfix=0.0)
        left = edge(xfix=0.0)
        right = edge(xfix=1.0)
        Xb = torch.cat([top, bot, left, right], dim=0)

        u = torch.zeros(Xb.shape[0], 1)
        v = torch.zeros(Xb.shape[0], 1)
        # top lid moving
        u[:per, 0:1] = _lid_velocity(top[:, 0:1])
        Yb = torch.cat([u, v, torch.zeros_like(u)], dim=1)  # p target unused here
        # Mark: we only supervise u,v on walls (mask handled by using vel-only loss)
        return Xb, Yb

    # Only velocity is known on the walls / at rest; pressure is left free.
    return Problem(nu=nu, sample_interior=sample_interior,
                   sample_ic=sample_ic, sample_bc=sample_bc,
                   ic_mask=(1.0, 1.0, 0.0), bc_mask=(1.0, 1.0, 0.0))


def build_model(t_max, device, width, depth, fourier):
    in_scaler = scaler_from_bounds([0.0, 0.0, 0.0], [1.0, 1.0, t_max], device)
    out_scaler = scaler_from_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], device)
    net = MLP(3, 3, width, depth, fourier=fourier)
    return ScaledPINN(net, in_scaler, out_scaler).to(device)


def plot_centerlines(model, Re, t_eval, device, path):
    n = 100
    s = np.linspace(0, 1, n)
    # u along vertical centerline x=0.5
    pv = np.stack([np.full(n, 0.5), s, np.full(n, t_eval)], 1)
    ph = np.stack([s, np.full(n, 0.5), np.full(n, t_eval)], 1)
    with torch.no_grad():
        uv = model(torch.tensor(pv, dtype=torch.float32, device=device)).cpu().numpy()
        uh = model(torch.tensor(ph, dtype=torch.float32, device=device)).cpu().numpy()

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(uv[:, 0], s, "-", label="AC-PINN")
    if Re in ghia.U:
        ax[0].plot(ghia.U[Re], ghia.Y, "ks", ms=4, label="Ghia 1982")
    ax[0].set_xlabel("u"); ax[0].set_ylabel("y"); ax[0].set_title(f"u at x=0.5, Re={Re}")
    ax[0].legend(fontsize=8)

    ax[1].plot(s, uh[:, 1], "-", label="AC-PINN")
    if Re in ghia.V:
        ax[1].plot(ghia.X, ghia.V[Re], "ks", ms=4, label="Ghia 1982")
    ax[1].set_xlabel("x"); ax[1].set_ylabel("v"); ax[1].set_title(f"v at y=0.5, Re={Re}")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def centerline_error(model, Re, t_eval, device):
    if Re not in ghia.U:
        return None
    Y = np.array(ghia.Y); Uref = np.array(ghia.U[Re])
    pv = np.stack([np.full(len(Y), 0.5), Y, np.full(len(Y), t_eval)], 1)
    with torch.no_grad():
        u = model(torch.tensor(pv, dtype=torch.float32, device=device)).cpu().numpy()[:, 0]
    return float(np.linalg.norm(u - Uref) / (np.linalg.norm(Uref) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--Re", type=float, default=100.0)
    ap.add_argument("--t_max", type=float, default=8.0)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--epochs_per_stage", type=int, default=8000)
    ap.add_argument("--n_stages", type=int, default=4)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--fourier", action="store_true")
    ap.add_argument("--adaptive", action="store_true",
                    help="cluster interior collocation near walls (boundary layers)")
    ap.add_argument("--no_continuation", action="store_true",
                    help="train at fixed eps for the whole budget (eps=0 gives the "
                         "conventional incompressible PINN)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="",
                    help="write outputs to a sub-folder (keeps canonical results)")
    args = ap.parse_args()
    if args.quick:
        args.epochs_per_stage, args.n_stages, args.width, args.depth = 1000, 2, 64, 4

    nu = 1.0 / args.Re
    device = "cuda" if torch.cuda.is_available() else "cpu"
    outdir = os.path.join(ROOT, "paper", "figures", "test2", args.tag)
    rawdir = os.path.join(ROOT, "results", "raw", "test2", args.tag)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(outdir, exist_ok=True); os.makedirs(rawdir, exist_ok=True)
    print(f"device={device} Re={args.Re} nu={nu:.4f}")

    problem = build_problem(nu, args.t_max, adaptive=args.adaptive)
    model = build_model(args.t_max, device, args.width, args.depth, args.fourier)
    # When adaptive, boost the total budget so the wall-clustered points are
    # *additive*: the uniform interior keeps ~full coverage (0.7*11500 ~= 8000)
    # and the extra ~30% resolve the boundary layers.
    n_int = (2048 if args.quick else 8000)
    if args.adaptive and not args.quick:
        n_int = 11500
    cfg = TrainConfig(
        n_interior=n_int,
        n_ic=512 if args.quick else 2000,
        n_bc=1024 if args.quick else 3000,
        adaptive_weights=True, log_every=200,
        lbfgs_steps=0 if args.quick else 500, device=device, seed=args.seed,
    )
    if args.no_continuation:
        schedule = EpsSchedule.constant(args.eps, args.n_stages * args.epochs_per_stage)
    else:
        schedule = EpsSchedule.geometric(1e-1, args.eps, args.n_stages,
                                         args.epochs_per_stage)
    print(f"eps schedule: {schedule.values}")

    t0 = time.time()
    history = Trainer(model, problem, cfg).train(schedule)
    print(f"training done in {time.time()-t0:.1f}s")

    plotting.plot_loss_history(history, os.path.join(outdir, "loss_history.png"))
    plot_centerlines(model, int(args.Re), args.t_max, device,
                     os.path.join(outdir, "centerlines.png"))
    err = centerline_error(model, int(args.Re), args.t_max, device)

    torch.save(model.state_dict(), os.path.join(rawdir, "model.pt"))
    result = {"Re": args.Re, "nu": nu, "centerline_u_relL2": err,
              "train_time_s": time.time() - t0, "config": vars(args)}
    with open(os.path.join(rawdir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n=== Test 2 summary ===\ncenterline u rel-L2 vs Ghia: {err}")


if __name__ == "__main__":
    main()
