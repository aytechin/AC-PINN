"""Test 3: Flow past a cylinder, Re=100 (2D, unsteady, von Karman vortex street).

The hard test: genuinely unsteady periodic vortex shedding, checked against the
Strouhal number (St ~ 0.164-0.172 at Re=100) and, ultimately, drag/lift.

This is a *forward* AC-PINN solve (no reference data). The boundary conditions are:
  * inflow  (x=0):      u=1, v=0            (Dirichlet, velocity)
  * far-field (y=+-H/2): u=1, v=0           (Dirichlet, velocity)
  * cylinder surface:    u=0, v=0           (Dirichlet, no-slip velocity)
  * outflow (x=L):       p=0                (Dirichlet, pressure gauge pin only)
Mixed velocity/pressure supervision is handled with per-point component weights.

Symmetry breaking: a symmetric geometry + symmetric BCs admit the steady symmetric
wake as a low-residual solution, which a plain PINN tends to lock onto instead of
the shedding limit cycle. We seed asymmetry with a small transverse velocity blob
in the initial condition just behind the cylinder. Whether this is enough to
trigger sustained shedding in a data-free forward solve is exactly the open
question this test reports on honestly.

Run from the repo root:
    python src/experiments/test3_cylinder_wake/run.py --check     # validate setup
    python src/experiments/test3_cylinder_wake/run.py --quick     # short smoke run
    python src/experiments/test3_cylinder_wake/run.py             # full run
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

from ac_pinn.ac_equations import ScaledPINN, _grad  # noqa: E402
from ac_pinn.continuation import EpsSchedule  # noqa: E402
from ac_pinn.model import MLP  # noqa: E402
from ac_pinn.scaling import scaler_from_bounds  # noqa: E402
from ac_pinn.train import Problem, Trainer, TrainConfig  # noqa: E402
from utils import plotting  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Domain / cylinder geometry (in cylinder diameters D=1).
L, H = 22.0, 20.0
CX, CY, R = 4.0, 0.0, 0.5


def in_cylinder(X: torch.Tensor) -> torch.Tensor:
    return (X[:, 0:1] - CX) ** 2 + (X[:, 1:2] - CY) ** 2 < R ** 2


def sample_interior(n, t_max):
    """Rejection-sample collocation points outside the cylinder."""
    pts = []
    need = n
    while need > 0:
        r = torch.rand(need * 2, 3)
        X = torch.stack([r[:, 0] * L, (r[:, 1] - 0.5) * H, r[:, 2] * t_max], 1)
        X = X[~in_cylinder(X).squeeze(1)]
        pts.append(X)
        need -= X.shape[0]
    return torch.cat(pts, 0)[:n]


def build_problem(nu, t_max, seed_amp=0.5):
    W_VEL = torch.tensor([1.0, 1.0, 0.0])   # supervise (u,v)
    W_P = torch.tensor([0.0, 0.0, 1.0])     # supervise p only (gauge)

    def _interior(n):
        return sample_interior(n, t_max)

    def _ic(n):
        # Uniform stream u=1, v=0, plus a small transverse blob behind the
        # cylinder to break the up/down symmetry and seed shedding.
        X = sample_interior(n, t_max)
        X[:, 2] = 0.0
        Y = torch.zeros(n, 3)
        Y[:, 0] = 1.0
        x, y = X[:, 0], X[:, 1]
        blob = seed_amp * torch.exp(-(((x - (CX + 1.0)) ** 2 + y ** 2) / 0.5))
        Y[:, 1] = blob * torch.sign(y + 1e-6)   # antisymmetric kick
        W = W_VEL.repeat(n, 1)
        return X, Y, W

    def _bc(n):
        per = max(1, n // 4)

        def edge(xfix=None, yfix=None):
            s = torch.rand(per, 1)
            x = torch.full((per, 1), float(xfix)) if xfix is not None else s * L
            y = (torch.full((per, 1), float(yfix)) if yfix is not None
                 else (torch.rand(per, 1) - 0.5) * H)
            return torch.cat([x, y, torch.rand(per, 1) * t_max], 1)

        inflow = edge(xfix=0.0)                     # u=1, v=0
        top = edge(yfix=H / 2)                      # u=1, v=0
        bot = edge(yfix=-H / 2)                     # u=1, v=0
        th = torch.rand(per, 1) * 2 * np.pi
        cyl = torch.cat([CX + R * torch.cos(th), CY + R * torch.sin(th),
                         torch.rand(per, 1) * t_max], 1)   # u=0, v=0
        outflow = edge(xfix=L)                      # p=0 gauge

        X = torch.cat([inflow, top, bot, cyl, outflow], 0)
        Y = torch.zeros(X.shape[0], 3)
        # free-stream velocity on inflow/top/bot (first 3*per rows): u=1
        Y[:3 * per, 0] = 1.0
        # cylinder + outflow keep u=v=0 target; outflow p target = 0 (already 0)
        W = torch.cat([W_VEL.repeat(3 * per, 1),    # inflow/top/bot: velocity
                       W_VEL.repeat(per, 1),        # cylinder: velocity
                       W_P.repeat(per, 1)], 0)      # outflow: pressure gauge
        return X, Y, W

    return Problem(nu=nu, sample_interior=_interior, sample_ic=_ic, sample_bc=_bc)


def build_model(t_max, device, width=160, depth=7, fourier=True):
    in_scaler = scaler_from_bounds([0.0, -H / 2, 0.0], [L, H / 2, t_max], device)
    out_scaler = scaler_from_bounds([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0], device)
    net = MLP(3, 3, width, depth, fourier=fourier, fourier_scale=2.0)
    return ScaledPINN(net, in_scaler, out_scaler).to(device)


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def probe_timeseries(model, device, t_max, xp=None, yp=1.0, n=400):
    """Transverse velocity v(t) at a wake probe point -> shedding signature."""
    if xp is None:
        xp = CX + 3.0
    t = np.linspace(0.0, t_max, n)
    P = np.stack([np.full(n, xp), np.full(n, yp), t], 1)
    with torch.no_grad():
        out = model(torch.tensor(P, dtype=torch.float32, device=device)).cpu().numpy()
    return t, out[:, 1]   # v(t)


def strouhal_from_signal(t, v):
    """Dominant frequency of v(t) over the second half (post-transient) -> St."""
    half = len(t) // 2
    tt, vv = t[half:], v[half:] - np.mean(v[half:])
    if np.allclose(vv, 0):
        return 0.0, 0.0
    dt = tt[1] - tt[0]
    freqs = np.fft.rfftfreq(len(vv), dt)
    amp = np.abs(np.fft.rfft(vv * np.hanning(len(vv))))
    k = np.argmax(amp[1:]) + 1
    f = freqs[k]
    return float(f), float(np.std(v[half:]))   # St = f*D/U = f (D=U=1)


def vorticity_snapshot(model, device, t, path, nx=300, ny=140):
    xs = np.linspace(0, L, nx); ys = np.linspace(-H / 2, H / 2, ny)
    Xg, Yg = np.meshgrid(xs, ys)
    P = np.stack([Xg.ravel(), Yg.ravel(), np.full(Xg.size, t)], 1)
    Xt = torch.tensor(P, dtype=torch.float32, device=device, requires_grad=True)
    out = model(Xt)
    u, v = out[:, 0:1], out[:, 1:2]
    u_y = _grad(u, Xt)[:, 1:2]
    v_x = _grad(v, Xt)[:, 0:1]
    w = (v_x - u_y).detach().cpu().numpy().reshape(ny, nx)
    mask = (Xg - CX) ** 2 + (Yg - CY) ** 2 < R ** 2
    w = np.ma.array(w, mask=mask)
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.pcolormesh(Xg, Yg, w, shading="auto", cmap="RdBu_r",
                       vmin=-3, vmax=3)
    ax.add_patch(plt.Circle((CX, CY), R, color="k"))
    ax.set_aspect("equal"); ax.set_title(f"Vorticity, t={t:.1f}")
    fig.colorbar(im, ax=ax, fraction=0.025)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Re", type=float, default=100.0)
    ap.add_argument("--check", action="store_true", help="validate sampling only")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--t_max", type=float, default=12.0)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--epochs_per_stage", type=int, default=10000)
    ap.add_argument("--n_stages", type=int, default=4)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--seed_amp", type=float, default=0.5)
    args = ap.parse_args()
    nu = 1.0 / args.Re
    device = "cuda" if torch.cuda.is_available() else "cpu"

    problem = build_problem(nu, args.t_max, args.seed_amp)
    if args.check:
        Xi = problem.sample_interior(5000)
        assert not in_cylinder(Xi).any(), "interior points leaked into the cylinder!"
        Xic, Yic, Wic = problem.sample_ic(1000)
        Xbc, Ybc, Wbc = problem.sample_bc(1000)
        print(f"OK: interior {Xi.shape}, ic {Xic.shape}, bc {Xbc.shape}")
        print(f"    ic weights unique rows: {torch.unique(Wic,dim=0).tolist()}")
        print(f"    bc weights unique rows: {torch.unique(Wbc,dim=0).tolist()}")
        print(f"    Re={args.Re} nu={nu}  no points inside cylinder.")
        return

    if args.quick:
        args.epochs_per_stage, args.n_stages, args.width, args.depth = 1500, 2, 96, 5

    outdir = os.path.join(ROOT, "paper", "figures", "test3")
    rawdir = os.path.join(ROOT, "results", "raw", "test3")
    os.makedirs(outdir, exist_ok=True); os.makedirs(rawdir, exist_ok=True)
    print(f"device={device} Re={args.Re} nu={nu} t_max={args.t_max}")

    model = build_model(args.t_max, device, args.width, args.depth, fourier=True)
    print(f"model params: {sum(p.numel() for p in model.parameters())}")
    cfg = TrainConfig(
        n_interior=4096 if args.quick else 12000,
        n_ic=1024 if args.quick else 3000,
        n_bc=1024 if args.quick else 4000,
        adaptive_weights=True, log_every=250,
        lbfgs_steps=0 if args.quick else 800, device=device,
    )
    schedule = EpsSchedule.geometric(1e-1, args.eps, args.n_stages, args.epochs_per_stage)
    print(f"eps schedule: {schedule.values}")

    t0 = time.time()
    history = Trainer(model, problem, cfg).train(schedule)
    dt = time.time() - t0
    print(f"training done in {dt:.1f}s")

    plotting.plot_loss_history(history, os.path.join(outdir, "loss_history.png"))
    t, v = probe_timeseries(model, device, args.t_max)
    St, v_rms = strouhal_from_signal(t, v)

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(t, v, lw=1.2)
    ax.set_xlabel("t"); ax.set_ylabel("v at wake probe")
    ax.set_title(f"Wake probe (x={CX+3:.0f}, y=1): St~{St:.3f}, v_rms={v_rms:.3f}")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "wake_probe.png"), dpi=150)
    plt.close(fig)

    for tt in [args.t_max * 0.5, args.t_max * 0.85, args.t_max]:
        vorticity_snapshot(model, device, tt,
                           os.path.join(outdir, f"vorticity_t{tt:.1f}.png"))

    result = {
        "Re": args.Re, "nu": nu, "t_max": args.t_max,
        "strouhal": St, "wake_v_rms": v_rms, "train_time_s": dt,
        "sheds": bool(v_rms > 0.02 and St > 0.05),
        "config": vars(args),
    }
    torch.save(model.state_dict(), os.path.join(rawdir, "model.pt"))
    with open(os.path.join(rawdir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n=== Test 3 summary ===")
    print(f"wake v_rms (2nd half): {v_rms:.4f}")
    print(f"estimated Strouhal   : {St:.4f}  (Re=100 benchmark ~0.164-0.172)")
    print(f"sustained shedding?  : {result['sheds']}")


if __name__ == "__main__":
    main()
