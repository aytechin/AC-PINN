"""Test 3 (data assimilation): reconstruct the Re=100 cylinder wake from sparse
sensor observations of a FEM reference, and optionally infer the viscosity.

The plain forward AC-PINN (run.py) collapses to the steady symmetric wake. Here we
supply a handful of sparse velocity "sensors" sampled from the FEM reference
(fem_reference.py) and add a data-misfit term to the loss. This pulls the network
onto the shedding solution -- the classic remedy -- and, with the viscosity treated
as a trainable parameter, additionally solves the inverse problem of recovering nu.

Time convention: the FEM snapshots cover t in [t0, t1] with shedding already
established. We shift to PINN time tau = t - t0, so the PINN solves on tau in
[0, t1-t0] with a fully-developed flow throughout (no symmetric transient to escape).

Run from the repo root (after fem_reference.py has produced the .npz):
    python src/experiments/test3_cylinder_wake/run_da.py --quick
    python src/experiments/test3_cylinder_wake/run_da.py --infer_nu
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(SRC, ".."))

from ac_pinn.ac_equations import ac_residuals, _grad  # noqa: E402
from ac_pinn.continuation import EpsSchedule  # noqa: E402
import run as fwd  # geometry, build_model, diagnostics  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

L, H, CX, CY, R = fwd.L, fwd.H, fwd.CX, fwd.CY, fwd.R


# --------------------------------------------------------------------------- #
def load_fem(path, n_sensors, seed=0, region="wake", time_stride=1):
    """Load the FEM reference and build a sparse spatio-temporal sensor set.

    Returns sensor coords (N,3) [x,y,tau], sensor velocities (N,2), the PINN time
    span t_max, a held-out full-grid tensor for validation, and the FEM Strouhal.
    """
    d = np.load(path)
    x, y, t = d["x"], d["y"], d["t"]
    U = d["u"]                      # (nT, ny, nx, 2)
    tau = t - t[0]
    t_max = float(tau[-1])
    rng = np.random.default_rng(seed)
    # Snapshot indices that the data term is allowed to see.  With time_stride=2
    # every second snapshot is withheld and later used as a validation set, so
    # that reconstruction accuracy is reported at times the network never saw.
    train_k = list(range(0, len(tau), time_stride))
    val_k = [k for k in range(len(tau)) if k not in set(train_k)]

    def wake_sensors(n):
        """n random grid points in the wake, sampled at all snapshot times."""
        Xg, Yg = np.meshgrid(x, y)
        valid = np.all(np.isfinite(U[:, :, :, 0]), axis=0)
        wake = (Xg > CX - 1.0) & (Xg < L - 2.0) & (np.abs(Yg) < H / 2 - 0.5)
        cand = np.argwhere(valid & wake)
        pick = cand[rng.choice(len(cand), size=n, replace=False)]
        c, v = [], []
        for iy, ix in pick:
            for k in train_k:
                c.append([x[ix], y[iy], tau[k]]); v.append(U[k, iy, ix])
        return (np.asarray(c, np.float32), np.asarray(v, np.float32),
                np.asarray([[x[ix], y[iy]] for iy, ix in pick], np.float32))

    def bl_sensors(n):
        """n random boundary-layer probe rings points, all snapshot times.
        These sit just off the cylinder where viscous stress -- and thus nu -- is
        significant, making the inverse problem better conditioned."""
        bl_pts, bl_u = d["bl_pts"], d["bl_u"]      # (P,2), (nT,P,2)
        good = np.all(np.isfinite(bl_u[:, :, 0]), axis=0)
        idx = np.argwhere(good).ravel()
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
        c, v = [], []
        for p in pick:
            for k in train_k:
                c.append([bl_pts[p, 0], bl_pts[p, 1], tau[k]]); v.append(bl_u[k, p])
        return (np.asarray(c, np.float32), np.asarray(v, np.float32),
                bl_pts[pick].astype(np.float32))

    if region == "wake":
        coords, vels, sxy = wake_sensors(n_sensors)
    elif region == "bl":
        coords, vels, sxy = bl_sensors(n_sensors)
    elif region == "mixed":
        cw, vw, sw = wake_sensors(n_sensors // 2)
        cb, vb, sb = bl_sensors(n_sensors - n_sensors // 2)
        coords = np.concatenate([cw, cb]); vels = np.concatenate([vw, vb])
        sxy = np.concatenate([sw, sb])
    else:
        raise ValueError(f"unknown sensor region: {region}")

    fem = {"x": x, "y": y, "tau": tau, "U": U,
           "St": float(d["St"]), "cd_mean": float(d["cd_mean"]),
           "cl_amp": float(d["cl_amp"]), "nu": float(d["nu"]),
           "train_k": train_k, "val_k": val_k, "sensor_xy": sxy}
    return coords, vels, t_max, fem


def sample_interior(n, t_max):
    pts = []
    need = n
    while need > 0:
        r = torch.rand(need * 2, 3)
        X = torch.stack([r[:, 0] * L, (r[:, 1] - 0.5) * H, r[:, 2] * t_max], 1)
        X = X[~fwd.in_cylinder(X).squeeze(1)]
        pts.append(X); need -= X.shape[0]
    return torch.cat(pts, 0)[:n]


def sample_bc(n, t_max):
    per = max(1, n // 4)

    def edge(xfix=None, yfix=None):
        s = torch.rand(per, 1)
        x = torch.full((per, 1), float(xfix)) if xfix is not None else s * L
        y = (torch.full((per, 1), float(yfix)) if yfix is not None
             else (torch.rand(per, 1) - 0.5) * H)
        return torch.cat([x, y, torch.rand(per, 1) * t_max], 1)

    inflow = edge(xfix=0.0); top = edge(yfix=H / 2); bot = edge(yfix=-H / 2)
    th = torch.rand(per, 1) * 2 * np.pi
    cyl = torch.cat([CX + R * torch.cos(th), CY + R * torch.sin(th),
                     torch.rand(per, 1) * t_max], 1)
    outflow = edge(xfix=L)
    X = torch.cat([inflow, top, bot, cyl, outflow], 0)
    Y = torch.zeros(X.shape[0], 3)
    Y[:3 * per, 0] = 1.0                       # free-stream u=1
    W = torch.zeros(X.shape[0], 3)
    W[:4 * per, 0:2] = 1.0                     # velocity on inflow/far-field/cyl
    W[4 * per:, 2] = 1.0                       # pressure gauge at outflow
    return X, Y, W


def field_rel_l2(model, fem, device, n_times=8, wake_band=3.5, which=None,
                 exclude_xy=None, tol=1e-6):
    """Velocity rel-L2 of the PINN against the FEM grid over the active wake band
    (|y| < wake_band), at sampled times. Restricting to the wake keeps the metric
    meaningful on a tall domain, where the free-stream would otherwise dilute it."""
    x, y, tau, U = fem["x"], fem["y"], fem["tau"], fem["U"]
    Xg, Yg = np.meshgrid(x, y)
    pool = (np.asarray(fem[which], dtype=int) if which is not None
            else np.arange(len(tau)))
    if len(pool) == 0:
        return float("nan")
    idx = pool[np.linspace(0, len(pool) - 1, min(n_times, len(pool))).astype(int)]
    num = den = 0.0
    for k in idx:
        m = np.isfinite(U[k, :, :, 0]) & (np.abs(Yg) < wake_band)
        if exclude_xy is not None:                 # drop the sensor locations
            for sx, sy in exclude_xy:
                m &= ~((np.abs(Xg - sx) < tol) & (np.abs(Yg - sy) < tol))
        pts = np.stack([Xg[m], Yg[m], np.full(m.sum(), tau[k])], 1).astype(np.float32)
        with torch.no_grad():
            pred = model(torch.tensor(pts, device=device)).cpu().numpy()[:, :2]
        ref = np.stack([U[k, :, :, 0][m], U[k, :, :, 1][m]], 1)
        num += np.sum((pred - ref) ** 2); den += np.sum(ref ** 2)
    return float(np.sqrt(num / den))


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n_sensors", type=int, default=100)
    ap.add_argument("--sensor_region", choices=["wake", "bl", "mixed"], default="wake",
                    help="where to place sensors: wake, boundary-layer, or both")
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--epochs_per_stage", type=int, default=10000)
    ap.add_argument("--n_stages", type=int, default=4)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--w_data", type=float, default=10.0)
    ap.add_argument("--w_bc", type=float, default=5.0)
    ap.add_argument("--no_fourier", action="store_true",
                    help="plain tanh MLP (smoother 2nd derivatives -> steadier nu)")
    ap.add_argument("--infer_nu", action="store_true", help="also recover nu (inverse)")
    ap.add_argument("--nu_init", type=float, default=0.02, help="wrong initial nu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0,
                    help="relative Gaussian noise added to the sensor velocities, "
                         "as a fraction of the free-stream speed")
    ap.add_argument("--time_stride", type=int, default=1,
                    help="use every k-th FEM snapshot as data; the rest are held "
                         "out as a temporal validation set")
    ap.add_argument("--no_continuation", action="store_true",
                    help="fixed eps for the whole budget (eps=0: incompressible PINN)")
    ap.add_argument("--lr_final", type=float, default=0.0,
                    help="if >0, decay the learning rate geometrically to this value "
                         "over the last stage")
    ap.add_argument("--tag", type=str, default="", help="extra output-name suffix")
    args = ap.parse_args()
    if args.quick:
        args.epochs_per_stage, args.n_stages, args.width, args.depth = 2000, 2, 96, 5
        args.n_sensors = 60

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rawdir = os.path.join(ROOT, "results", "raw", "test3")
    outdir = os.path.join(ROOT, "paper", "figures", "test3")
    os.makedirs(rawdir, exist_ok=True); os.makedirs(outdir, exist_ok=True)
    fem_path = os.path.join(rawdir, "fem_reference.npz")
    if not os.path.exists(fem_path):
        raise SystemExit(f"missing {fem_path}; run fem_reference.py first")

    obs_x, obs_y, t_max, fem = load_fem(fem_path, args.n_sensors, args.seed,
                                        region=args.sensor_region,
                                        time_stride=args.time_stride)
    tag = (f"_{args.sensor_region}" + ("_invnu" if args.infer_nu else "")
           + (f"_stride{args.time_stride}" if args.time_stride > 1 else "")
           + (f"_noise{args.noise:g}" if args.noise > 0 else "")
           + (f"_{args.tag}" if args.tag else ""))
    if args.noise > 0:
        rng = np.random.default_rng(args.seed + 1234)
        obs_y = obs_y + rng.normal(0.0, args.noise, obs_y.shape).astype(np.float32)
        print(f"added {100 * args.noise:.0f}% Gaussian sensor noise")
    print(f"device={device}  region={args.sensor_region}  sensors={args.n_sensors}  "
          f"obs points={len(obs_x)}  tau in [0,{t_max:.1f}]  "
          f"FEM St={fem['St']:.4f} nu={fem['nu']}")

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    model = fwd.build_model(t_max, device, args.width, args.depth,
                            fourier=not args.no_fourier)

    # True nu, or a trainable log-nu for the inverse problem.
    if args.infer_nu:
        log_nu = nn.Parameter(torch.tensor(np.log(args.nu_init), dtype=torch.float32,
                                            device=device))
        params = list(model.parameters()) + [log_nu]
    else:
        params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)

    Xobs = torch.tensor(obs_x, device=device)
    Yobs = torch.tensor(obs_y, device=device)

    if args.no_continuation:
        sched = EpsSchedule.constant(args.eps, args.n_stages * args.epochs_per_stage)
    else:
        sched = EpsSchedule.geometric(1e-1, args.eps, args.n_stages,
                                      args.epochs_per_stage)
    n_total = sched.total_epochs
    lr_gamma = ((args.lr_final / 1e-3) ** (1.0 / sched.epochs_per_stage)
                if args.lr_final > 0 else 1.0)
    print(f"eps schedule: {sched.values}")
    n_int = 3000 if args.quick else 9000
    n_bc = 1000 if args.quick else 4000
    n_obs_batch = min(len(obs_x), 4000 if not args.quick else 2000)

    hist = {"epoch": [], "pde": [], "data": [], "bc": [], "nu": []}
    t0 = time.time(); epoch = 0
    for eps in sched:
        Xi = sample_interior(n_int, t_max).to(device)
        Xbc, Ybc, Wbc = (z.to(device) for z in sample_bc(n_bc, t_max))
        for it in range(sched.epochs_per_stage):
            if it % 200 == 0:      # resample interior periodically
                Xi = sample_interior(n_int, t_max).to(device)
            nu_cur = torch.exp(log_nu) if args.infer_nu else fem["nu"]
            opt.zero_grad()
            rx, ry, rc = ac_residuals(model, Xi, nu_cur, eps)
            L_pde = (rx**2).mean() + (ry**2).mean() + (rc**2).mean()
            # data misfit on a random sensor minibatch
            bidx = torch.randint(0, len(obs_x), (n_obs_batch,), device=device)
            pred = model(Xobs[bidx])
            L_data = ((pred[:, :2] - Yobs[bidx]) ** 2).mean()
            rbc = (model(Xbc) - Ybc) * Wbc
            L_bc = (rbc**2).mean()
            loss = L_pde + args.w_data * L_data + args.w_bc * L_bc
            loss.backward(); opt.step()
            if lr_gamma != 1.0 and epoch >= n_total - sched.epochs_per_stage:
                for g in opt.param_groups:
                    g["lr"] *= lr_gamma

            if epoch % 250 == 0:
                nu_val = float(nu_cur) if args.infer_nu else fem["nu"]
                hist["epoch"].append(epoch); hist["pde"].append(float(L_pde))
                hist["data"].append(float(L_data)); hist["bc"].append(float(L_bc))
                hist["nu"].append(nu_val)
                print(f"[ep {epoch:6d}] eps={eps:.1e} pde={float(L_pde):.2e} "
                      f"data={float(L_data):.2e} bc={float(L_bc):.2e}"
                      + (f" nu={nu_val:.5f}" if args.infer_nu else ""))
            epoch += 1
    dt = time.time() - t0
    print(f"training done in {dt:.1f}s")

    # ---- diagnostics ----
    t, v = fwd.probe_timeseries(model, device, t_max)
    St, v_rms = fwd.strouhal_from_signal(t, v)
    rel = field_rel_l2(model, fem, device)
    rel_train = field_rel_l2(model, fem, device, which="train_k")
    rel_val = field_rel_l2(model, fem, device, which="val_k")
    rel_unseen = field_rel_l2(model, fem, device, exclude_xy=fem["sensor_xy"])
    for tt in [t_max * 0.5, t_max]:
        fwd.vorticity_snapshot(model, device, tt,
                               os.path.join(outdir, f"da_vorticity{tag}_t{tt:.1f}.png"))

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(t, v, lw=1.2)
    ax.set_xlabel(r"$\tau$"); ax.set_ylabel("v at wake probe")
    ax.set_title(f"DA wake probe: St={St:.3f} (FEM {fem['St']:.3f}), field relL2={rel:.3f}")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"da_wake_probe{tag}.png"), dpi=150)
    plt.close(fig)

    result = {
        "sensor_region": args.sensor_region,
        "n_sensors": args.n_sensors, "n_obs": len(obs_x),
        "pinn_strouhal": St, "fem_strouhal": fem["St"],
        "wake_v_rms": v_rms, "field_rel_l2": rel,
        "field_rel_l2_train_times": rel_train,
        "field_rel_l2_val_times": rel_val,
        "field_rel_l2_off_sensor": rel_unseen,
        "time_stride": args.time_stride, "noise": args.noise,
        "n_train_snapshots": len(fem["train_k"]),
        "n_val_snapshots": len(fem["val_k"]),
        "sheds": bool(v_rms > 0.02 and St > 0.05),
        "infer_nu": args.infer_nu, "nu_true": fem["nu"],
        "nu_recovered": (float(torch.exp(log_nu)) if args.infer_nu else None),
        "train_time_s": dt,
        "nu_history": hist["nu"], "hist_epoch": hist["epoch"],
        "config": vars(args),
    }
    torch.save(model.state_dict(), os.path.join(rawdir, f"model_da{tag}.pt"))
    with open(os.path.join(rawdir, f"metrics_da{tag}.json"), "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== Test 3 (data assimilation) ===")
    print(f"field rel-L2 vs FEM : {rel:.4f}")
    print(f"  at training times  : {rel_train:.4f}  ({len(fem['train_k'])} snapshots)")
    print(f"  at held-out times  : {rel_val:.4f}  ({len(fem['val_k'])} snapshots)")
    print(f"  off sensor points  : {rel_unseen:.4f}")
    print(f"wake v_rms          : {v_rms:.4f}  (forward solve was ~0.003)")
    print(f"PINN Strouhal       : {St:.4f}  (FEM {fem['St']:.4f})")
    print(f"sustained shedding? : {result['sheds']}")
    if args.infer_nu:
        print(f"nu recovered        : {result['nu_recovered']:.5f}  (true {fem['nu']}, "
              f"init {args.nu_init})")


if __name__ == "__main__":
    main()
