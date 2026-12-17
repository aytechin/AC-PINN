"""Traditional sparse-reconstruction baselines for the Re=100 cylinder wake.

The data-assimilation experiment asks: given a few hundred point velocity
sensors, recover the unsteady flow field.  Before crediting a physics-informed
network with that recovery one has to know what standard, non-PINN tools do with
exactly the same measurements.  Three baselines are implemented here.

  interp-linear / interp-rbf
      Purely data-driven interpolation of the sensor values onto the evaluation
      grid, snapshot by snapshot.  No model of the flow at all.

  gappy-POD (oracle basis)
      Everson-Sirovich gappy proper orthogonal decomposition, with the POD basis
      computed from the *same* snapshot window that is being reconstructed.  This
      is not achievable in practice -- it presupposes the full-field data one is
      trying to infer -- and is reported only as an upper bound on what a
      linear, data-driven method can do.

  gappy-POD (split basis)
      The realistic version: the basis is built from the first half of the
      window and used to reconstruct the second half from sensors alone.

Every reconstruction is scored on the same wake band and with the same relative
L2 metric used for the PINN, and in addition by its RMS velocity divergence,
which measures how far the reconstruction is from being a physically admissible
incompressible field.

Run from the repo root:
    python src/experiments/classical/wake_baselines.py
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.interpolate import griddata, RBFInterpolator

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CX, CY, R = 4.0, 0.0, 0.5
L, H = 22.0, 20.0


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def build_masks(x, y, U, wake_band=3.5):
    Xg, Yg = np.meshgrid(x, y)                     # (ny, nx)
    valid = np.all(np.isfinite(U[:, :, :, 0]), axis=0)
    evalm = valid & (np.abs(Yg) < wake_band)
    sensm = valid & (Xg > CX - 1.0) & (Xg < L - 2.0) & (np.abs(Yg) < H / 2 - 0.5)
    return Xg, Yg, evalm, sensm


def rel_l2(pred, ref):
    return float(np.sqrt(np.sum((pred - ref) ** 2) / np.sum(ref ** 2)))


def divergence_rms(field, x, y, mask):
    """RMS of du/dx + dv/dy from second-order differences on the grid."""
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    u = field[..., 0]
    v = field[..., 1]
    ux = np.gradient(u, dx, axis=1)
    vy = np.gradient(v, dy, axis=0)
    d = ux + vy
    m = mask.copy()
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
    return float(np.sqrt(np.mean(d[m] ** 2)))


def pick_sensors(Xg, Yg, sensm, n, seed=0):
    rng = np.random.default_rng(seed)
    cand = np.argwhere(sensm)
    pick = cand[rng.choice(len(cand), size=n, replace=False)]
    return pick                                      # (n, 2) rows of (iy, ix)


def interp_reconstruct(kind, pts, vals, Xg, Yg, evalm):
    tgt = np.stack([Xg[evalm], Yg[evalm]], 1)
    if kind == "linear":
        out = griddata(pts, vals, tgt, method="linear")
        fill = griddata(pts, vals, tgt, method="nearest")
        out = np.where(np.isfinite(out), out, fill)
    elif kind == "rbf":
        rbf = RBFInterpolator(pts, vals, kernel="thin_plate_spline",
                              smoothing=1e-6, neighbors=64)
        out = rbf(tgt)
    else:
        raise ValueError(kind)
    return out


def gappy_pod(snapshots, sens_idx, n_modes, targets):
    """Everson-Sirovich gappy POD.

    snapshots : (K, D) basis snapshots, D = 2 * (#eval points)
    sens_idx  : indices into the D-vector that are observed
    targets   : (Kt, D) snapshots to reconstruct (only sens_idx entries used)
    """
    mean = snapshots.mean(axis=0)
    A = snapshots - mean
    Phi, s, _ = np.linalg.svd(A.T, full_matrices=False)
    r = min(n_modes, Phi.shape[1], len(sens_idx) - 1)
    Phi = Phi[:, :r]
    P = Phi[sens_idx, :]
    rec = np.empty_like(targets)
    for k, tgt in enumerate(targets):
        b = tgt[sens_idx] - mean[sens_idx]
        coef, *_ = np.linalg.lstsq(P, b, rcond=None)
        rec[k] = mean + Phi @ coef
    return rec, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fem", default=os.path.join(ROOT, "results", "raw", "test3",
                                                  "fem_reference.npz"))
    ap.add_argument("--n_sensors", type=int, nargs="+", default=[150, 300])
    ap.add_argument("--modes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_times", type=int, default=8)
    ap.add_argument("--noise", type=float, default=0.0,
                    help="relative Gaussian noise on the sensor readings")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    d = load(args.fem)
    x, y, t, U = d["x"], d["y"], d["t"], d["u"]
    Xg, Yg, evalm, sensm = build_masks(x, y, U)
    K = len(t)
    times = np.linspace(0, K - 1, args.n_times).astype(int)
    npix = int(evalm.sum())
    print(f"grid {U.shape}, eval points {npix}, sensor candidates {int(sensm.sum())}")

    # snapshot matrix restricted to the evaluation mask
    S = np.stack([np.concatenate([U[k, :, :, 0][evalm], U[k, :, :, 1][evalm]])
                  for k in range(K)])                          # (K, 2*npix)

    rng_noise = np.random.default_rng(args.seed + 1234)
    Sn = S.copy()
    if args.noise > 0:
        Sn = S + rng_noise.normal(0.0, args.noise, S.shape)
        print(f"sensor readings perturbed by {100 * args.noise:.0f}% Gaussian noise")

    rows = []
    for n in args.n_sensors:
        pick = pick_sensors(Xg, Yg, sensm, n, args.seed)
        pts = np.stack([Xg[pick[:, 0], pick[:, 1]], Yg[pick[:, 0], pick[:, 1]]], 1)

        # map sensor grid positions into the flattened eval-mask ordering
        lin = -np.ones(evalm.shape, dtype=int)
        lin[evalm] = np.arange(npix)
        sens_lin = lin[pick[:, 0], pick[:, 1]]
        on_eval = sens_lin >= 0
        sens_idx = np.concatenate([sens_lin[on_eval], sens_lin[on_eval] + npix])
        print(f"n_sensors={n}: {int(on_eval.sum())} lie inside the wake band")

        for kind in ["linear", "rbf"]:
            errs, divs = [], []
            for k in times:
                vals = np.stack([U[k, :, :, 0][pick[:, 0], pick[:, 1]],
                                 U[k, :, :, 1][pick[:, 0], pick[:, 1]]], 1)
                if args.noise > 0:
                    vals = vals + rng_noise.normal(0.0, args.noise, vals.shape)
                out = interp_reconstruct(kind, pts, vals, Xg, Yg, evalm)
                ref = np.stack([U[k, :, :, 0][evalm], U[k, :, :, 1][evalm]], 1)
                errs.append(rel_l2(out, ref))
                fld = np.full(Xg.shape + (2,), np.nan)
                fld[evalm] = out
                divs.append(divergence_rms(np.nan_to_num(fld), x, y, evalm))
            rows.append({"method": f"interp-{kind}", "n_sensors": n,
                         "rel_l2": float(np.mean(errs)),
                         "div_rms": float(np.mean(divs))})
            print(f"  interp-{kind:6s} rel-L2 {np.mean(errs):.4f}  "
                  f"div {np.mean(divs):.4f}")

        # gappy POD, oracle basis (all snapshots) and split basis (first half)
        for tag, basis, tgt_idx in [("oracle", S, times),
                                    ("split", S[: K // 2],
                                     times[times >= K // 2])]:
            if len(tgt_idx) == 0:
                continue
            rec, r = gappy_pod(basis, sens_idx, args.modes, Sn[tgt_idx])
            errs, divs = [], []
            for j, k in enumerate(tgt_idx):
                ref = np.stack([S[k][:npix], S[k][npix:]], 1)
                out = np.stack([rec[j][:npix], rec[j][npix:]], 1)
                errs.append(rel_l2(out, ref))
                fld = np.zeros(Xg.shape + (2,))
                fld[evalm] = out
                divs.append(divergence_rms(fld, x, y, evalm))
            rows.append({"method": f"gappy-POD-{tag}", "n_sensors": n,
                         "modes": r, "rel_l2": float(np.mean(errs)),
                         "div_rms": float(np.mean(divs))})
            print(f"  gappy-POD-{tag:6s} (r={r}) rel-L2 {np.mean(errs):.4f}  "
                  f"div {np.mean(divs):.4f}")

    # reference: divergence of the FEM field itself on the same stencil
    fem_div = []
    for k in times:
        fld = np.zeros(Xg.shape + (2,))
        fld[..., 0] = np.nan_to_num(U[k, :, :, 0])
        fld[..., 1] = np.nan_to_num(U[k, :, :, 1])
        fem_div.append(divergence_rms(fld, x, y, evalm))
    print(f"\nFEM reference divergence on the same stencil: {np.mean(fem_div):.4f}")
    rows.append({"method": "FEM reference", "n_sensors": None, "rel_l2": 0.0,
                 "div_rms": float(np.mean(fem_div))})

    outdir = os.path.join(ROOT, "results", "raw", "classical")
    os.makedirs(outdir, exist_ok=True)
    name = f"wake_baselines{args.tag}.json"
    with open(os.path.join(outdir, name), "w") as f:
        json.dump({"rows": rows, "config": vars(args)}, f, indent=2)
    print(f"wrote {os.path.join(outdir, name)}")


if __name__ == "__main__":
    main()
