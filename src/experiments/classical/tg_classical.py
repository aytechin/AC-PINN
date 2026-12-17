"""Classical finite-difference references for the Taylor-Green vortex.

Two solvers share the same second-order MAC (marker-and-cell) spatial
discretisation on a periodic box, so that the only difference between them is
the treatment of the incompressibility constraint:

  * `solve_projection` : exact discrete projection (FFT pressure-Poisson solve),
    i.e. the classical way of enforcing div u = 0;
  * `solve_ac`         : Chorin's artificial-compressibility relaxation
    eps p_t + div u = 0, integrated explicitly.

The pair answers two questions that the PINN experiments cannot answer on their
own.  First, how much accuracy per unit of wall-clock time a well-implemented
traditional method delivers on this problem.  Second, whether the O(eps)
modelling error and the eps^{-1/2} acoustic time-step restriction of the AC
relaxation are properties of the relaxation itself or artefacts of the neural
discretisation.

Run from the repo root:
    python src/experiments/classical/tg_classical.py
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------- #
# MAC grid helpers.  u lives on x-faces, v on y-faces, p at cell centres.
# --------------------------------------------------------------------------- #
def exact_tg(x, y, t, nu):
    F = np.exp(-2.0 * nu * t)
    u = np.cos(x) * np.sin(y) * F
    v = -np.sin(x) * np.cos(y) * F
    p = -0.25 * (np.cos(2 * x) + np.cos(2 * y)) * F ** 2
    return u, v, p


def mac_grids(N):
    h = TWO_PI / N
    i = np.arange(N)
    xu, yu = np.meshgrid(i * h, (i + 0.5) * h, indexing="ij")
    xv, yv = np.meshgrid((i + 0.5) * h, i * h, indexing="ij")
    xp, yp = np.meshgrid((i + 0.5) * h, (i + 0.5) * h, indexing="ij")
    return h, (xu, yu), (xv, yv), (xp, yp)


def lap(f, h):
    return (np.roll(f, 1, 0) + np.roll(f, -1, 0)
            + np.roll(f, 1, 1) + np.roll(f, -1, 1) - 4.0 * f) / h ** 2


def divergence(u, v, h):
    return (np.roll(u, -1, 0) - u) / h + (np.roll(v, -1, 1) - v) / h


def grad_p(p, h):
    gx = (p - np.roll(p, 1, 0)) / h
    gy = (p - np.roll(p, 1, 1)) / h
    return gx, gy


def convection(u, v, h):
    """Conservative MAC convective terms d(uu)/dx + d(uv)/dy and its v analogue."""
    uc = 0.5 * (u + np.roll(u, -1, 0))                     # cell centres
    duudx = (uc ** 2 - np.roll(uc ** 2, 1, 0)) / h
    ubar = 0.5 * (u + np.roll(u, 1, 1))                    # at nodes (i, j)
    vbar = 0.5 * (v + np.roll(v, 1, 0))
    uv = ubar * vbar
    duvdy = (np.roll(uv, -1, 1) - uv) / h
    Cu = duudx + duvdy

    vc = 0.5 * (v + np.roll(v, -1, 1))
    dvvdy = (vc ** 2 - np.roll(vc ** 2, 1, 1)) / h
    dvudx = (np.roll(uv, -1, 0) - uv) / h
    Cv = dvvdy + dvudx
    return Cu, Cv


def poisson_fft(rhs, h):
    """Solve the discrete 5-point Laplacian dp = rhs on a periodic grid."""
    N = rhs.shape[0]
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=1.0 / N) / N   # integer modes
    kx, ky = np.meshgrid(k, k, indexing="ij")
    denom = (2.0 * np.cos(kx) - 2.0) / h ** 2 + (2.0 * np.cos(ky) - 2.0) / h ** 2
    denom[0, 0] = 1.0
    fh = np.fft.fft2(rhs)
    ph = fh / denom
    ph[0, 0] = 0.0
    return np.real(np.fft.ifft2(ph))


# --------------------------------------------------------------------------- #
def errors(u, v, p, t, nu, grids):
    (xu, yu), (xv, yv), (xp, yp) = grids
    ue, _, _ = exact_tg(xu, yu, t, nu)
    _, ve, _ = exact_tg(xv, yv, t, nu)
    _, _, pe = exact_tg(xp, yp, t, nu)
    pe = pe - pe.mean()
    pp = p - p.mean()
    num = np.sqrt(np.sum((u - ue) ** 2 + (v - ve) ** 2))
    den = np.sqrt(np.sum(ue ** 2 + ve ** 2))
    return float(num / den), float(np.linalg.norm(pp - pe) / np.linalg.norm(pe))


def solve_projection(N, nu, T, cfl=0.4, n_report=6, dt_fixed=None):
    """Chorin projection method: exactly divergence-free at every step."""
    h, gu, gv, gp = mac_grids(N)
    grids = (gu, gv, gp)
    u, _, _ = exact_tg(*gu, 0.0, nu)
    _, v, _ = exact_tg(*gv, 0.0, nu)
    p = np.zeros_like(u)

    dt = dt_fixed if dt_fixed is not None else cfl * min(h / 1.5, 0.25 * h ** 2 / nu)
    nsteps = int(np.ceil(T / dt))
    dt = T / nsteps
    t0 = time.time()
    for n in range(nsteps):
        Cu, Cv = convection(u, v, h)
        us = u + dt * (-Cu + nu * lap(u, h))
        vs = v + dt * (-Cv + nu * lap(v, h))
        phi = poisson_fft(divergence(us, vs, h) / dt, h)
        gx, gy = grad_p(phi, h)
        u = us - dt * gx
        v = vs - dt * gy
        p = phi
    wall = time.time() - t0
    e_vel, e_p = errors(u, v, p, T, nu, grids)
    return {"method": "projection", "N": N, "dt": dt, "steps": nsteps,
            "wall_s": wall, "vel_rel_l2": e_vel, "p_rel_l2": e_p,
            "div_rms": float(np.sqrt(np.mean(divergence(u, v, h) ** 2))),
            "dof": 3 * N * N}


def solve_ac(N, nu, T, eps, cfl=0.4):
    """Classical explicit artificial-compressibility solver, same MAC operators.

    The artificial sound speed is c = eps^{-1/2}, so the acoustic CFL condition
    forces dt = O(h sqrt(eps)) and the step count grows like eps^{-1/2}.
    """
    h, gu, gv, gp = mac_grids(N)
    grids = (gu, gv, gp)
    u, _, _ = exact_tg(*gu, 0.0, nu)
    _, v, _ = exact_tg(*gv, 0.0, nu)
    _, _, p = exact_tg(*gp, 0.0, nu)
    p = p - p.mean()

    c = 1.0 / np.sqrt(eps)
    dt = cfl * min(h / (1.5 + c), 0.25 * h ** 2 / nu)
    nsteps = int(np.ceil(T / dt))
    dt = T / nsteps
    t0 = time.time()
    for n in range(nsteps):
        Cu, Cv = convection(u, v, h)
        gx, gy = grad_p(p, h)
        un = u + dt * (-Cu + nu * lap(u, h) - gx)
        vn = v + dt * (-Cv + nu * lap(v, h) - gy)
        p = p - (dt / eps) * divergence(un, vn, h)
        p -= p.mean()
        u, v = un, vn
        if not np.isfinite(u).all():
            return {"method": "ac", "N": N, "eps": eps, "dt": dt, "steps": nsteps,
                    "wall_s": time.time() - t0, "vel_rel_l2": float("nan"),
                    "p_rel_l2": float("nan"), "div_rms": float("nan"),
                    "diverged": True, "dof": 3 * N * N}
    wall = time.time() - t0
    e_vel, e_p = errors(u, v, p, T, nu, grids)
    return {"method": "ac", "N": N, "eps": eps, "dt": dt, "steps": nsteps,
            "wall_s": wall, "vel_rel_l2": e_vel, "p_rel_l2": e_p,
            "div_rms": float(np.sqrt(np.mean(divergence(u, v, h) ** 2))),
            "diverged": False, "dof": 3 * N * N}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--N", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    ap.add_argument("--eps", type=float, nargs="+",
                    default=[1e-1, 1e-2, 1e-3, 1e-4])
    ap.add_argument("--eps_N", type=int, default=64)
    ap.add_argument("--dt_fixed", type=float, default=2e-4,
                    help="time step for the spatial-order study")
    args = ap.parse_args()

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    outdir = os.path.join(root, "results", "raw", "classical")
    os.makedirs(outdir, exist_ok=True)

    proj = []
    print("projection method (exactly divergence-free)")
    print("    N       dt   steps   wall[s]   vel rel-L2    p rel-L2   div RMS")
    for N in args.N:
        r = solve_projection(N, args.nu, args.T)
        proj.append(r)
        print(f"{N:5d} {r['dt']:8.2e} {r['steps']:6d} {r['wall_s']:8.2f} "
              f"{r['vel_rel_l2']:12.3e} {r['p_rel_l2']:11.3e} {r['div_rms']:9.2e}")
    for a, b in zip(proj[:-1], proj[1:]):
        rate = np.log2(a["vel_rel_l2"] / b["vel_rel_l2"])
        print(f"  observed order {a['N']:4d}->{b['N']:4d}: {rate:.2f}")

    fixed = []
    print(f"\nprojection method at fixed dt={args.dt_fixed:.1e} (spatial order only)")
    print("    N   wall[s]   vel rel-L2   order")
    prev = None
    for N in args.N:
        if N > 128:
            continue
        r = solve_projection(N, args.nu, args.T, dt_fixed=args.dt_fixed)
        order = (np.log2(prev["vel_rel_l2"] / r["vel_rel_l2"])
                 / np.log2(N / prev["N"]) if prev else float("nan"))
        r["order"] = float(order)
        fixed.append(r); prev = r
        print(f"{N:5d} {r['wall_s']:8.2f} {r['vel_rel_l2']:12.3e}   {order:5.2f}")

    ac = []
    print(f"\nclassical AC solver at N={args.eps_N} (same spatial operators)")
    print("     eps       dt   steps   wall[s]   vel rel-L2    div RMS")
    for eps in args.eps:
        r = solve_ac(args.eps_N, args.nu, args.T, eps)
        ac.append(r)
        print(f"{eps:8.1e} {r['dt']:8.2e} {r['steps']:6d} {r['wall_s']:8.2f} "
              f"{r['vel_rel_l2']:12.3e} {r['div_rms']:10.2e}")

    with open(os.path.join(outdir, "tg_classical.json"), "w") as f:
        json.dump({"projection": proj, "projection_fixed_dt": fixed, "ac": ac,
                   "config": vars(args)}, f, indent=2)
    print(f"\nwrote {os.path.join(outdir, 'tg_classical.json')}")


if __name__ == "__main__":
    main()
