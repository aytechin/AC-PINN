"""Revision studies with the classical MAC solvers (Taylor-Green vortex).

Answers four review questions without any neural network:

  (1) the "spatial floor" of the classical AC solver (Table 6 of the first
      submission): a time-step study of the projection solver at N=64 shows
      that the CFL-limited N=64 error is smaller than the true spatial error
      because the first-order temporal error and the spatial error partly
      cancel;
  (2) the modelling constant C_eps measured as the distance between the AC
      solution and the projection solution computed on the same grid with
      the same time step, which removes the spatial floor altogether, for
      several grids (h-independence);
  (3) the dependence of C_eps on the viscosity, and on the convective form
      (conservative, standard, skew-symmetric), which differ at O(eps) once
      div u = -eps p_t is nonzero;
  (4) the time history of the modelling error, which contains an acoustic
      initial-layer oscillation of frequency ~ 2/sqrt(eps).

Run from the repo root:
    python src/experiments/classical/tg_classical_rev.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from tg_classical import (mac_grids, exact_tg, lap, divergence, grad_p,  # noqa: E402
                          convection, poisson_fft, errors, solve_projection)


def conv_form(u, v, h, form):
    """Convective term in the requested form on the MAC grid.

    The MAC stencil in tg_classical.convection is the conservative form
    div(u u).  The standard and skew forms subtract (div u) u and
    (1/2)(div u) u, with the cell-centred divergence averaged to the faces.
    """
    Cu, Cv = convection(u, v, h)
    if form == "cons":
        return Cu, Cv
    a = {"std": 1.0, "skew": 0.5}[form]
    d = divergence(u, v, h)                      # cell centres
    du = 0.5 * (d + np.roll(d, 1, 0))            # u-faces
    dv = 0.5 * (d + np.roll(d, 1, 1))            # v-faces
    return Cu - a * du * u, Cv - a * dv * v


def run_pair(N, nu, T, eps, form="cons", cfl=0.4, n_hist=0):
    """AC and projection solutions on the same grid with the same time step.

    Returns the AC error against the exact solution, the projection error,
    and the AC-projection distance (the modelling error, free of the spatial
    floor), relative to the norm of the exact velocity at T.  Optionally the
    distance is recorded at n_hist instants.
    """
    h, gu, gv, gp = mac_grids(N)
    grids = (gu, gv, gp)
    ua, _, _ = exact_tg(*gu, 0.0, nu)
    _, va, _ = exact_tg(*gv, 0.0, nu)
    _, _, pa = exact_tg(*gp, 0.0, nu)
    pa = pa - pa.mean()
    up, vp = ua.copy(), va.copy()
    c = 1.0 / np.sqrt(eps)
    dt = cfl * min(h / (1.5 + c), 0.25 * h ** 2 / nu)
    nsteps = int(np.ceil(T / dt)); dt = T / nsteps
    ue, _, _ = exact_tg(*gu, T, nu)
    _, ve, _ = exact_tg(*gv, T, nu)
    norm_T = np.sqrt(np.sum(ue ** 2 + ve ** 2))
    hist_t, hist_d = [], []
    rec = set(np.linspace(0, nsteps, n_hist + 1).astype(int)[1:]) if n_hist else set()
    dmax = 0.0
    for n in range(1, nsteps + 1):
        # AC step
        Cu, Cv = conv_form(ua, va, h, form)
        gx, gy = grad_p(pa, h)
        un = ua + dt * (-Cu + nu * lap(ua, h) - gx)
        vn = va + dt * (-Cv + nu * lap(va, h) - gy)
        pa = pa - (dt / eps) * divergence(un, vn, h)
        pa -= pa.mean()
        ua, va = un, vn
        # projection step (div-free, all forms coincide)
        Cu, Cv = convection(up, vp, h)
        us = up + dt * (-Cu + nu * lap(up, h))
        vs = vp + dt * (-Cv + nu * lap(vp, h))
        phi = poisson_fft(divergence(us, vs, h) / dt, h)
        gx, gy = grad_p(phi, h)
        up, vp = us - dt * gx, vs - dt * gy
        t = n * dt
        Ft = np.exp(-2 * nu * t)
        d = np.sqrt(np.sum((ua - up) ** 2 + (va - vp) ** 2)) / (norm_T / np.exp(-2 * nu * T) * Ft)
        dmax = max(dmax, d)
        if n in rec:
            hist_t.append(t); hist_d.append(float(d))
    e_ac, _ = errors(ua, va, pa, T, nu, grids)
    e_pr, _ = errors(up, vp, phi, T, nu, grids)
    dist = float(np.sqrt(np.sum((ua - up) ** 2 + (va - vp) ** 2)) / norm_T)
    return {"N": N, "nu": nu, "eps": eps, "form": form, "dt": dt, "steps": nsteps,
            "err_ac_exact": e_ac, "err_proj_exact": e_pr, "model_err_T": dist,
            "model_err_max": float(dmax), "C_eps_T": dist / eps,
            "C_eps_max": float(dmax) / eps, "hist_t": hist_t, "hist_d": hist_d}


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    out = os.path.join(root, "results", "raw", "classical", "tg_classical_rev.json")
    res = {}
    t0 = time.time()

    # (1) time-step study at N=64
    print("(1) projection, N=64: error vs time step")
    rows = []
    r = solve_projection(64, 0.05, 1.0)
    rows.append({"dt": r["dt"], "vel": r["vel_rel_l2"], "label": "CFL"})
    print(f"  CFL dt={r['dt']:.3e}  vel={r['vel_rel_l2']:.3e}")
    for dt in [1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4]:
        r = solve_projection(64, 0.05, 1.0, dt_fixed=dt)
        rows.append({"dt": r["dt"], "vel": r["vel_rel_l2"], "label": "fixed"})
        print(f"  dt={r['dt']:.3e}  vel={r['vel_rel_l2']:.3e}")
    res["dt_study_N64"] = rows

    # (2) modelling error free of spatial floor, several grids
    eps_list = [1e-1, 3.16e-2, 1e-2, 3.16e-3, 1e-3, 3.16e-4, 1e-4, 3.16e-5, 1e-5]
    print("\n(2) AC - projection distance on the same grid (conservative form)")
    res["grid"] = []
    for N in [32, 64, 128]:
        for eps in eps_list:
            if N == 128 and eps < 1e-4:
                continue
            r = run_pair(N, 0.05, 1.0, eps)
            res["grid"].append(r)
            print(f"  N={N:4d} eps={eps:.2e}  |uAC-u|={r['err_ac_exact']:.3e}  "
                  f"|uAC-uproj|/eps: T {r['C_eps_T']:.4f}  max {r['C_eps_max']:.4f} "
                  f" [{time.time()-t0:.0f}s]", flush=True)
            json.dump(res, open(out, "w"), indent=1)

    # (3a) viscosity dependence
    print("\n(3a) viscosity dependence, N=64")
    res["nu"] = []
    for nu in [0.01, 0.02, 0.05, 0.1]:
        for eps in [1e-2, 1e-3, 1e-4]:
            r = run_pair(64, nu, 1.0, eps)
            res["nu"].append(r)
            print(f"  nu={nu:.2f} eps={eps:.0e}  C_T={r['C_eps_T']:.4f}  "
                  f"C_max={r['C_eps_max']:.4f}  C_T/nu={r['C_eps_T']/nu:.3f}", flush=True)
            json.dump(res, open(out, "w"), indent=1)

    # (3b) convective form
    print("\n(3b) convective form, N=64, nu=0.05")
    res["form"] = []
    for form in ["cons", "std", "skew"]:
        for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
            r = run_pair(64, 0.05, 1.0, eps, form=form)
            res["form"].append(r)
            print(f"  {form:4s} eps={eps:.0e}  C_T={r['C_eps_T']:.4f}  "
                  f"C_max={r['C_eps_max']:.4f}", flush=True)
            json.dump(res, open(out, "w"), indent=1)

    # (4) time history
    print("\n(4) time history, N=64")
    res["hist"] = []
    for eps in [1e-1, 1e-2, 1e-3]:
        r = run_pair(64, 0.05, 1.0, eps, n_hist=400)
        res["hist"].append(r)
    # dense eps scan to show the phase dependence of the final-time constant
    res["scan"] = []
    for eps in np.geomspace(1e-1, 1e-3, 25):
        r = run_pair(64, 0.05, 1.0, float(eps))
        res["scan"].append({k: r[k] for k in ("eps", "C_eps_T", "C_eps_max")})
    json.dump(res, open(out, "w"), indent=1)
    print(f"\nwrote {out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
