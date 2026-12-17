"""A posteriori evaluation of Theorem 4 (and its boundary extension) on trained
Taylor-Green networks.

For each saved model this script evaluates, on a quadrature grid that is
independent of the training points (midpoint rule in space, trapezoidal rule
in time):

  R_m(t)  = ||r_m(t)||^2   momentum residual of the form actually trained
  R_ms(t) = ||r_m + (1/2)(div u) u||^2   the skew residual of the same network
  R_c(t)  = ||r_c(t)||^2   continuity residual  eps p_t + div u
  Phi_0   = ||e(0)||^2 + eps ||q(0)||^2   initial misfit (computable: the
            initial data are known)
  b(t)    = ||u_theta - g||_{L^2(boundary)}   boundary misfit (computable: the
            boundary data g are known)
  K(t)    = ||q||_{L^2(bdry)} + nu ||d_n e||_{L^2(bdry)} + (1/2)||g.n||_inf b(t),
            the trace factor multiplying b(t); it involves the unknown solution
            and is evaluated here with the exact incompressible solution in
            place of (u^eps, p^eps), which changes it only at O(eps)
  M_theta = ||grad u_theta||_inf + ||u_theta||_inf^2 / (4 nu)  (sup over the grid)

and assembles the bound

  ||e(t)||^2 + eps ||q(t)||^2 <= exp((2M+1)t) [Phi_0 + int_0^t (R_ms + R_c/eps)
                                             + 2 int_0^t K b ]

which is compared against the true error ||u_theta - u|| of the exact
Taylor-Green solution.  The relation to the training loss is also recorded:
the space-time integrals equal |Omega| T times the mean-square residuals.

Run from the repo root:
    python src/experiments/test1_taylor_green/apost_eval.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(SRC, ".."))

from ac_pinn.ac_equations import taylor_green, _grad, TG_DOMAIN  # noqa: E402
from run import build_model  # noqa: E402

LO, HI = TG_DOMAIN
AREA = (HI - LO) ** 2


def fields_and_derivs(model, X):
    X = X.clone().requires_grad_(True)
    out = model(X)
    u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]
    du, dv, dp = _grad(u, X), _grad(v, X), _grad(p, X)
    u_xx = _grad(du[:, 0:1], X)[:, 0:1]; u_yy = _grad(du[:, 1:2], X)[:, 1:2]
    v_xx = _grad(dv[:, 0:1], X)[:, 0:1]; v_yy = _grad(dv[:, 1:2], X)[:, 1:2]
    return u, v, p, du, dv, dp, u_xx + u_yy, v_xx + v_yy


def evaluate(model, eps, nu, T=1.0, n=96, nt=41, nb=400, device="cuda", skew=False):
    h = (HI - LO) / n
    xs = torch.linspace(LO, HI, n + 1, device=device)[:-1] + 0.5 * h
    Xg, Yg = torch.meshgrid(xs, xs, indexing="ij")
    xy = torch.stack([Xg.reshape(-1), Yg.reshape(-1)], 1)
    s = torch.linspace(LO, HI, nb + 1, device=device)[:-1] + 0.5 * (HI - LO) / nb
    # boundary: (points, outward normal)
    edges = [(torch.stack([torch.full_like(s, HI), s], 1), (1.0, 0.0)),
             (torch.stack([torch.full_like(s, LO), s], 1), (-1.0, 0.0)),
             (torch.stack([s, torch.full_like(s, HI)], 1), (0.0, 1.0)),
             (torch.stack([s, torch.full_like(s, LO)], 1), (0.0, -1.0))]
    ts = np.linspace(0.0, T, nt)
    rows = []
    gmax = umax = ptmax = 0.0
    for t in ts:
        X = torch.cat([xy, torch.full((xy.shape[0], 1), float(t), device=device)], 1)
        u, v, p, du, dv, dp, lu, lv = fields_and_derivs(model, X)
        ux, uy, ut = du[:, 0:1], du[:, 1:2], du[:, 2:3]
        vx, vy, vt = dv[:, 0:1], dv[:, 1:2], dv[:, 2:3]
        px, py, pt = dp[:, 0:1], dp[:, 1:2], dp[:, 2:3]
        div = ux + vy
        cx = u * ux + v * uy; cy = u * vx + v * vy
        if skew:
            cx = cx + 0.5 * div * u; cy = cy + 0.5 * div * v
        rmx = ut + cx + px - nu * lu
        rmy = vt + cy + py - nu * lv
        # skew residual of the same network (equal to rm if trained skew)
        add = 0.0 if skew else 0.5
        rsx = rmx + add * div * u; rsy = rmy + add * div * v
        rc = eps * pt + div
        ex = taylor_green(X, nu)
        e2 = (u - ex[:, 0:1]) ** 2 + (v - ex[:, 1:2]) ** 2
        q2 = (p - ex[:, 2:3]) ** 2
        vol = lambda f: float(f.mean().detach()) * AREA
        gnorm = torch.sqrt(ux ** 2 + uy ** 2 + vx ** 2 + vy ** 2)
        gmax = max(gmax, float(gnorm.max())); umax = max(umax, float((u ** 2 + v ** 2).max()))
        ptmax = max(ptmax, float(pt.abs().max()))
        # boundary terms
        b2 = qb2 = dn2 = 0.0; gn_inf = 0.0
        for pts, (nx, ny) in edges:
            Q = torch.cat([pts, torch.full((nb, 1), float(t), device=device)], 1)
            Qr = Q.clone().requires_grad_(True)
            ob = model(Qr)
            exb = taylor_green(Qr, nu)
            eb = ob - exb                          # (u,v,p) misfit on the edge
            dux = _grad(eb[:, 0:1], Qr); dvx = _grad(eb[:, 1:2], Qr)
            dn_u = nx * dux[:, 0:1] + ny * dux[:, 1:2]
            dn_v = nx * dvx[:, 0:1] + ny * dvx[:, 1:2]
            L = HI - LO
            b2 += float((eb[:, 0] ** 2 + eb[:, 1] ** 2).mean().detach()) * L
            qb2 += float((eb[:, 2] ** 2).mean().detach()) * L
            dn2 += float((dn_u ** 2 + dn_v ** 2).mean().detach()) * L
            gn_inf = max(gn_inf, float((nx * exb[:, 0] + ny * exb[:, 1]).abs().max()))
        b = np.sqrt(b2)
        K = np.sqrt(qb2) + nu * np.sqrt(dn2) + 0.5 * gn_inf * b
        rows.append({"t": float(t),
                     "Rm": vol(rmx ** 2 + rmy ** 2), "Rms": vol(rsx ** 2 + rsy ** 2),
                     "Rc": vol(rc ** 2), "div2": vol(div ** 2),
                     "e2": vol(e2), "q2": vol(q2),
                     "u2": vol(ex[:, 0:1] ** 2 + ex[:, 1:2] ** 2),
                     "b": b, "K": K})
        del u, v, p, du, dv, dp, lu, lv
    M = gmax + umax / (4.0 * nu)
    # standard-form variant: M_std = ||grad u_theta||_inf + (eps/2)||p^eps_t||_inf,
    # with the network's ||p_t||_inf as a surrogate for the unknown one
    M_std = gmax + 0.5 * eps * ptmax
    tt = np.array([r["t"] for r in rows])
    cum = lambda key, f=lambda x: x: np.concatenate(
        [[0.0], np.cumsum(0.5 * (f(np.array([r[key] for r in rows]))[1:]
                                 + f(np.array([r[key] for r in rows]))[:-1]) * np.diff(tt))])
    I_m = cum("Rms")
    I_mstd = cum("Rm")
    I_c = cum("Rc") / eps if eps > 0 else np.full(len(tt), np.inf)
    Kb = np.array([r["K"] * r["b"] for r in rows])
    I_b = np.concatenate([[0.0], np.cumsum(0.5 * (Kb[1:] + Kb[:-1]) * np.diff(tt))])
    Phi0 = rows[0]["e2"] + eps * rows[0]["q2"]
    amp = np.exp((2 * M + 1) * tt)
    bound2 = amp * (Phi0 + I_m + I_c + 2 * I_b)
    amp_std = np.exp((2 * M_std + 1) * tt)
    bound2_std = amp_std * (Phi0 + I_mstd + I_c + 2 * I_b)
    true = np.sqrt([r["e2"] for r in rows])
    unorm = np.sqrt([r["u2"] for r in rows])
    out = {
        "eps": eps, "M_theta": M, "grad_inf": gmax, "u_inf": float(np.sqrt(umax)),
        "amp_T": float(np.sqrt(amp[-1])),
        "Phi0": Phi0, "I_m_T": float(I_m[-1]), "I_mstd_T": float(I_mstd[-1]),
        "I_c_T": float(I_c[-1]), "I_c_raw_T": float(cum("Rc")[-1]),
        "I_b_T": float(2 * I_b[-1]),
        "bracket_T": float(Phi0 + I_m[-1] + I_c[-1] + 2 * I_b[-1]),
        "eta_T": float(np.sqrt(bound2[-1])), "true_T": float(true[-1]),
        "eta_rel_T": float(np.sqrt(bound2[-1]) / unorm[-1]),
        "true_rel_T": float(true[-1] / unorm[-1]),
        "effectivity_T": float(np.sqrt(bound2[-1]) / true[-1]),
        "eta_noamp_T": float(np.sqrt(Phi0 + I_m[-1] + I_c[-1] + 2 * I_b[-1])),
        "M_std": M_std, "pt_inf": ptmax, "amp_std_T": float(np.sqrt(amp_std[-1])),
        "eta_std_T": float(np.sqrt(bound2_std[-1])),
        "eta_std_rel_T": float(np.sqrt(bound2_std[-1]) / unorm[-1]),
        "effectivity_std_T": float(np.sqrt(bound2_std[-1]) / true[-1]),
        "mean_Rm_density": float(np.mean([r["Rm"] for r in rows]) / AREA),
        "mean_Rc_density": float(np.mean([r["Rc"] for r in rows]) / AREA),
        "series": {"t": tt.tolist(), "eta": np.sqrt(bound2).tolist(),
                   "eta_std": np.sqrt(bound2_std).tolist(),
                   "true": true.tolist(), "unorm": unorm.tolist(),
                   "b": [r["b"] for r in rows], "K": [r["K"] for r in rows]},
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(ROOT, "results", "raw", "test1", "sweep_rev"))
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra model files as path:eps")
    ap.add_argument("--cert_eps", type=float, nargs="*",
                    default=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3],
                    help="eps values at which to certify the eps=0 networks")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = json.load(open(os.path.join(args.dir, "results.json")))["rows"]
    out = []
    jobs = [(os.path.join(args.dir, "models", r["model"]), r["eps"], r["seed"]) for r in res]
    for e in args.extra:
        path, eps = e.rsplit(":", 1)
        jobs.append((path, float(eps), -1))
    for path, eps, seed in jobs:
        model = build_model(args.nu, 1.0, device, False, 128, 5)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        # an eps=0 network is certified against the AC system at several eps
        eps_eval = [eps] if eps > 0 else args.cert_eps
        for ee in eps_eval:
            r = evaluate(model, ee, args.nu, device=device)
            r.update({"eps_train": eps, "seed": seed, "model": os.path.basename(path)})
            out.append(r)
            print(f"eps_train={eps:.2e} eps_eval={ee:.2e} seed={seed}  M={r['M_theta']:.2f} "
                  f"amp={r['amp_T']:.2e}  Phi0={r['Phi0']:.2e} Im={r['I_m_T']:.2e} "
                  f"Ic/eps={r['I_c_T']:.2e} Ib={r['I_b_T']:.2e}  "
                  f"eta_rel={r['eta_rel_T']:.2e} true_rel={r['true_rel_T']:.2e} "
                  f"noamp={r['eta_noamp_T']:.2e} eta_std_rel={r['eta_std_rel_T']:.2e} "
                  f"amp_std={r['amp_std_T']:.2f}", flush=True)
        json.dump(out, open(os.path.join(args.dir, "apost.json"), "w"))


if __name__ == "__main__":
    main()
