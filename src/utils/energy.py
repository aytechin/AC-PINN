"""Energy-budget diagnostics for the artificial-compressibility system.

For the AC system

    u_t + N(u) + grad p - nu lap u = 0,      eps p_t + div u = 0,

taking the L2 inner product of the momentum equation with u and integrating by
parts over a rectangle Omega gives, with the *skew-symmetric* convective form
N(u) = (u.grad)u + 0.5 (div u) u,

    d/dt E(t) + nu ||grad u||^2 + B(t) = 0,
    E(t) = 0.5||u||^2 + 0.5 eps ||p||^2,
    B(t) = boundary flux of (0.5|u|^2 + p) u.n  minus  nu * (du/dn).u,

so the augmented energy E is non-increasing whenever B >= 0 (in particular for
periodic or no-slip boundaries).  With the *standard* convective form
N(u) = (u.grad)u the same computation leaves an extra term

    S(t) = 0.5 \\int (div u) |u|^2 = -0.5 eps \\int p_t |u|^2,

a spurious energy source of size O(eps) and of indefinite sign.  This module
evaluates every term of the budget by automatic differentiation on a trained
network, so the balance can be checked a posteriori.
"""

from __future__ import annotations

import numpy as np
import torch

from ac_pinn.ac_equations import _grad


def _fields(model, X):
    X = X.clone().requires_grad_(True)
    out = model(X)
    u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]
    du, dv, dp = _grad(u, X), _grad(v, X), _grad(p, X)
    return X, u, v, p, du, dv, dp


def energy_budget(model, t, eps, nu, domain=(0.0, 2.0 * np.pi, 0.0, 2.0 * np.pi),
                  n=96, nb=256, device="cpu", lid=None):
    """Evaluate every term of the AC energy budget at time `t`.

    Parameters
    ----------
    domain : (x0, x1, y0, y1)
    n      : interior quadrature points per direction (midpoint rule)
    nb     : quadrature points per boundary edge
    lid    : optional callable u_wall(x) used only for reporting the lid power
             of the driven-cavity problem; the boundary term is always computed
             from the network itself.

    Returns a dict of floats; `imbalance_std` and `imbalance_skew` are the
    residuals of the budget when the standard / skew convective form is assumed.
    """
    x0, x1, y0, y1 = domain
    area = (x1 - x0) * (y1 - y0)

    # ---- interior (midpoint rule) ----
    xs = torch.linspace(x0, x1, n + 1, device=device)[:-1] + 0.5 * (x1 - x0) / n
    ys = torch.linspace(y0, y1, n + 1, device=device)[:-1] + 0.5 * (y1 - y0) / n
    Xg, Yg = torch.meshgrid(xs, ys, indexing="ij")
    P = torch.stack([Xg.reshape(-1), Yg.reshape(-1),
                     torch.full((n * n,), float(t), device=device)], dim=1)

    _, u, v, p, du, dv, dp = _fields(model, P)
    u_x, u_y, u_t = du[:, 0:1], du[:, 1:2], du[:, 2:3]
    v_x, v_y, v_t = dv[:, 0:1], dv[:, 1:2], dv[:, 2:3]
    p_t = dp[:, 2:3]
    div = u_x + v_y
    q2 = u**2 + v**2

    def vol(f):
        return float(torch.mean(f).detach().cpu()) * area

    E = 0.5 * vol(q2) + 0.5 * eps * vol(p**2)
    dEdt = vol(u * u_t + v * v_t) + eps * vol(p * p_t)
    dissip = nu * vol(u_x**2 + u_y**2 + v_x**2 + v_y**2)
    spurious = 0.5 * vol(div * q2)
    div_rms = float(torch.sqrt(torch.mean(div**2)).detach().cpu())

    # ---- boundary flux ----
    s = torch.linspace(0.0, 1.0, nb + 1, device=device)[:-1] + 0.5 / nb
    edges = []
    #      points,                                    outward normal, arc length
    edges.append((torch.stack([torch.full_like(s, x1), y0 + s * (y1 - y0)], 1),
                  (1.0, 0.0), (y1 - y0)))
    edges.append((torch.stack([torch.full_like(s, x0), y0 + s * (y1 - y0)], 1),
                  (-1.0, 0.0), (y1 - y0)))
    edges.append((torch.stack([x0 + s * (x1 - x0), torch.full_like(s, y1)], 1),
                  (0.0, 1.0), (x1 - x0)))
    edges.append((torch.stack([x0 + s * (x1 - x0), torch.full_like(s, y0)], 1),
                  (0.0, -1.0), (x1 - x0)))

    B_conv = 0.0
    B_visc = 0.0
    for pts, (nx, ny), length in edges:
        Q = torch.cat([pts, torch.full((nb, 1), float(t), device=device)], dim=1)
        _, ub, vb, pb, dub, dvb, _ = _fields(model, Q)
        un = nx * ub + ny * vb
        flux = (0.5 * (ub**2 + vb**2) + pb) * un
        dun_u = ((nx * dub[:, 0:1] + ny * dub[:, 1:2]) * ub
                 + (nx * dvb[:, 0:1] + ny * dvb[:, 1:2]) * vb)
        B_conv += float(torch.mean(flux).detach().cpu()) * length
        B_visc += -nu * float(torch.mean(dun_u).detach().cpu()) * length

    B = B_conv + B_visc
    imb_skew = dEdt + dissip + B
    imb_std = dEdt + dissip - spurious + B
    scale = max(abs(dissip), abs(dEdt), 1e-30)

    return {
        "t": float(t), "E": E, "dEdt": dEdt, "dissipation": dissip,
        "spurious": spurious, "boundary": B, "boundary_conv": B_conv,
        "boundary_visc": B_visc, "div_rms": div_rms,
        "imbalance_std": imb_std, "imbalance_skew": imb_skew,
        "rel_imbalance_std": abs(imb_std) / scale,
        "rel_imbalance_skew": abs(imb_skew) / scale,
        "rel_spurious": abs(spurious) / scale,
    }


def energy_budget_series(model, times, eps, nu, **kw):
    return [energy_budget(model, t, eps, nu, **kw) for t in times]
