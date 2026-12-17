"""Unsteady artificial-compressibility (AC) formulation of 2D incompressible NS.

Incompressible Navier-Stokes:
    u_t + u u_x + v u_y + p_x - nu (u_xx + u_yy) = 0
    v_t + u v_x + v v_y + p_y - nu (v_xx + v_yy) = 0
    u_x + v_y = 0                                        (incompressibility)

The pressure has no time derivative, which makes the continuity constraint stiff
for a PINN. The artificial-compressibility relaxation replaces the divergence-free
constraint by

    eps * p_t + (u_x + v_y) = 0

with a small parameter eps > 0. As eps -> 0 the true incompressible limit is
recovered; larger eps is easier to optimise. Sweeping eps gives the
divergence-error-vs-eps curves that are the quantitative core of Test 1, and the
`continuation` module walks eps down from easy to hard during training.

`ScaledPINN` wraps a network with input/output scalers so residuals are computed
on the physical fields while the network sees normalised quantities.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .scaling import AffineScaler


class ScaledPINN(nn.Module):
    """Wrap a network with affine input/output scaling.

    forward(X) takes physical coordinates X = [x, y, t] and returns physical
    fields [u, v, p]. Autograd through this module therefore yields physical
    derivatives directly.
    """

    def __init__(self, net: nn.Module, in_scaler: AffineScaler, out_scaler: AffineScaler):
        super().__init__()
        self.net = net
        self.in_scaler = in_scaler
        self.out_scaler = out_scaler

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        Xn = self.in_scaler.normalize(X)
        Yn = self.net(Xn)
        return self.out_scaler.denormalize(Yn)


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y), create_graph=True, retain_graph=True
    )[0]


def ac_residuals(model: nn.Module, X: torch.Tensor, nu: float, eps: float,
                 skew: bool = False):
    """Return (r_mom_x, r_mom_y, r_cont) at collocation points X = [x, y, t].

    X must have requires_grad enabled. Uses the AC continuity relaxation with
    parameter `eps`.

    If `skew` is True the convective term is written in Temam's skew-symmetric
    form  (u.grad)u + 0.5 (div u) u.  The two forms coincide on divergence-free
    fields, but under the AC relaxation div u = -eps p_t is not zero, and only
    the skew form preserves the augmented energy balance

        d/dt [ 0.5||u||^2 + 0.5 eps ||p||^2 ] = -nu ||grad u||^2

    exactly, for every eps.  The convective form is therefore a genuine modelling
    choice here, not a cosmetic rewriting.
    """
    X = X.requires_grad_(True)
    out = model(X)
    u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]

    du = _grad(u, X)
    dv = _grad(v, X)
    dp = _grad(p, X)
    u_x, u_y, u_t = du[:, 0:1], du[:, 1:2], du[:, 2:3]
    v_x, v_y, v_t = dv[:, 0:1], dv[:, 1:2], dv[:, 2:3]
    p_x, p_y, p_t = dp[:, 0:1], dp[:, 1:2], dp[:, 2:3]

    u_xx = _grad(u_x, X)[:, 0:1]
    u_yy = _grad(u_y, X)[:, 1:2]
    v_xx = _grad(v_x, X)[:, 0:1]
    v_yy = _grad(v_y, X)[:, 1:2]

    conv_x = u * u_x + v * u_y
    conv_y = u * v_x + v * v_y
    if skew:
        half_div = 0.5 * (u_x + v_y)
        conv_x = conv_x + half_div * u
        conv_y = conv_y + half_div * v

    r_mom_x = u_t + conv_x + p_x - nu * (u_xx + u_yy)
    r_mom_y = v_t + conv_y + p_y - nu * (v_xx + v_yy)
    r_cont = eps * p_t + (u_x + v_y)
    return r_mom_x, r_mom_y, r_cont


# --------------------------------------------------------------------------- #
# Taylor-Green vortex: exact unsteady solution of incompressible NS on [0,2pi]^2
# --------------------------------------------------------------------------- #

TG_DOMAIN = (0.0, 2.0 * np.pi)  # square domain in x and y


def taylor_green(X: torch.Tensor, nu: float) -> torch.Tensor:
    """Exact Taylor-Green fields [u, v, p] at points X = [x, y, t].

        u =  cos(x) sin(y) F(t)
        v = -sin(x) cos(y) F(t)
        p = -1/4 (cos 2x + cos 2y) F(t)^2,   F(t) = exp(-2 nu t)

    The pressure is fixed to zero mean on the domain (the additive constant is
    irrelevant to the momentum equations but we pin it for clean error metrics).
    """
    x, y, t = X[:, 0:1], X[:, 1:2], X[:, 2:3]
    F = torch.exp(-2.0 * nu * t)
    u = torch.cos(x) * torch.sin(y) * F
    v = -torch.sin(x) * torch.cos(y) * F
    p = -0.25 * (torch.cos(2.0 * x) + torch.cos(2.0 * y)) * F**2
    return torch.cat([u, v, p], dim=1)
