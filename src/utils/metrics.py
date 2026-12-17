"""Error and diagnostic metrics for the AC-PINN experiments."""

from __future__ import annotations

import numpy as np
import torch

from ac_pinn.ac_equations import _grad


def relative_l2(pred: np.ndarray, exact: np.ndarray) -> float:
    """Relative L2 error ||pred - exact|| / ||exact||."""
    num = np.linalg.norm((pred - exact).ravel())
    den = np.linalg.norm(exact.ravel()) + 1e-12
    return float(num / den)


def field_errors(pred: np.ndarray, exact: np.ndarray) -> dict:
    """Per-field relative L2 errors. Columns are [u, v, p]."""
    names = ["u", "v", "p"]
    out = {n: relative_l2(pred[:, i], exact[:, i]) for i, n in enumerate(names)}
    # velocity magnitude (u,v) combined
    out["vel"] = relative_l2(pred[:, 0:2], exact[:, 0:2])
    return out


@torch.no_grad()
def _noop():  # placeholder to keep torch imported for type parity
    pass


def divergence_l2(model, X: torch.Tensor) -> float:
    """RMS of the velocity divergence u_x + v_y over points X = [x, y, t]."""
    X = X.clone().requires_grad_(True)
    out = model(X)
    u, v = out[:, 0:1], out[:, 1:2]
    u_x = _grad(u, X)[:, 0:1]
    v_y = _grad(v, X)[:, 1:2]
    div = u_x + v_y
    return float(torch.sqrt(torch.mean(div**2)).detach().cpu())
