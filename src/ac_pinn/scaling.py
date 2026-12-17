"""VS-PINN-style variable scaling.

The network sees normalised inputs (roughly zero-mean / unit-range) and produces
normalised outputs that are de-scaled back to physical units before the PDE
residual is evaluated. This keeps the tanh network in a well-conditioned regime
and is one of the first "fixes" the roadmap allows if plain training struggles.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AffineScaler:
    """Affine map physical <-> normalised: n = (p - mu) / sigma."""

    mu: torch.Tensor
    sigma: torch.Tensor

    def to(self, device) -> "AffineScaler":
        return AffineScaler(self.mu.to(device), self.sigma.to(device))

    def normalize(self, p: torch.Tensor) -> torch.Tensor:
        return (p - self.mu) / self.sigma

    def denormalize(self, n: torch.Tensor) -> torch.Tensor:
        return n * self.sigma + self.mu

    # For derivatives: d(physical)/d(input_physical) requires chain-rule factors.
    # We differentiate the physical output w.r.t. physical inputs directly in the
    # residual code, so scalers are only used to feed/read the network.


def scaler_from_bounds(lo, hi, device=None) -> AffineScaler:
    """Build a scaler that maps [lo, hi] -> roughly [-1, 1]."""
    lo = torch.as_tensor(lo, dtype=torch.float32)
    hi = torch.as_tensor(hi, dtype=torch.float32)
    mu = 0.5 * (hi + lo)
    sigma = 0.5 * (hi - lo)
    s = AffineScaler(mu, sigma)
    return s.to(device) if device is not None else s
