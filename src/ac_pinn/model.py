"""PINN architectures for the AC-PINN project.

A plain tanh MLP plus an optional Fourier-feature input embedding, which helps
the network represent the multi-scale, oscillatory fields that show up in the
Taylor-Green vortex and (later) vortex-shedding tests.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    """Random Fourier feature embedding: x -> [cos(2*pi*B x), sin(2*pi*B x)].

    B is a fixed (non-trainable) Gaussian matrix. `scale` sets the bandwidth;
    larger scale captures higher spatial/temporal frequencies but can make the
    optimisation stiffer, so it is kept modest by default.
    """

    def __init__(self, in_dim: int, num_features: int, scale: float = 1.0):
        super().__init__()
        B = torch.randn(in_dim, num_features) * scale
        self.register_buffer("B", B)
        self.out_dim = 2 * num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * np.pi * (x @ self.B)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)


class MLP(nn.Module):
    """Fully-connected tanh network mapping (x, y, t) -> (u, v, p).

    Parameters
    ----------
    in_dim : coordinate dimension (3 for 2D unsteady: x, y, t).
    out_dim : number of output fields (3: u, v, p).
    width, depth : hidden layer width and number of hidden layers.
    fourier : whether to prepend a Fourier-feature embedding.
    fourier_features, fourier_scale : Fourier embedding hyper-parameters.
    """

    def __init__(
        self,
        in_dim: int = 3,
        out_dim: int = 3,
        width: int = 128,
        depth: int = 5,
        activation: str = "tanh",
        fourier: bool = False,
        fourier_features: int = 64,
        fourier_scale: float = 1.0,
    ):
        super().__init__()
        act = {"tanh": nn.Tanh, "gelu": nn.GELU, "silu": nn.SiLU}[activation]

        self.fourier = None
        first_in = in_dim
        if fourier:
            self.fourier = FourierFeatures(in_dim, fourier_features, fourier_scale)
            first_in = self.fourier.out_dim

        layers: list[nn.Module] = [nn.Linear(first_in, width), act()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), act()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fourier is not None:
            x = self.fourier(x)
        return self.net(x)
