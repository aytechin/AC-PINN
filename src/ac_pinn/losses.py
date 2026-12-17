"""Loss terms and adaptive weighting for the AC-PINN.

Total loss = w_pde * L_pde + w_ic * L_ic + w_bc * L_bc.

Two weighting strategies are provided:
  * fixed weights (the plain baseline), and
  * gradient-norm adaptive weights (Wang et al. 2021), which rebalance the terms
    so no single loss dominates the shared trunk's gradients.

The augmented-Lagrangian hook is left for `continuation`/`train` to drive if the
plain + adaptive schemes prove insufficient on the harder tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def mse(r: torch.Tensor) -> torch.Tensor:
    return torch.mean(r**2)


@dataclass
class LossWeights:
    pde: float = 1.0
    ic: float = 1.0
    bc: float = 1.0

    def as_dict(self) -> dict:
        return {"pde": self.pde, "ic": self.ic, "bc": self.bc}


@dataclass
class GradNormWeighter:
    """Adaptive weights from the ratio of gradient magnitudes.

    Keeps a running (EMA) estimate of the weight that balances each loss term's
    gradient norm against the PDE term. Cheap to apply once every `every` steps.
    """

    alpha: float = 0.9  # EMA smoothing
    every: int = 100
    weights: LossWeights = field(default_factory=LossWeights)

    def update(self, losses: dict, shared_params) -> None:
        params = [p for p in shared_params if p.requires_grad]

        def grad_norm(loss):
            g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            sq = sum((gi**2).sum() for gi in g if gi is not None)
            return torch.sqrt(sq + 1e-12)

        gn = {k: grad_norm(v) for k, v in losses.items() if v.requires_grad}
        ref = gn.get("pde")
        if ref is None or ref <= 0:
            return
        for k, g in gn.items():
            if k == "pde" or g <= 0:
                continue
            target = float(ref / g)
            cur = getattr(self.weights, k)
            setattr(self.weights, k, self.alpha * cur + (1 - self.alpha) * target)
