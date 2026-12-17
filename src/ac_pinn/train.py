"""Training loop for the AC-PINN with eps-continuation and adaptive weighting.

The trainer is problem-agnostic: an experiment supplies a `Problem` object that
knows how to sample interior/IC/BC points and how to evaluate the reference
(Dirichlet) data for the IC/BC losses. The trainer owns the optimisation, the
eps schedule and the loss bookkeeping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch

from .ac_equations import ac_residuals
from .continuation import EpsSchedule
from .losses import GradNormWeighter, LossWeights, mse


@dataclass
class Problem:
    """Bundles the problem-specific sampling and reference data.

    sample_interior(n) -> (N,3) collocation points [x,y,t]
    sample_ic(n)       -> (points (N,3), targets (N,3)) at t=0
    sample_bc(n)       -> (points (N,3), targets (N,3)) on spatial boundary
    nu                 -> kinematic viscosity
    """

    nu: float
    sample_interior: Callable[[int], torch.Tensor]
    sample_ic: Callable[[int], tuple]
    sample_bc: Callable[[int], tuple]
    # Optional per-component weights on the IC/BC data losses, over [u, v, p].
    # Use e.g. (1, 1, 0) to supervise velocity only (no pressure BC available).
    ic_mask: Optional[tuple] = None
    bc_mask: Optional[tuple] = None


@dataclass
class TrainConfig:
    n_interior: int = 4096
    n_ic: int = 1024
    n_bc: int = 1024
    lr: float = 1e-3
    adaptive_weights: bool = True
    resample_every: int = 0          # 0 = fixed point cloud per stage
    log_every: int = 500
    lbfgs_steps: int = 0             # optional L-BFGS polish at the end
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0
    skew: bool = False               # Temam skew-symmetric convective form
    cont_weight: float = 1.0         # weight of the continuity residual in L_pde


class Trainer:
    def __init__(self, model, problem: Problem, config: TrainConfig):
        self.model = model.to(config.device)
        self.problem = problem
        self.cfg = config
        self.weights = LossWeights(pde=1.0, ic=1.0, bc=1.0)
        self.weighter = GradNormWeighter(weights=self.weights) if config.adaptive_weights else None
        dev = config.device
        self.ic_mask = (torch.tensor(problem.ic_mask, dtype=torch.float32, device=dev)
                        if problem.ic_mask is not None else None)
        self.bc_mask = (torch.tensor(problem.bc_mask, dtype=torch.float32, device=dev)
                        if problem.bc_mask is not None else None)
        self.history = {"epoch": [], "total": [], "pde": [], "ic": [], "bc": [],
                        "w_ic": [], "w_bc": [], "eps": []}

    # ------------------------------------------------------------------ #
    def _loss_terms(self, eps: float, batch):
        dev = self.cfg.device
        Xi, (Xic, Yic, Wic), (Xbc, Ybc, Wbc) = batch
        rx, ry, rc = ac_residuals(self.model, Xi, self.problem.nu, eps,
                                  skew=self.cfg.skew)
        L_pde = mse(rx) + mse(ry) + self.cfg.cont_weight * mse(rc)
        r_ic = self.model(Xic) - Yic
        r_bc = self.model(Xbc) - Ybc
        # Per-point weights (returned by the sampler) take precedence over the
        # uniform per-component mask; either may be absent.
        if Wic is not None:
            r_ic = r_ic * Wic
        elif self.ic_mask is not None:
            r_ic = r_ic * self.ic_mask
        if Wbc is not None:
            r_bc = r_bc * Wbc
        elif self.bc_mask is not None:
            r_bc = r_bc * self.bc_mask
        L_ic = mse(r_ic)
        L_bc = mse(r_bc)
        return {"pde": L_pde, "ic": L_ic, "bc": L_bc}

    @staticmethod
    def _unpack(sample, dev):
        """Accept (X, Y) or (X, Y, W) from a sampler; move to device."""
        X, Y = sample[0].to(dev), sample[1].to(dev)
        W = sample[2].to(dev) if len(sample) > 2 and sample[2] is not None else None
        return X, Y, W

    def _sample_batch(self):
        dev = self.cfg.device
        Xi = self.problem.sample_interior(self.cfg.n_interior).to(dev)
        ic = self._unpack(self.problem.sample_ic(self.cfg.n_ic), dev)
        bc = self._unpack(self.problem.sample_bc(self.cfg.n_bc), dev)
        return Xi, ic, bc

    # ------------------------------------------------------------------ #
    def train(self, schedule: EpsSchedule, on_stage_end: Optional[Callable] = None):
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        shared = list(self.model.parameters())

        epoch = 0
        for stage, eps in enumerate(schedule):
            batch = self._sample_batch()
            for it in range(schedule.epochs_per_stage):
                if self.cfg.resample_every and it % self.cfg.resample_every == 0:
                    batch = self._sample_batch()

                opt.zero_grad()
                losses = self._loss_terms(eps, batch)

                if self.weighter is not None and it % self.weighter.every == 0 and it > 0:
                    self.weighter.update(losses, shared)

                total = (self.weights.pde * losses["pde"]
                         + self.weights.ic * losses["ic"]
                         + self.weights.bc * losses["bc"])
                total.backward()
                opt.step()

                if epoch % self.cfg.log_every == 0:
                    self._log(epoch, total, losses, eps)
                epoch += 1

            if on_stage_end is not None:
                on_stage_end(stage, eps, self)

        if self.cfg.lbfgs_steps > 0:
            self._lbfgs_polish(schedule.values[-1])

        return self.history

    # ------------------------------------------------------------------ #
    def _lbfgs_polish(self, eps: float):
        batch = self._sample_batch()
        opt = torch.optim.LBFGS(self.model.parameters(), max_iter=self.cfg.lbfgs_steps,
                                history_size=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            losses = self._loss_terms(eps, batch)
            total = (self.weights.pde * losses["pde"]
                     + self.weights.ic * losses["ic"]
                     + self.weights.bc * losses["bc"])
            total.backward()
            return total

        opt.step(closure)

    def _log(self, epoch, total, losses, eps):
        self.history["epoch"].append(epoch)
        self.history["total"].append(float(total.detach().cpu()))
        self.history["pde"].append(float(losses["pde"].detach().cpu()))
        self.history["ic"].append(float(losses["ic"].detach().cpu()))
        self.history["bc"].append(float(losses["bc"].detach().cpu()))
        self.history["w_ic"].append(self.weights.ic)
        self.history["w_bc"].append(self.weights.bc)
        self.history["eps"].append(eps)
        print(f"[epoch {epoch:6d}] eps={eps:.2e} total={float(total):.3e} "
              f"pde={float(losses['pde']):.3e} ic={float(losses['ic']):.3e} "
              f"bc={float(losses['bc']):.3e} (w_ic={self.weights.ic:.2f} w_bc={self.weights.bc:.2f})")
