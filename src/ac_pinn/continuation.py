"""Epsilon-continuation / warm-start scheduler for the AC parameter.

The artificial-compressibility parameter eps controls how strongly pressure is
coupled to divergence. Large eps is easy to optimise but far from incompressible;
small eps is the physical target but stiff. Continuation trains at a sequence of
decreasing eps values, warm-starting each stage from the previous stage's weights.

`EpsSchedule.geometric` builds a log-spaced ladder from eps_start down to eps_end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EpsSchedule:
    values: list[float]
    epochs_per_stage: int

    @classmethod
    def geometric(cls, eps_start: float, eps_end: float, n_stages: int,
                  epochs_per_stage: int) -> "EpsSchedule":
        if n_stages == 1:
            vals = [eps_end]
        else:
            vals = list(np.geomspace(eps_start, eps_end, n_stages))
        return cls(values=[float(v) for v in vals], epochs_per_stage=epochs_per_stage)

    @classmethod
    def constant(cls, eps: float, epochs: int) -> "EpsSchedule":
        return cls(values=[float(eps)], epochs_per_stage=epochs)

    def __iter__(self):
        return iter(self.values)

    @property
    def total_epochs(self) -> int:
        return len(self.values) * self.epochs_per_stage
