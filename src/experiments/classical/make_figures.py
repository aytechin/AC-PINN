"""Figures for the classical-solver comparison on the Taylor-Green vortex.

Produces paper/figures/classical/classical_comparison.png with three panels:

  (a) accuracy against wall-clock cost for the MAC projection solver, the
      classical explicit AC solver and the AC-PINN;
  (b) velocity error against eps for the classical AC solver and the AC-PINN,
      with the error model max(C_eps eps, delta_opt);
  (c) cost against eps, normalised to the eps = 0.1 value of each method, which
      exposes the eps^{-1/2} acoustic time-step restriction of the classical
      solver and its absence in the network.

Run from the repo root:
    python src/experiments/classical/make_figures.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RAW = os.path.join(ROOT, "results", "raw")
OUT = os.path.join(ROOT, "paper", "figures", "classical")

# calibration constants quoted in the paper
C_EPS = 4.4e-2          # modelling constant, from the classical AC solver
DELTA_OPT = 2.7e-3      # AC-PINN optimisation floor, from the small-eps plateau
PINN_TRAIN_S = 1199.0   # wall time of the eps-continuation run
PINN_ERR = 9.49e-4


def main():
    os.makedirs(OUT, exist_ok=True)
    cls = json.load(open(os.path.join(RAW, "classical", "tg_classical.json")))
    sweep = json.load(open(os.path.join(RAW, "test1", "eps_sweep.json")))

    proj = cls["projection"]
    ac = cls["ac"]
    eps_p = np.array(sweep["eps"])
    err_p = np.array(sweep["vel_mean"])
    sd_p = np.array(sweep["vel_std"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # ---- (a) cost vs accuracy ------------------------------------------- #
    ax = axes[0]
    ax.loglog([r["wall_s"] for r in proj], [r["vel_rel_l2"] for r in proj],
              "o-", color="#1f77b4", label="MAC projection")
    for r in proj[::2]:
        ax.annotate(f"$N={r['N']}$", (r["wall_s"], r["vel_rel_l2"]),
                    textcoords="offset points", xytext=(4, 5), fontsize=8,
                    color="#1f77b4")
    ax.loglog([r["wall_s"] for r in ac], [r["vel_rel_l2"] for r in ac],
              "s--", color="#2ca02c", label=r"classical AC ($N=64$)")
    ax.loglog([PINN_TRAIN_S], [PINN_ERR], "*", ms=16, color="#d62728",
              label="AC-PINN (continuation)")
    ax.set_xlabel("wall-clock time [s]")
    ax.set_ylabel(r"velocity rel-$L_2$")
    ax.set_title("(a) accuracy per unit cost")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # ---- (b) error vs eps ----------------------------------------------- #
    ax = axes[1]
    e_ac = np.array([r["eps"] for r in ac])
    v_ac = np.array([r["vel_rel_l2"] for r in ac])
    ax.loglog(e_ac, v_ac, "s--", color="#2ca02c",
              label="classical AC (modelling error only)")
    ax.errorbar(eps_p, err_p, yerr=sd_p, fmt="o-", color="#d62728", capsize=3,
                label="AC-PINN, fixed $\\varepsilon$ (3 seeds)")
    grid = np.geomspace(5e-5, 2e-1, 100)
    ax.loglog(grid, C_EPS * grid, ":", color="k", lw=1,
              label=r"$C_\varepsilon\,\varepsilon$, $C_\varepsilon=4.4\times10^{-2}$")
    ax.loglog(grid, np.maximum(C_EPS * grid, DELTA_OPT), "-", color="k", lw=1.2,
              alpha=0.6,
              label=r"$\max(C_\varepsilon\varepsilon,\delta_{\rm opt})$")
    ax.axhline(DELTA_OPT, color="0.5", lw=0.8, ls="-.")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(r"velocity rel-$L_2$")
    ax.set_title("(b) modelling error and optimisation floor")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")

    # ---- (c) cost vs eps ------------------------------------------------ #
    ax = axes[2]
    steps = np.array([r["steps"] for r in ac], float)
    ax.loglog(e_ac, steps / steps[0], "s--", color="#2ca02c",
              label="classical AC: time steps")
    ax.loglog(grid, (grid / e_ac[0]) ** -0.5, ":", color="k", lw=1,
              label=r"$\varepsilon^{-1/2}$")
    ax.loglog(eps_p, np.ones_like(eps_p), "o-", color="#d62728",
              label="AC-PINN: training epochs")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(r"cost relative to $\varepsilon=10^{-1}$")
    ax.set_title("(c) cost of tightening the relaxation")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    path = os.path.join(OUT, "classical_comparison.png")
    fig.savefig(path, dpi=170)
    print("wrote", path)


if __name__ == "__main__":
    main()
