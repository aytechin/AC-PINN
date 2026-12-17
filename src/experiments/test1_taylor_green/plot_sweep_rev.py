"""Figure for the revised eps-sweep (Table 3 of the MATCOM R1 manuscript):
AC-PINN error and divergence against eps, the eps=0 incompressible PINN as a
band, and the error model max(C_eps eps, delta_opt) with C_eps from the
classical solvers and delta_opt from the eps=0 runs.

Run from the repo root:
    python src/experiments/test1_taylor_green/plot_sweep_rev.py OUT.png
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
C_EPS = 4.0e-2
rows = json.load(open(os.path.join(ROOT, "results/raw/test1/sweep_rev/results.json")))["rows"]
out = sys.argv[1] if len(sys.argv) > 1 else "error_vs_eps.png"

def stats(e, key):
    v = np.array([r[key] for r in rows if r["eps"] == e]); return v.mean(), v.std()

eps = sorted({r["eps"] for r in rows if r["eps"] > 0})
vm, vs = zip(*[stats(e, "vel_rel_l2") for e in eps])
dm, ds = zip(*[stats(e, "div_rms") for e in eps])
v0, v0s = stats(0.0, "vel_rel_l2"); d0, d0s = stats(0.0, "div_rms")

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.errorbar(eps, vm, yerr=vs, marker="o", capsize=3, lw=1.5, color="C0", label=r"velocity rel-$L^2$")
ax.errorbar(eps, dm, yerr=ds, marker="s", capsize=3, lw=1.5, color="C1", label="RMS divergence")
xx = np.array([7e-5, 1.4e-1])
ax.axhspan(v0 - v0s, v0 + v0s, color="C0", alpha=0.15, lw=0)
ax.axhline(v0, color="C0", ls=":", lw=1.2, label=r"incompressible PINN ($\varepsilon=0$), velocity")
ax.axhspan(d0 - d0s, d0 + d0s, color="C1", alpha=0.15, lw=0)
ax.axhline(d0, color="C1", ls=":", lw=1.2, label=r"incompressible PINN, divergence")
xm = np.logspace(np.log10(xx[0]), np.log10(xx[1]), 200)
ax.plot(xm, np.maximum(C_EPS * xm, v0), "k--", lw=1.2,
        label=r"model $\max(C_\varepsilon\varepsilon,\delta_{\mathrm{opt}})$")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*xx)
ax.set_xlabel(r"artificial compressibility $\varepsilon$"); ax.set_ylabel("error")
ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
print("wrote", out)
