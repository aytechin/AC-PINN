"""Cavity comparison for the MATCOM R1 revision: AC-PINN against the
conventional incompressible PINN (eps=0) at Re=100 and Re=400.

Reports u- and v-centreline relative-L2 errors against Ghia et al. (1982) at
the final time and at earlier times (to show whether the flow is developed),
and draws the four centreline profiles in one figure.

Run from the repo root:
    python src/experiments/test2_lid_driven_cavity/compare_rev.py OUT.png
"""
import json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, HERE)
from run import build_model  # noqa: E402
import ghia1982 as ghia  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R = os.path.join(ROOT, "results", "raw", "test2")
# NB: test2/model.pt is NOT the 7.6% uniform run (overwritten Jul 11 by the
# boundary-layer-sampling run, 17.1%); the Re=100 AC model comes from the R1 rerun.
RUNS = [  # (label, Re, t_max, model path)
    ("AC, continuation, seed 0", 100, 20.0, os.path.join(R, "ac_re100_s0", "model.pt")),
    ("AC, continuation, seed 1", 100, 20.0, os.path.join(R, "ac_re100_s1", "model.pt")),
    ("$\\varepsilon=0$, seed 0", 100, 20.0, os.path.join(R, "incomp_re100", "model.pt")),
    ("$\\varepsilon=0$, seed 1", 100, 20.0, os.path.join(R, "incomp_re100_s1", "model.pt")),
    ("AC, continuation", 400, 30.0, os.path.join(R, "ac_re400", "model.pt")),
    ("$\\varepsilon=0$", 400, 30.0, os.path.join(R, "incomp_re400", "model.pt")),
]
RUNS.insert(4, ("AC, fixed $\\varepsilon$, seed 0", 100, 20.0, os.path.join(R, "fixed_re100", "model.pt")))
RUNS = [r for r in RUNS if os.path.exists(r[3])]
dev = "cpu"


def ev(model, pts):
    with torch.no_grad():
        return model(torch.tensor(pts, dtype=torch.float32, device=dev)).numpy()


def errs(model, Re, t):
    Y = np.array(ghia.Y); X = np.array(ghia.X)
    U = np.array(ghia.U[Re]); V = np.array(ghia.V[Re])
    u = ev(model, np.stack([np.full(len(Y), .5), Y, np.full(len(Y), t)], 1))[:, 0]
    v = ev(model, np.stack([X, np.full(len(X), .5), np.full(len(X), t)], 1))[:, 1]
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return rel(u, U), rel(v, V)


out = sys.argv[1] if len(sys.argv) > 1 else "cavity_compare.png"
fig, ax = plt.subplots(2, 2, figsize=(10, 8))
s = np.linspace(0, 1, 200)
res = []
for k, (lab, Re, T, path) in enumerate(RUNS):
    m = build_model(T, dev, 128, 6, False)
    m.load_state_dict(torch.load(path, map_location=dev)); m.eval()
    hist = {f"{t:g}": errs(m, Re, t) for t in np.linspace(T / 2, T, 5)}
    eu, evv = errs(m, Re, T)
    res.append({"label": lab, "Re": Re, "t_max": T, "err_u": eu, "err_v": evv, "history": hist})
    print(f"Re={Re} {lab:24s} u {eu:.3f}  v {evv:.3f}  | " +
          "  ".join(f"t={t}: {a:.3f}/{b:.3f}" for t, (a, b) in hist.items()), flush=True)
    r = 0 if Re == 100 else 1
    ls = "-" if lab == "AC-PINN" else ("--" if "incomp" in lab else ":")
    uv = ev(m, np.stack([np.full_like(s, .5), s, np.full_like(s, T)], 1))
    uh = ev(m, np.stack([s, np.full_like(s, .5), np.full_like(s, T)], 1))
    ax[r, 0].plot(uv[:, 0], s, ls, label=lab)
    ax[r, 1].plot(s, uh[:, 1], ls, label=lab)
for r, Re in enumerate([100, 400]):
    ax[r, 0].plot(ghia.U[Re], ghia.Y, "ks", ms=4, label="Ghia et al.")
    ax[r, 1].plot(ghia.X, ghia.V[Re], "ks", ms=4, label="Ghia et al.")
    ax[r, 0].set_xlabel("$u$"); ax[r, 0].set_ylabel("$y$"); ax[r, 0].set_title(f"$u$ at $x=0.5$, $Re={Re}$")
    ax[r, 1].set_xlabel("$x$"); ax[r, 1].set_ylabel("$v$"); ax[r, 1].set_title(f"$v$ at $y=0.5$, $Re={Re}$")
    for a in ax[r]: a.legend(fontsize=8); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out, dpi=150)
json.dump(res, open(os.path.join(R, "compare_rev.json"), "w"), indent=1)
print("wrote", out)
