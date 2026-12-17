"""Figure: (a) time history of the AC modelling error / eps (conservative form,
N=64), showing the acoustic initial layer; (b) time-averaged C_eps against nu
(standard form, eps=1e-2) with the gradient part nu F/sqrt2 of the expansion."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
h = json.load(open(os.path.join(root, "results/raw/classical/tg_classical_rev.json")))["hist"]
a = json.load(open(os.path.join(root, "results/raw/classical/tg_ceps_avg.json")))["nu"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for r, c in zip(h, ["C0", "C1", "C2"]):
    t = np.concatenate([[0], r["hist_t"]]); d = np.concatenate([[0], r["hist_d"]]) / r["eps"]
    ax[0].plot(t, d, c, lw=1.0, label=fr"$\varepsilon={r['eps']:g}$")
nu = 0.05; tt = np.linspace(0, 1, 200)
ax[0].plot(tt, nu * np.exp(-2 * nu * tt) / np.sqrt(2), "k--", lw=1.2, label=r"$\nu F/\sqrt{2}$")
ax[0].set_xlabel("$t$"); ax[0].set_ylabel(r"$\|u^\varepsilon-u\|/(\varepsilon\|u\|)$")
ax[0].set_title("(a) modelling error over time"); ax[0].legend(fontsize=8)
s = [r for r in a if r["form"] == "std" and r["eps"] == 1e-2]
nus = [r["nu"] for r in s]
ax[1].loglog(nus, [r["C_avg"] for r in s], "o-", label=r"measured $C_\varepsilon$ (time average)")
ax[1].loglog(nus, [r["C_max"] for r in s], "s-", label="measured, sup over $t$")
ax[1].loglog(nus, [r["grad_part_avg"] for r in s], "k--", label=r"gradient part $\nu F/\sqrt{2}$")
ax[1].set_xlabel(r"$\nu$"); ax[1].set_ylabel(r"$C_\varepsilon$")
ax[1].set_title(r"(b) dependence on viscosity"); ax[1].legend(fontsize=8)
ax[1].grid(True, which="both", alpha=0.3)
fig.tight_layout()
out = os.path.join(root, "paper", "figures", "classical", "ceps_history_nu.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200); print(out)
