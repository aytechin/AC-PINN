"""Time-averaged modelling constant C_eps = (1/T) int_0^T |u^eps-u|/|u| dt / eps,
computed from a dense time history (400 instants, trapezoidal rule), which is
insensitive to the phase of the acoustic initial layer.  Also final-time and
sup-in-time values.  Part (a): three convective forms, nu=0.05, several eps.
Part (b): standard and conservative forms for nu in {0.01,0.02,0.05,0.1}."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from tg_classical_rev import run_pair
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
out = os.path.join(root, "results", "raw", "classical", "tg_ceps_avg.json")

def avg(r, T=1.0):
    t = np.concatenate([[0.0], r["hist_t"]]); d = np.concatenate([[0.0], r["hist_d"]])
    return float(np.trapz(d, t) / T)

res = {"forms": [], "nu": []}
for form in ["cons", "std", "skew"]:
    for eps in [1e-1, 2.512e-2, 6.31e-3, 1.585e-3, 3.98e-4]:
        r = run_pair(64, 0.05, 1.0, eps, form=form, n_hist=400)
        row = {"form": form, "eps": eps, "C_avg": avg(r) / eps, "C_T": r["C_eps_T"],
               "C_max": r["C_eps_max"]}
        res["forms"].append(row)
        print(f"{form} eps={eps:.3e} C_avg={row['C_avg']:.4f} C_T={row['C_T']:.4f} "
              f"C_max={row['C_max']:.4f}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
for form in ["std", "cons"]:
    for nu in [0.01, 0.02, 0.05, 0.1]:
        for eps in [1e-2, 1e-3]:
            r = run_pair(64, nu, 1.0, eps, form=form, n_hist=400)
            row = {"form": form, "nu": nu, "eps": eps, "C_avg": avg(r) / eps,
                   "C_T": r["C_eps_T"], "C_max": r["C_eps_max"],
                   "grad_part_avg": float(np.mean(nu * np.exp(-2 * nu * np.linspace(0, 1, 401)) / np.sqrt(2)))}
            res["nu"].append(row)
            print(f"{form} nu={nu} eps={eps:.0e} C_avg={row['C_avg']:.4f} C_T={row['C_T']:.4f} "
                  f"C_max={row['C_max']:.4f} grad={row['grad_part_avg']:.4f}", flush=True)
            json.dump(res, open(out, "w"), indent=1)
