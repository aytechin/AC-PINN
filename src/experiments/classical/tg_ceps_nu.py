"""nu-dependence of the time-averaged modelling constant (standard and
conservative forms), N=64, measured as AC-projection distance."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from tg_classical_rev import run_pair
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
out = os.path.join(root, "results", "raw", "classical", "tg_ceps_nu.json")
rows = []
for form in ["std", "cons"]:
    for nu in [0.01, 0.02, 0.05, 0.1]:
        for eps in [1e-2, 1e-3]:
            r = run_pair(64, nu, 1.0, eps, form=form, n_hist=5)
            m6 = float(np.sum(r["hist_d"]) / 6.0) / eps
            rows.append({"form": form, "nu": nu, "eps": eps, "C_mean6": m6,
                         "C_T": r["C_eps_T"], "C_max": r["C_eps_max"],
                         "grad_part": nu * np.exp(-2 * nu * 1.0) / np.sqrt(2)})
            print(f"{form} nu={nu} eps={eps:.0e} C_mean6={m6:.4f} C_T={r['C_eps_T']:.4f} "
                  f"C_max={r['C_eps_max']:.4f} nuF/sqrt2={nu/np.sqrt(2):.4f}", flush=True)
json.dump(rows, open(out, "w"), indent=1)
