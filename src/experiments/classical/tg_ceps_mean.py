"""Modelling constant C_eps measured the same way as the PINN error metric:
relative velocity error averaged over the six instants t = 0, 0.2, ..., 1.0
(the PINN evaluation instants), for the conservative, standard and skew forms,
together with the final-time and sup-in-time values.  N=64, nu=0.05.
The AC-projection distance on the same grid is used, so no spatial floor."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from tg_classical_rev import run_pair
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
out = os.path.join(root, "results", "raw", "classical", "tg_ceps_mean.json")
rows = []
for form in ["cons", "std", "skew"]:
    for eps in [1e-1, 2.512e-2, 6.31e-3, 1.585e-3]:
        r = run_pair(64, 0.05, 1.0, eps, form=form, n_hist=5)   # t=0.2..1.0
        mean6 = float(np.sum(r["hist_d"]) / 6.0)                 # t=0 contributes 0
        rows.append({"form": form, "eps": eps, "C_mean6": mean6 / eps,
                     "C_T": r["C_eps_T"], "C_max": r["C_eps_max"],
                     "err_ac_exact": r["err_ac_exact"], "hist_d": r["hist_d"]})
        print(f"{form:4s} eps={eps:.3e}  C_mean6={mean6/eps:.4f}  C_T={r['C_eps_T']:.4f}  "
              f"C_max={r['C_eps_max']:.4f}", flush=True)
json.dump(rows, open(out, "w"), indent=1)
