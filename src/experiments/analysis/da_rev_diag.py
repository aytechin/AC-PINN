"""Revision diagnostics for the cylinder data-assimilation runs.

Applies the same refined shedding-frequency estimator, wake-band error and
off-sensor error as reanalyse.py (da_diagnostics) to every DA checkpoint given
on the command line, so that revision runs are scored identically to the
originally reported ones.

Usage (from repo root, CPU is fine):
    CUDA_VISIBLE_DEVICES="" python src/experiments/analysis/da_rev_diag.py \
        _mixed_invnu:300:mixed _mixed_invnu_incomp:300:mixed ...
Writes results/raw/analysis/da_rev.json
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import reanalyse as R  # noqa: E402


def main(specs):
    d3 = os.path.join(R.SRC, "experiments", "test3_cylinder_wake")
    sys.path.insert(0, d3)
    fwd = R.load_module("run", os.path.join(d3, "run.py"))
    rda = R.load_module("wake_run_da", os.path.join(d3, "run_da.py"))
    fem_path = os.path.join(R.RAW, "test3", "fem_reference.npz")
    d = np.load(fem_path)
    t_max = float(d["t"][-1] - d["t"][0])
    out = {}
    for spec in specs:
        tag, n_sensors, region = spec.split(":")
        path = os.path.join(R.RAW, "test3", f"model_da{tag}.pt")
        mpath = os.path.join(R.RAW, "test3", f"metrics_da{tag}.json")
        if not os.path.exists(path):
            print("missing", path); continue
        model = fwd.build_model(t_max, R.DEV, 160, 7, fourier=True)
        model.load_state_dict(torch.load(path, map_location=R.DEV))
        model.eval()
        tp, vp = fwd.probe_timeseries(model, R.DEV, t_max, n=4000)
        est = R.spectral_estimate(tp, vp, frac=1.0)
        _, _, _, fem = rda.load_fem(fem_path, int(n_sensors), 0, region=region)
        rel_all = rda.field_rel_l2(model, fem, R.DEV)
        rel_off = rda.field_rel_l2(model, fem, R.DEV, exclude_xy=fem["sensor_xy"])
        m = json.load(open(mpath)) if os.path.exists(mpath) else {}
        nu = m.get("nu_recovered", m.get("nu"))
        out[tag] = {"St_fft": est["f_fft"], "St_zc": est["f_zerocross"],
                    "St_zc_sd": est["f_zerocross_sd"], "rel_l2": rel_all,
                    "rel_l2_off": rel_off, "nu": nu}
        print(tag, out[tag], flush=True)
    o = os.path.join(R.RAW, "analysis", "da_rev.json")
    json.dump(out, open(o, "w"), indent=2)
    print("wrote", o)


if __name__ == "__main__":
    main(sys.argv[1:])
