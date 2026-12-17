"""Post-hoc diagnostics on the trained AC-PINN checkpoints.

Everything here is evaluated from saved weights; no retraining is involved.

  taylor-green : augmented energy budget over the simulation window, and the
                 error incurred when the network is evaluated *outside* the
                 training time window (temporal generalisation).
  cavity       : energy budget with the lid power as the only source term.
  cylinder DA  : a properly resolved shedding-frequency estimate (the naive
                 half-window FFT used during training has a bin width of 0.067
                 in Strouhal number, which is larger than the discrepancy being
                 reported), the reconstruction error at sensor and off-sensor
                 locations, and the RMS divergence of the reconstruction on the
                 same finite-difference stencil used for the classical baselines.

Run from the repo root:
    python src/experiments/analysis/reanalyse.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, SRC)
ROOT = os.path.abspath(os.path.join(SRC, ".."))
RAW = os.path.join(ROOT, "results", "raw")

from ac_pinn.ac_equations import taylor_green, TG_DOMAIN, _grad  # noqa: E402
from utils import metrics  # noqa: E402
from utils.energy import energy_budget  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_module(name, path):
    """Import a file as a uniquely named module.

    The three experiment folders each contain a `run.py`, so plain `import run`
    would return whichever one was imported first.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
def spectral_estimate(t, v, pad=16, frac=0.5):
    """Shedding frequency from a probe signal, with an honest error bar.

    Two independent estimates are returned: a zero-padded FFT peak refined by
    parabolic interpolation, and the mean interval between upward zero
    crossings (whose scatter gives a standard deviation).  The raw FFT bin
    width is reported so that agreement claims can be read against it.
    """
    v = np.asarray(v, float)
    t = np.asarray(t, float)
    half = int(len(t) * (1.0 - frac))
    tt, vv = t[half:], v[half:] - np.mean(v[half:])
    dt = tt[1] - tt[0]
    n = len(vv)
    bin_width = 1.0 / (n * dt)

    w = np.hanning(n)
    spec = np.abs(np.fft.rfft(vv * w, n=pad * n))
    freqs = np.fft.rfftfreq(pad * n, dt)
    k = int(np.argmax(spec[1:]) + 1)
    if 0 < k < len(spec) - 1:
        a, b, c = np.log(spec[k - 1] + 1e-300), np.log(spec[k] + 1e-300), np.log(spec[k + 1] + 1e-300)
        delta = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    else:
        delta = 0.0
    f_fft = float(freqs[k] + delta * (freqs[1] - freqs[0]))

    s = np.sign(vv)
    cross = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(cross) >= 3:
        # linear interpolation of each crossing instant
        tc = np.array([tt[i] + dt * (-vv[i]) / (vv[i + 1] - vv[i]) for i in cross])
        per = np.diff(tc)
        f_zc, f_zc_sd = float(1.0 / per.mean()), float(per.std() / per.mean() ** 2)
    else:
        f_zc, f_zc_sd = float("nan"), float("nan")
    return {"f_fft": f_fft, "f_zerocross": f_zc, "f_zerocross_sd": f_zc_sd,
            "raw_bin_width": float(bin_width), "n_periods": float((tt[-1] - tt[0]) * f_fft)}


# --------------------------------------------------------------------------- #
def taylor_green_diagnostics(out):
    tg = load_module("tg_run", os.path.join(SRC, "experiments",
                                            "test1_taylor_green", "run.py"))

    cfg = json.load(open(os.path.join(RAW, "test1", "metrics.json")))["config"]
    nu, t_max, eps = cfg["nu"], cfg["t_max"], cfg["eps"]
    model = tg.build_model(nu, t_max, DEV, cfg["fourier"], cfg["width"], cfg["depth"])
    model.load_state_dict(torch.load(os.path.join(RAW, "test1", "model.pt"),
                                     map_location=DEV))
    model.eval()

    budgets = [energy_budget(model, t, eps, nu, n=128, nb=512, device=DEV)
               for t in np.linspace(0.05, t_max, 6)]
    out["taylor_green_energy"] = budgets
    print("Taylor-Green energy budget (standard convective form):")
    print("     t        E        dE/dt   nu|grad u|^2   spurious S   boundary   "
          "rel imbalance")
    for b in budgets:
        print(f"{b['t']:6.2f} {b['E']:9.4f} {b['dEdt']:11.3e} {b['dissipation']:12.3e} "
              f"{b['spurious']:12.3e} {b['boundary']:10.2e} {b['rel_imbalance_std']:12.3e}")

    # temporal generalisation: the network was trained on t in [0, t_max]
    ext = []
    for t in [0.5, 1.0, 1.25, 1.5, 2.0]:
        _, _, pred, exact, Xt = tg.eval_grid(model, nu, t, n=80, device=DEV)
        fe = metrics.field_errors(pred, exact)
        ext.append({"t": t, "vel_rel_l2": fe["vel"], "p_rel_l2": fe["p"],
                    "div_rms": metrics.divergence_l2(model, Xt),
                    "extrapolated": t > t_max})
        print(f"  t={t:4.2f} {'(extrapolated)' if t > t_max else '(in window) '}"
              f"  vel rel-L2 {fe['vel']:.3e}   div {ext[-1]['div_rms']:.3e}")
    out["taylor_green_extrapolation"] = ext
    return out


# --------------------------------------------------------------------------- #
def cavity_diagnostics(out):
    cav = load_module("cav_run", os.path.join(SRC, "experiments",
                                              "test2_lid_driven_cavity", "run.py"))

    cfg = json.load(open(os.path.join(RAW, "test2", "metrics.json")))["config"]
    nu, t_max, eps = 1.0 / cfg["Re"], cfg["t_max"], cfg["eps"]
    model = cav.build_model(t_max, DEV, cfg["width"], cfg["depth"],
                            cfg.get("fourier", False))
    model.load_state_dict(torch.load(os.path.join(RAW, "test2", "model.pt"),
                                     map_location=DEV))
    model.eval()

    budgets = [energy_budget(model, t, eps, nu, domain=(0.0, 1.0, 0.0, 1.0),
                             n=128, nb=512, device=DEV)
               for t in [0.25 * t_max, 0.5 * t_max, 0.75 * t_max, t_max]]
    out["cavity_energy"] = budgets
    print("\nLid-driven cavity energy budget (lid power enters through B_visc):")
    print("     t        E        dE/dt   nu|grad u|^2   lid power   rel imbalance")
    for b in budgets:
        print(f"{b['t']:6.2f} {b['E']:9.5f} {b['dEdt']:11.3e} {b['dissipation']:12.3e} "
              f"{-b['boundary_visc']:11.3e} {b['rel_imbalance_std']:12.3e}")
    return out


# --------------------------------------------------------------------------- #
def da_diagnostics(out):
    d3 = os.path.join(SRC, "experiments", "test3_cylinder_wake")
    sys.path.insert(0, d3)
    fwd = load_module("run", os.path.join(d3, "run.py"))
    rda = load_module("wake_run_da", os.path.join(d3, "run_da.py"))

    fem_path = os.path.join(RAW, "test3", "fem_reference.npz")
    d = np.load(fem_path)
    x, y, t, U = d["x"], d["y"], d["t"], d["u"]
    tau = t - t[0]
    t_max = float(tau[-1])
    Xg, Yg = np.meshgrid(x, y)
    valid = np.all(np.isfinite(U[:, :, :, 0]), axis=0)
    evalm = valid & (np.abs(Yg) < 3.5)

    res = {}
    for tag, n_sensors, region in [("_mixed_invnu", 300, "mixed"),
                                   ("_wake_invnu", 300, "wake")]:
        path = os.path.join(RAW, "test3", f"model_da{tag}.pt")
        if not os.path.exists(path):
            continue
        model = fwd.build_model(t_max, DEV, 160, 7, fourier=True)
        model.load_state_dict(torch.load(path, map_location=DEV))
        model.eval()

        # refined shedding-frequency estimate from a long, finely sampled probe
        tp, vp = fwd.probe_timeseries(model, DEV, t_max, n=4000)
        est = spectral_estimate(tp, vp, frac=1.0)

        # sensor set actually used during that run (same seed / region)
        obs_x, _, _, fem = rda.load_fem(fem_path, n_sensors, 0, region=region)
        sxy = fem["sensor_xy"]

        rel_all = rda.field_rel_l2(model, fem, DEV)
        rel_off = rda.field_rel_l2(model, fem, DEV, exclude_xy=sxy)

        # divergence of the reconstruction on the same FD stencil as the
        # classical baselines, for a like-for-like physical-consistency number
        dx, dy = x[1] - x[0], y[1] - y[0]
        kk = np.linspace(0, len(tau) - 1, 8).astype(int)
        divs, err_grid = [], []
        for k in kk:
            pts = np.stack([Xg.ravel(), Yg.ravel(),
                            np.full(Xg.size, tau[k])], 1).astype(np.float32)
            with torch.no_grad():
                pr = model(torch.tensor(pts, device=DEV)).cpu().numpy()
            uu = pr[:, 0].reshape(Xg.shape)
            vv = pr[:, 1].reshape(Xg.shape)
            div = np.gradient(uu, dx, axis=1) + np.gradient(vv, dy, axis=0)
            m = evalm.copy()
            m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = False
            divs.append(float(np.sqrt(np.mean(div[m] ** 2))))
            ref = np.stack([U[k, :, :, 0][evalm], U[k, :, :, 1][evalm]], 1)
            pred = np.stack([uu[evalm], vv[evalm]], 1)
            err_grid.append(float(np.sqrt(np.sum((pred - ref) ** 2)
                                          / np.sum(ref ** 2))))

        # divergence measured by automatic differentiation (mesh-free), the
        # quantity the AC residual actually controls
        ad_div = []
        for k in np.linspace(0, len(tau) - 1, 4).astype(int):
            sub = np.stack([Xg[evalm], Yg[evalm],
                            np.full(int(evalm.sum()), tau[k])], 1).astype(np.float32)
            Xt = torch.tensor(sub, device=DEV)
            ad_div.append(metrics.divergence_l2(model, Xt))
        res[tag] = {"strouhal": est, "rel_l2_all": rel_all,
                    "div_rms_autodiff": float(np.mean(ad_div)),
                    "rel_l2_off_sensor": rel_off,
                    "rel_l2_grid": float(np.mean(err_grid)),
                    "div_rms": float(np.mean(divs))}
        print(f"\nDA model {tag}:")
        print(f"  St (zero-padded FFT)     : {est['f_fft']:.4f}")
        print(f"  St (zero crossings)      : {est['f_zerocross']:.4f} "
              f"+- {est['f_zerocross_sd']:.4f}")
        print(f"  raw FFT bin width        : {est['raw_bin_width']:.4f}")
        print(f"  wake-band rel-L2         : {rel_all:.4f}")
        print(f"  ... off sensor locations : {rel_off:.4f}")
        print(f"  RMS divergence (FD)      : {np.mean(divs):.4f}")
        print(f"  RMS divergence (autodiff): {np.mean(ad_div):.4f}")

    # the same frequency estimator applied to the FEM reference probe signal
    ix = int(np.argmin(np.abs(x - 7.0)))
    iy = int(np.argmin(np.abs(y - 1.0)))
    vsig = U[:, iy, ix, 1]
    est_fem = spectral_estimate(tau, vsig, frac=1.0)
    res["fem_probe"] = est_fem
    print(f"\nFEM probe at (7,1): St(FFT)={est_fem['f_fft']:.4f}, "
          f"St(zero-cross)={est_fem['f_zerocross']:.4f}"
          f"+-{est_fem['f_zerocross_sd']:.4f}, "
          f"bin={est_fem['raw_bin_width']:.4f}, "
          f"lift-based FEM St={float(d['St']):.4f}")
    out["da"] = res
    return out


def main():
    out = {}
    out = taylor_green_diagnostics(out)
    out = cavity_diagnostics(out)
    out = da_diagnostics(out)
    outdir = os.path.join(RAW, "analysis")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "reanalysis.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {os.path.join(outdir, 'reanalysis.json')}")


if __name__ == "__main__":
    main()
