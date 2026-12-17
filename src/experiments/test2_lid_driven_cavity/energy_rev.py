"""Cavity energy budget on the revision runs (replaces the reanalyse.py numbers,
which were computed on results/raw/test2/model.pt, i.e. the overwritten
boundary-layer-adaptive model).

For each model and time: dissipation D, viscous boundary power, transport flux,
dE/dt, S, relative imbalance (standard form) in the network's own gauge, the
mean pressure, the net wall flux  oint u.n, and the imbalance in the zero-mean
pressure gauge (shifting p by -pbar changes the transport flux by
-pbar * oint u.n).

Usage: CUDA_VISIBLE_DEVICES="" python src/experiments/test2_lid_driven_cavity/energy_rev.py
Writes results/raw/test2/energy_rev.json
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, SRC); sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(SRC, ".."))
R = os.path.join(ROOT, "results", "raw", "test2")
from run import build_model  # noqa: E402
from utils.energy import energy_budget, _fields  # noqa: E402

dev = "cpu"
RUNS = ["ac_re100_s0", "ac_re100_s1", "fixed_re100", "incomp_re100", "incomp_re100_s1"]
out = {}
for tag in RUNS:
    cfg = json.load(open(os.path.join(R, tag, "metrics.json")))["config"]
    nu, T, eps = 1.0 / cfg["Re"], cfg["t_max"], cfg["eps"]
    m = build_model(T, dev, cfg["width"], cfg["depth"], cfg.get("fourier", False))
    m.load_state_dict(torch.load(os.path.join(R, tag, "model.pt"), map_location=dev)); m.eval()
    rows = []
    for t in [5.0, 10.0, 15.0, 20.0]:
        b = energy_budget(m, t, eps, nu, domain=(0.0, 1.0, 0.0, 1.0), n=128, nb=512, device=dev)
        n = 128
        xs = (torch.arange(n) + 0.5) / n
        X, Y = torch.meshgrid(xs, xs, indexing="ij")
        P = torch.stack([X.reshape(-1), Y.reshape(-1), torch.full((n * n,), t)], 1)
        _, u, v, p, *_ = _fields(m, P)
        pbar = float(p.mean())
        s = (torch.arange(512) + 0.5) / 512
        flux = 0.0
        for pts, (nx, ny) in [(torch.stack([torch.ones_like(s), s], 1), (1, 0)),
                              (torch.stack([torch.zeros_like(s), s], 1), (-1, 0)),
                              (torch.stack([s, torch.ones_like(s)], 1), (0, 1)),
                              (torch.stack([s, torch.zeros_like(s)], 1), (0, -1))]:
            Q = torch.cat([pts, torch.full((512, 1), t)], 1)
            _, ub, vb, *_ = _fields(m, Q)
            flux += float((nx * ub + ny * vb).mean())
        D = b["dissipation"]
        imb0 = b["imbalance_std"] - pbar * flux
        r = {"t": t, "D": D, "visc_power": -b["boundary_visc"], "transport": b["boundary_conv"],
             "dEdt": b["dEdt"], "S": b["spurious"], "rel_imb": abs(b["imbalance_std"]) / abs(D),
             "pbar": pbar, "wall_flux": flux, "rel_imb_zero_mean": abs(imb0) / abs(D)}
        rows.append(r)
        print(tag, {k: round(v, 5) for k, v in r.items()}, flush=True)
    out[tag] = rows
json.dump(out, open(os.path.join(R, "energy_rev.json"), "w"), indent=1)
