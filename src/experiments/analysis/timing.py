"""Training versus inference cost of the trained Taylor-Green AC-PINN.

Inference = one forward pass of the trained network on an N x N grid at one
instant (fields only), and the same with the first derivatives needed for the
divergence.  Reported as median wall time over repeated calls, on the GPU and
on one CPU thread.  Compare with the classical solvers, whose whole run is the
'inference'.

Run from the repo root (preferably with the GPU otherwise idle):
    python src/experiments/analysis/timing.py
"""
import json, os, sys, time
import numpy as np
import torch

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, SRC); sys.path.insert(0, os.path.join(SRC, "experiments", "test1_taylor_green"))
ROOT = os.path.abspath(os.path.join(SRC, ".."))
from run import build_model  # noqa: E402


def bench(model, N, device, grad=False, reps=30):
    xs = torch.linspace(0, 2 * np.pi, N, device=device)
    X, Y = torch.meshgrid(xs, xs, indexing="ij")
    P = torch.stack([X.reshape(-1), Y.reshape(-1), torch.full((N * N,), 0.5, device=device)], 1)
    ts = []
    for k in range(reps + 3):
        if device == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        if grad:
            Q = P.clone().requires_grad_(True)
            out = model(Q)
            g = torch.autograd.grad(out[:, 0].sum(), Q)[0]
        else:
            with torch.no_grad():
                out = model(P)
        if device == "cuda": torch.cuda.synchronize()
        if k >= 3: ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    torch.set_num_threads(1)
    res = {}
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        m = build_model(0.05, 1.0, device, False, 128, 5)
        m.load_state_dict(torch.load(os.path.join(ROOT, "results/raw/test1/model.pt"), map_location=device))
        m.eval()
        for N in [64, 128, 256]:
            res[f"{device}_N{N}"] = bench(m, N, device)
            res[f"{device}_N{N}_grad"] = bench(m, N, device, grad=True)
            print(device, N, res[f"{device}_N{N}"], res[f"{device}_N{N}_grad"], flush=True)
    json.dump(res, open(os.path.join(ROOT, "results/raw/analysis/timing.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
