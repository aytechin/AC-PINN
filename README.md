# AC-PINN: artificial compressibility for physics-informed neural networks

Code and trained networks for the paper

> A. Çıbık, *Artificial compressibility for physics-informed neural networks:
> energy consistency and computable a posteriori error bounds*, submitted to
> Mathematics and Computers in Simulation (under review).

A physics-informed neural network (PINN) for the unsteady two-dimensional
incompressible Navier–Stokes equations in which the divergence constraint is
replaced by Chorin's artificial-compressibility (AC) relaxation

```
u_t + (u·∇)u + ∇p − ν Δu = 0
ε p_t + ∇·u = 0,          ε > 0
```

so that every residual carries a time derivative and the constraint becomes
local. Alongside the AC-PINN the repository contains the classical solvers used
to measure it: a second-order MAC projection solver, an explicit classical AC
solver sharing its spatial operators, a finite-element reference for the
cylinder wake, and gappy-POD and interpolation baselines for sparse
reconstruction.

## What the paper shows

* Under the relaxation the standard and skew-symmetric convective forms are no
  longer equivalent; only the skew-symmetric form satisfies an exact augmented
  energy balance for every ε.
* A computable a posteriori bound weights the continuity residual by ε^(-1/2).
  With the O(ε) consistency of the relaxation it gives the error model
  `max(C_ε ε, δ_opt)`, which predicts the measured AC-PINN error to within 8 %
  over five decades of ε, with C_ε taken from the classical AC solver and δ_opt
  from a conventional incompressible PINN.
* The paper is equally explicit about the negative results. Projection is about
  10^5 times cheaper on the Taylor–Green vortex. Gappy POD beats the network
  whenever a snapshot library exists. The relaxation gives no measurable accuracy
  gain over an identically trained incompressible PINN. The data-free cylinder
  solve does not shed. The viscosity estimate from sparse data stays 28–50 % low.

## Installation

Python 3.10 with

```bash
pip install -r requirements.txt     # numpy, scipy, matplotlib, pandas, sympy, torch
```

Install the PyTorch build that matches your CUDA version; everything also runs
on the CPU, only slower. The results in the paper were obtained with PyTorch 2.4
and CUDA 12.1 on an NVIDIA GTX 1650 Ti (4 GB), in single precision.

The finite-element reference for the cylinder wake
(`src/experiments/test3_cylinder_wake/fem_reference.py`) additionally needs
**legacy FEniCS** (`dolfin` and `mshr`, version 2019.1), for example from the
`fenics` conda package or the `quay.io/fenicsproject/stable` Docker image. No
other script needs FEniCS.

All scripts are run from the repository root and write to `results/raw/`
(metrics, checkpoints) and `paper/figures/` (figures).

## Repository layout

```
src/ac_pinn/            the method
  model.py                fully connected tanh network, optional Fourier features
  ac_equations.py         AC residuals (standard / skew-symmetric convection; eps = 0 gives the incompressible PINN)
  losses.py               PDE, initial, boundary and data losses; gradient-norm adaptive weighting
  scaling.py              VS-PINN-style variable scaling
  continuation.py         eps-continuation ladder with warm starts
  train.py                Adam + L-BFGS training loop (Algorithm 1 of the paper)
src/utils/              metrics (relative L2, divergence), energy-budget diagnostics, plotting
src/experiments/
  test1_taylor_green/     Taylor–Green vortex: eps sweeps, convective forms, a posteriori bound
  test2_lid_driven_cavity/ lid-driven cavity at Re = 100 and 400, Ghia et al. reference data
  test3_cylinder_wake/    cylinder wake at Re = 100: forward solve, FEM reference, data assimilation
  classical/              MAC projection and classical AC solvers, C_eps measurement, wake baselines
  analysis/               timing, data-assimilation diagnostics
results/raw/            trained networks (.pt) and metrics (.json) behind the paper's tables
```

## Reproducing the paper

Table and figure numbers refer to the revised manuscript.

### Taylor–Green vortex (Section 4)

```bash
T1=src/experiments/test1_taylor_green
# continuation run, eps 1e-1 -> 1e-3 in four stages (Table 3, Figs. 1-2)
python $T1/run.py --epochs_per_stage 4000
# equal-budget controls at 16,000 epochs: fixed eps and incompressible PINN
python $T1/run.py --n_stages 4 --epochs_per_stage 4000 --no_continuation --eps 1e-3 --tag fixed16k
python $T1/run.py --n_stages 4 --epochs_per_stage 4000 --no_continuation --eps 0    --tag incomp16k
# eps sweep, 6 values of eps plus eps = 0, three seeds each (Table 2, Fig. 2b)
python $T1/sweep_rev.py
python $T1/plot_sweep_rev.py
# a posteriori bound evaluated on the sweep networks (Table 5)
python $T1/apost_eval.py
# continuity residual weighted by 1/eps in the loss (Table 6)
python $T1/sweep_rev.py --eps 1e-1 1e-2 1e-3 --w_cont_inv_eps --out sweep_invweight
python $T1/apost_eval.py --dir results/raw/test1/sweep_invweight
# standard vs skew-symmetric convective form (Table 4)
python $T1/skew_sweep.py --epochs 4000
```

### Classical solvers (Section 4.2)

```bash
C=src/experiments/classical
python $C/tg_classical.py          # MAC projection and classical AC solver (Tables 7-8)
python $C/tg_classical_rev.py      # time-step study and C_eps against projection on the same grid
python $C/tg_ceps_avg.py           # C_eps in three norms, three convective forms (Table 9)
python $C/tg_ceps_nu.py            # dependence of C_eps on viscosity
python $C/make_ceps_figure.py      # Fig. 3
python $C/make_figures.py          # Fig. 4
python src/experiments/analysis/timing.py   # inference cost of the trained network
```

### Lid-driven cavity (Section 5)

```bash
CAV="python src/experiments/test2_lid_driven_cavity/run.py --t_max 20"
$CAV --seed 0 --tag ac_re100_s0                                 # AC-PINN, continuation
$CAV --seed 1 --tag ac_re100_s1
$CAV --seed 0 --no_continuation --eps 1e-3 --tag fixed_re100   # AC-PINN, fixed eps
$CAV --seed 0 --no_continuation --eps 0    --tag incomp_re100  # incompressible PINN
$CAV --seed 1 --no_continuation --eps 0    --tag incomp_re100_s1
python src/experiments/test2_lid_driven_cavity/compare_rev.py  # Table 10, Fig. 5
python src/experiments/test2_lid_driven_cavity/energy_rev.py   # energy budget, both pressure gauges
# Re = 400 (both formulations fail; Section 5)
python src/experiments/test2_lid_driven_cavity/run.py --Re 400 --t_max 30 --tag ac_re400
python src/experiments/test2_lid_driven_cavity/run.py --Re 400 --t_max 30 --no_continuation --eps 0 --tag incomp_re400
```

### Cylinder wake (Section 6)

```bash
W=src/experiments/test3_cylinder_wake
python $W/run.py                    # data-free forward solve (does not shed; Fig. 6)

# finite-element reference (legacy FEniCS), boundary-layer-resolved mesh on a
# 22 x 20 domain, 100 snapshots on a 200 x 110 grid over t in [38.1, 67.8]
python $W/fem_reference.py --resolution 48 --refine 3.0 1.3 --dt 0.006 --T 68 \
       --t_save_start 38 --n_save 100 --grid_nx 200 --grid_ny 110

# data assimilation with joint viscosity estimation (Table 12, Fig. 7)
DA="python $W/run_da.py --n_sensors 300 --infer_nu"
$DA --sensor_region wake
$DA --sensor_region mixed
$DA --sensor_region mixed --no_continuation --eps 0 --tag incomp
$DA --sensor_region mixed --nu_init 0.005           --tag nuinit005
$DA --sensor_region mixed --lr_final 1e-5           --tag lrdecay
$DA --sensor_region mixed --time_stride 2           --tag stride2   # every second snapshot withheld
python $W/run_da.py --n_sensors 480 --sensor_region mixed --infer_nu --tag dense480
python src/experiments/analysis/da_rev_diag.py      # refined Strouhal estimator, nu histories

# interpolation and gappy-POD baselines (Table 11)
python src/experiments/classical/wake_baselines.py
python src/experiments/classical/wake_baselines.py --noise 0.05 --tag _noise5
```

The 34 MB finite-element reference (`results/raw/test3/fem_reference.npz`) is
not stored in the repository; generate it with the command above before running
the data-assimilation or baseline scripts.

## Included results

`results/raw/` holds the trained networks and metrics behind every table, so
the diagnostics can be re-evaluated without retraining:

| directory | contents |
|---|---|
| `test1/` | continuation run (`model.pt`, `metrics.json`, `history.npz`), 16k-epoch controls, ε sweep (`sweep_rev/`, 21 networks + a posteriori terms), 1/ε-weighted sweep (`sweep_invweight/`), convective-form study (`skew_sweep.json`) |
| `test2/` | the five Re = 100 cavity networks and the two Re = 400 networks, one subdirectory each; centreline comparison and energy budget |
| `test3/` | forward solve and all data-assimilation networks (`model_da_*.pt`, `metrics_da_*.json`) |
| `classical/` | classical solver, C_ε and wake-baseline results |
| `analysis/` | timing and data-assimilation diagnostics |

Run-to-run timings depend on GPU load. The paper reports which runs shared the GPU.

## License

MIT; see [LICENSE](LICENSE).
