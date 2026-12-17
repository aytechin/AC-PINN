"""FEM reference solution for the Re=100 cylinder wake (legacy FEniCS / dolfin).

Generates ground-truth data for the data-assimilation study of Test 3. Solves the
unsteady incompressible Navier-Stokes equations with the Incremental Pressure
Correction Scheme (IPCS, Chorin projection) on an unstructured mesh built by CSG
(rectangle minus circle), matched to the PINN geometry:

    domain  [0, L] x [-H/2, H/2],  cylinder D=1 centred at (CX, CY)
    inflow  x=0:      u = (1, 0)
    far-field y=+-H/2: u = (1, 0)
    cylinder:          u = (0, 0)   (no-slip)
    outflow x=L:       do-nothing (natural, sets the pressure gauge)
    Re = U D / nu = 100  ->  nu = 0.01

Outputs (to results/raw/test3/):
    fem_reference.npz : velocity/pressure snapshots on a regular grid over a time
                        window after shedding is established, plus the grid axes,
                        snapshot times, and the FEM Strouhal / drag / lift.
    fem_liftdrag.png  : lift and drag coefficient histories.

Run from the repo root:
    python src/experiments/test3_cylinder_wake/fem_reference.py            # full
    python src/experiments/test3_cylinder_wake/fem_reference.py --quick    # short
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dolfin import (
    FunctionSpace, VectorFunctionSpace, Function, TrialFunction, TestFunction,
    Constant, DirichletBC, Expression, FacetNormal, Identity, Measure,
    MeshFunction, AutoSubDomain, near, assemble, solve, dot, inner, grad, div,
    nabla_grad, sym, dx, ds, lhs, rhs, sqrt, assemble_system, set_log_level,
    LUSolver, KrylovSolver, XDMFFile, project, sqrt as dsqrt,
)
import mshr

# Geometry (must match run.py)
L, H = 22.0, 20.0
CX, CY, R = 4.0, 0.0, 0.5
U0 = 1.0            # free-stream speed
D = 2 * R           # cylinder diameter = 1
NU = 0.01           # Re = U0 D / NU = 100


def build_mesh(resolution, refine_radii=()):
    """Base CSG mesh, optionally refined locally around the cylinder.

    `refine_radii` is a list of radii; one refinement round is applied per entry,
    marking cells whose midpoint is within that radius of the cylinder centre.
    Refining near the cylinder sharpens the boundary layer and shear layers (which
    set the Strouhal number) without exploding the far-field cell count.
    """
    from dolfin import cells, MeshFunction, refine
    channel = mshr.Rectangle(mshr.dolfin.Point(0.0, -H / 2),
                             mshr.dolfin.Point(L, H / 2))
    cyl = mshr.Circle(mshr.dolfin.Point(CX, CY), R, 96)
    mesh = mshr.generate_mesh(channel - cyl, resolution)
    for rad in refine_radii:
        marker = MeshFunction("bool", mesh, mesh.topology().dim(), False)
        for c in cells(mesh):
            mp = c.midpoint()
            if (mp.x() - CX) ** 2 + (mp.y() - CY) ** 2 < rad ** 2:
                marker[c] = True
        mesh = refine(mesh, marker)
    return mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resolution", type=int, default=68)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--ramp_tau", type=float, default=1.0, help="free-stream ramp time")
    ap.add_argument("--T", type=float, default=90.0, help="total sim time")
    ap.add_argument("--t_save_start", type=float, default=50.0,
                    help="start saving snapshots (shedding established)")
    ap.add_argument("--n_save", type=int, default=120, help="snapshots to save")
    ap.add_argument("--kick_t0", type=float, default=3.0, help="kick window start")
    ap.add_argument("--kick_t1", type=float, default=5.0, help="kick window end")
    ap.add_argument("--kick_amp", type=float, default=0.5, help="transverse kick velocity")
    ap.add_argument("--grid_nx", type=int, default=220)
    ap.add_argument("--grid_ny", type=int, default=80)
    ap.add_argument("--refine", type=float, nargs="*", default=[3.5, 1.5],
                    help="radii for local mesh refinement rounds near the cylinder")
    ap.add_argument("--bl_radii", type=float, nargs="*",
                    default=[0.55, 0.62, 0.72, 0.9, 1.2],
                    help="radii of boundary-layer probe rings (for DA sensors)")
    ap.add_argument("--bl_ntheta", type=int, default=48, help="probes per BL ring")
    args = ap.parse_args()
    if args.quick:
        args.resolution, args.T, args.t_save_start, args.n_save = 55, 35.0, 20.0, 20
        args.refine = [1.5]

    set_log_level(30)
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    rawdir = os.path.join(ROOT, "results", "raw", "test3")
    outdir = os.path.join(ROOT, "paper", "figures", "test3")
    os.makedirs(rawdir, exist_ok=True); os.makedirs(outdir, exist_ok=True)

    print(f"meshing (resolution={args.resolution}, refine={args.refine}) ...", flush=True)
    mesh = build_mesh(args.resolution, args.refine)
    print(f"mesh: {mesh.num_vertices()} vertices, {mesh.num_cells()} cells", flush=True)

    V = VectorFunctionSpace(mesh, "P", 2)
    Q = FunctionSpace(mesh, "P", 1)
    u, v = TrialFunction(V), TestFunction(V)
    p, q = TrialFunction(Q), TestFunction(Q)

    # Boundary subdomains
    inflow = AutoSubDomain(lambda x, on: on and near(x[0], 0.0))
    outflow = AutoSubDomain(lambda x, on: on and near(x[0], L))
    walls = AutoSubDomain(lambda x, on: on and (near(x[1], -H / 2) or near(x[1], H / 2)))
    cyl = AutoSubDomain(
        lambda x, on: on and (x[0] > 1e-6 and x[0] < L - 1e-6
                              and abs(x[1]) < H / 2 - 1e-6))

    fs = Constant((0.0, 0.0))        # free-stream, ramped smoothly from rest
    cyl_vel = Constant((0.0, 0.0))   # updated during the kick window to trigger shedding
    bcu = [DirichletBC(V, fs, inflow),
           DirichletBC(V, fs, walls),
           DirichletBC(V, cyl_vel, cyl)]
    bcp = [DirichletBC(Q, Constant(0.0), outflow)]

    # Mark cylinder facets for force integration
    facets = MeshFunction("size_t", mesh, mesh.topology().dim() - 1, 0)
    cyl.mark(facets, 1)
    dS_cyl = Measure("ds", domain=mesh, subdomain_data=facets, subdomain_id=1)

    u_n, u_ = Function(V), Function(V)
    p_n, p_ = Function(Q), Function(Q)

    k = Constant(args.dt)
    nu = Constant(NU)
    n = FacetNormal(mesh)
    U = 0.5 * (u_n + u)

    def epsilon(w): return sym(nabla_grad(w))
    def sigma(w, pr): return 2 * nu * epsilon(w) - pr * Identity(len(w))

    # IPCS three-step scheme
    F1 = (dot((u - u_n) / k, v) * dx
          + dot(dot(u_n, nabla_grad(u_n)), v) * dx
          + inner(sigma(U, p_n), epsilon(v)) * dx
          + dot(p_n * n, v) * ds - dot(nu * nabla_grad(U) * n, v) * ds)
    a1, L1 = lhs(F1), rhs(F1)
    a2 = dot(nabla_grad(p), nabla_grad(q)) * dx
    L2 = dot(nabla_grad(p_n), nabla_grad(q)) * dx - (1 / k) * div(u_) * q * dx
    a3 = dot(u, v) * dx
    L3 = dot(u_, v) * dx - k * dot(nabla_grad(p_ - p_n), v) * dx

    A1 = assemble(a1); A2 = assemble(a2); A3 = assemble(a3)
    for bc in bcu: bc.apply(A1)
    for bc in bcp: bc.apply(A2)

    s1 = KrylovSolver(A1, "bicgstab", "hypre_amg")
    s2 = KrylovSolver(A2, "bicgstab", "hypre_amg")
    s3 = KrylovSolver(A3, "cg", "sor")

    # Grid for snapshot sampling
    xs = np.linspace(0, L, args.grid_nx)
    ys = np.linspace(-H / 2, H / 2, args.grid_ny)
    Xg, Yg = np.meshgrid(xs, ys)
    grid_pts = np.stack([Xg.ravel(), Yg.ravel()], 1)
    inside = ((grid_pts[:, 0] - CX) ** 2 + (grid_pts[:, 1] - CY) ** 2) > R ** 2

    # Boundary-layer probe rings around the cylinder (accurate near-wall sensors for
    # the inverse study: this is where the viscous stress -- and hence nu -- lives).
    bl_th = np.linspace(0, 2 * np.pi, args.bl_ntheta, endpoint=False)
    bl_pts = np.array([[CX + r * np.cos(a), CY + r * np.sin(a)]
                       for r in args.bl_radii for a in bl_th], np.float32)
    print(f"boundary-layer probes: {len(bl_pts)} "
          f"({len(args.bl_radii)} rings x {args.bl_ntheta})", flush=True)

    n_steps = int(args.T / args.dt)
    save_every = max(1, int((args.T - args.t_save_start) / args.dt / args.n_save))
    snaps_u, snaps_t, snaps_bl = [], [], []
    t_hist, cd_hist, cl_hist = [], [], []

    print(f"time-stepping: {n_steps} steps, dt={args.dt}, T={args.T}", flush=True)
    t = 0.0
    for i in range(n_steps):
        t += args.dt
        # Smoothly ramp the free-stream from rest to avoid an impulsive-start shock.
        ramp = 1.0 - np.exp(-t / args.ramp_tau)
        fs.assign(Constant((U0 * ramp, 0.0)))
        # Brief transverse "kick" on the cylinder to break symmetry and trigger
        # shedding early (reverts to no-slip afterwards).
        if args.kick_t0 <= t <= args.kick_t1:
            cyl_vel.assign(Constant((0.0, args.kick_amp)))
        else:
            cyl_vel.assign(Constant((0.0, 0.0)))
        b1 = assemble(L1)
        for bc in bcu: bc.apply(b1)
        s1.solve(u_.vector(), b1)
        b2 = assemble(L2)
        for bc in bcp: bc.apply(b2)
        s2.solve(p_.vector(), b2)
        b3 = assemble(L3)
        s3.solve(u_.vector(), b3)
        u_n.assign(u_); p_n.assign(p_)

        # Force coefficients on the cylinder: F = -oint sigma.n ds
        traction = dot(sigma(u_, p_), n)
        fx = assemble(-traction[0] * dS_cyl)
        fy = assemble(-traction[1] * dS_cyl)
        cd = 2 * fx / (U0 ** 2 * D)   # coefficient (per unit span)
        cl = 2 * fy / (U0 ** 2 * D)
        t_hist.append(t); cd_hist.append(cd); cl_hist.append(cl)

        if t >= args.t_save_start and i % save_every == 0 and len(snaps_t) < args.n_save:
            uu = np.full((len(grid_pts), 2), np.nan)
            for j, (px, py) in enumerate(grid_pts):
                if not inside[j]:
                    continue          # skip points inside the cylinder hole
                try:
                    uu[j] = u_(px, py)
                except RuntimeError:
                    pass              # point marginally outside the mesh
            snaps_u.append(uu.reshape(args.grid_ny, args.grid_nx, 2))
            snaps_t.append(t)
            bl = np.full((len(bl_pts), 2), np.nan)
            for j, (px, py) in enumerate(bl_pts):
                try:
                    bl[j] = u_(px, py)
                except RuntimeError:
                    pass
            snaps_bl.append(bl)

        if i % 500 == 0:
            print(f"  step {i}/{n_steps}  t={t:.2f}  Cd={cd:.3f}  Cl={cl:.3f}  "
                  f"snaps={len(snaps_t)}", flush=True)

    # Strouhal from the lift signal (second half, post-transient)
    th = np.array(t_hist); cl = np.array(cl_hist)
    half = len(th) // 2
    sig = cl[half:] - cl[half:].mean()
    freqs = np.fft.rfftfreq(len(sig), args.dt)
    amp = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
    St = float(freqs[np.argmax(amp[1:]) + 1]) * D / U0
    cd_mean = float(np.mean(cd_hist[half:]))
    cl_amp = float((np.max(cl[half:]) - np.min(cl[half:])) / 2)

    np.savez(os.path.join(rawdir, "fem_reference.npz"),
             x=xs, y=ys, t=np.array(snaps_t),
             u=np.array(snaps_u),          # (n_save, ny, nx, 2)
             bl_pts=bl_pts,                # (n_probe, 2) boundary-layer probe coords
             bl_u=np.array(snaps_bl),      # (n_save, n_probe, 2)
             St=St, cd_mean=cd_mean, cl_amp=cl_amp,
             nu=NU, Re=U0 * D / NU, dt=args.dt)

    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].plot(th, cd_hist); ax[0].set_ylabel("Cd"); ax[0].grid(alpha=.3)
    ax[1].plot(th, cl_hist); ax[1].set_ylabel("Cl"); ax[1].set_xlabel("t"); ax[1].grid(alpha=.3)
    ax[0].set_title(f"FEM cylinder Re=100: St={St:.3f}, Cd_mean={cd_mean:.2f}, Cl_amp={cl_amp:.2f}")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fem_liftdrag.png"), dpi=150)
    plt.close(fig)

    print(f"\n=== FEM reference ===")
    print(f"Strouhal   : {St:.4f}  (Re=100 literature ~0.164-0.172)")
    print(f"Cd_mean    : {cd_mean:.3f}")
    print(f"Cl_amp     : {cl_amp:.3f}")
    print(f"snapshots  : {len(snaps_t)} over t in [{snaps_t[0]:.1f},{snaps_t[-1]:.1f}]"
          if snaps_t else "snapshots  : NONE")
    print(f"saved -> {os.path.join(rawdir, 'fem_reference.npz')}")


if __name__ == "__main__":
    main()
