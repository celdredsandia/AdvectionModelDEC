# TODO

Plan for AdvectionModelDEC: a solver for the advection equation

    ∂α/∂t + L_X α = 0

for straight and twisted k-forms α (k = 0..n, n = 1, 2, 3), built on [DecLib++](https://github.com/celdredsandia/DecLib).
The solver is a C++ package on DecLib's C++ API; the workflow around it
(configs, sweeps, batch runs, convergence studies, plotting) is Python.
`README.md` lists what works now; this file lists what remains. Scalar forms come first; bundle-valued forms are a later milestone.
Work is grouped into five milestones, in the order they
are expected to happen. Each item says how to know it is done. Update this
file in the same pull request that finishes, starts or discovers an item.

## Design decisions

- **C++ solver, Python workflow.** A C++20 library `advectiondec` plus one
  executable, `advect`, built with CMake against an installed DecLib
  (`find_package(DecLib)`, same PETSc/Kokkos/MPI toolchain). `advect` takes
  one YAML config, runs one simulation and writes its outputs. Everything
  that manages many runs lives in a Python package, `advectiondec_tools`
  under `python/`: config validation, sweep generation, the batch runner,
  convergence analysis and plotting (matplotlib, pyvista). Python talks to
  the solver only through config files and output files, so it needs no
  bindings.
- **Grids.** Structured `DMStag` grids from DecLib, uniform geometry,
  periodic axes first. Both grid mappings (`straight_on_primal`,
  `twisted_on_primal`) are selectable.
- **Lie derivative by Cartan's formula,** L_X = d i_X + i_X d, using
  `InteriorProduct` with `ExtrusionScheme` (centered, upwind, WENO3, WENO5,
  velocity order 2/4/6). For k = 0 only i_X d survives, for k = n only d i_X.
- **Velocity representations.** Exactly the two asked for:
  - a twisted (n−1)-form (the flux i_X vol), and
  - a straight vector-valued 0-form (tangent-bundle components X^b at
    vertices).
- **Time stepping.** Our own C++ stepper layer acting on DecLib `Form`s,
  so the SSPRK families and implicit methods share one interface and one set
  of diagnostics. No PETSc `TS`; implicit stages are solved with a PETSc
  `SNES` on DecLib's assembled Jacobians.
- **Config parsing in C++.** yaml-cpp (an installed copy, e.g. Ubuntu's
  `libyaml-cpp-dev`). The
  Python side owns the schema definition and validates configs before a
  run; the C++ side rejects unknown keys so the two cannot drift silently.
- **Outputs.** One directory per run: the resolved config (YAML) and one
  HDF5 file, `run.h5`, written with DecLib's `CheckpointFile`: the mesh,
  the solution, exact solution and velocity as time series of forms, and
  the diagnostics time series in a `/diagnostics` group. No CSV anywhere:
  sweep summaries and convergence tables are HDF5 too. C++ reloads meshes
  and forms with `CheckpointFile::load_manifold()` / `load()` (on any
  number of ranks), Python reads the same files with h5py, and
  `CheckpointFile::write_xdmf()` makes them readable by ParaView and VisIt.
  PETSc must be built with HDF5 (`--download-hdf5`).

## Milestone 1: Core solver

Done: DecLib packaging (celdredsandia/DecLib#13), the CMake package, the
`advect` driver, velocity fields, initial conditions, exact solutions,
the Lie derivative right-hand side, diagnostics and `CheckpointFile` output (`run.h5`), with
tests (see `README.md`). Follow-ups found on the way:

- **Restart.** `run.h5` already holds everything a restart needs: open it
  with `FileMode::Append`, load the last `solution` step, `truncate()` the
  series if restarting earlier, and continue. Add `advect --restart DIR`.
- **Rotation on a periodic box.** The solid-body field is not periodic, so a
  solution has to stay inside the inscribed ball. A non-periodic grid with
  inflow data, or a periodic rotation-like field, would lift that.
- **Solid-body rotation rates are pre-asymptotic** on the grids the unit
  test can afford (24 and 48 cells). Milestone 4's convergence studies
  should measure them on finer grids.

## Milestone 2: Time integrators

Done (see `include/advectiondec/stepper.hpp`):

- **Explicit RK in Shu–Osher form:** `forward_euler`, `ssprk<s>2` for any
  s ≥ 2 (C = s − 1), `ssprk33`, Ketcheson's `ssprk<m²>3` (`ssprk43`,
  `ssprk93`, `ssprk163`, ...; C = m² − m), `ssprk104` (C = 6), and classical
  `rk4` as a non-SSP reference. Each knows its order, stage times and SSP
  coefficient.
- **Diagonally implicit RK:** `implicit_midpoint`, `crank_nicolson`,
  `sdirk2` (Alexander, L-stable) and `sdirk3` (Crouzeix, A-stable). Stage
  equations are solved with our own PETSc `SNES` (options prefix `time_`)
  on DecLib's assembled Jacobians: one Krylov solve for linear schemes
  (centered, upwind, skew), with the matrix assembled once per step size
  when the velocity is steady; Jacobian-free Newton–Krylov preconditioned
  with the frozen-reconstruction Jacobian for WENO (Picard with
  `-time_snes_mf_operator 0`). We don't use `NonlinearOperator::attach()`
  because it fixes the right-hand side when attached and has no time
  argument, and each stage needs a new right-hand side and a new time.
- **Energy-conserving split form:** `discretization.lie_form: skew` is
  ½(L − M⁻¹L†M) of the centered L_X (DecLib's `lie_derivative`, `mass`
  and `pairing_adjoint`), for steady, divergence-free fields. With implicit
  midpoint at CFL 2 the energy is conserved to 2e-13 relative, for every
  degree, orientation and velocity representation. It is second order in
  space.
- **CFL and dt:** `time.scale_cfl_by_ssp` (default true) multiplies the
  CFL step by the SSP coefficient of SSP methods. Implicit methods take the
  CFL step unscaled, or a fixed `time.dt`.
- **Tests:** every method reaches its design order in time on the
  advection problem (centered and WENO5, against an RK4 reference on the
  same grid), on a time-dependent velocity (Crank–Nicolson 2.0, SDIRK3
  2.8), and on scalar ODEs (linear and nonlinear). SDIRK3 with WENO5 runs
  at CFL 4, where SSPRK(3,3) blows up.

Still to do:

- **Gauss–Legendre** (fully implicit, coupled stages) and other methods
  that need a block system, if wanted.
- **Implicit WENO cost.** Each Newton step assembles the frozen-WENO
  Jacobian. Reusing it across steps (lagging) or a cheaper upwind
  preconditioner may pay off on large grids; measure first.

## Milestone 3: Configs, sweeps and the run workflow

- **YAML config schema in Python.** The C++ reader
  (`include/advectiondec/config.hpp`) defines the keys today and rejects
  unknown ones. Still to do: the same schema in `advectiondec_tools`
  (dataclasses or pydantic, with clear errors) so configs are validated
  before a run, plus implicit solver options (today the `-time_` PETSc
  options on the command line) and run metadata (seed, MPI ranks). Mesh periodicity becomes a key when
  non-periodic grids are supported.
- **Sweep generator.** `advect sweep sweep.yaml -o runs/` expands a base
  config plus a `sweep:` block into one config per combination. Supports
  Cartesian products and zipped lists over any dotted key (e.g.
  `discretization.reconstruction`, `initial_condition.profile`,
  `time.method`, `mesh.cells`, `velocity.representation`,
  `form.orientation`). Generated names are deterministic and readable.
- **Batch runner** (Python). `advect-runs run runs/` launches the `advect`
  executable for every config, serially or
  with a process pool, optionally each under `mpiexec -n N`; skips runs
  whose outputs are complete (a closed `run.h5` with the final time);
  collects a summary of final errors and diagnostics across the sweep into
  `summary.h5` (one dataset per diagnostic, one entry per run, plus the
  swept parameters as string and number datasets), read back as a table.
- **Diagnostics** are done in C++ (errors in L1, L2, L∞; mass of n-forms;
  energy norm; min, max, undershoot and overshoot of scalars and densities).
  The summary table above collects their final values.

Done when: a sweep YAML over reconstruction × initial condition × time
method generates configs, the batch runner executes them, and the summary
table is written.

## Milestone 4: Convergence testing and plotting

- **Convergence studies** (Python). A `convergence:` block (or
  `advect-runs converge`)
  runs a base config on a sequence of grids at fixed CFL (or fixed dt, for
  spatial-only studies, or fixed grid for temporal studies), and computes
  observed orders between successive levels in every norm. Each level is
  an ordinary run directory; the study writes `convergence.h5` (cells, dt,
  errors in every norm and the observed orders, one entry per level, and
  the paths of the level runs) and a log–log plot with reference slopes.
  Where the exact solution is unknown at the final time, the error is
  taken against the finest level, reloaded from its `run.h5` with
  `CheckpointFile` and restricted to the coarser grids in C++. Convergence studies can
  themselves be swept (e.g. one study per reconstruction).
- **Solution plotting** (Python, from `run.h5`; for 3D and for 1- and
  2-form proxies, reconstruct proxies in C++ with DecLib's
  `ProxyReconstruction` and save them to the run file so `run.xdmf` and
  the Python plots both see them).
  - 1D (matplotlib): the cochain as a piecewise-constant (cell densities)
    or nodal curve, against the exact solution.
  - 2D (matplotlib): 0-forms and 2-forms as `pcolormesh` of point values /
    cell densities; 1-forms as component maps and a `quiver` of the proxy
    vector field.
  - 3D (pyvista, off-screen): `StructuredGrid` / `ImageData` with slices,
    iso-surfaces and glyphs for 1- and 2-form proxies; saved as PNG, and
    optionally as VTK files for ParaView.
  - Animations (GIF/MP4) from snapshots.
- **Diagnostics plotting.** Time series of error, mass and energy drift, and
  min/max with undershoot/overshoot bands; sweep comparison plots (e.g.
  overshoot vs reconstruction for each initial condition).
- **Regression tests.** GoogleTest cases for the operators and steppers,
  and pytest cases that run small grids through `advect` and check observed
  orders against expected ones (with tolerances). CI on GitHub Actions
  builds DecLib from its `petsc-cache` tarball, then this project, and runs
  both suites.

Done when: convergence plots show design order for every reconstruction
(with the WENO5 caveats in DecLib's TODO) for 0- through n-forms of both
orientations in 1D, 2D and 3D, and the plotting commands produce figures
for each dimension.

## Milestone 5: Bundle-valued forms

Deferred until scalar forms work end to end through Milestone 4.

- Form spaces with trivial, tangent and cotangent bundles; Lie derivative
  applied componentwise (valid for trivial bundles; tangent and cotangent
  bundles need the bracket/connection terms, which wait on DecLib's
  connections and covariant derivative).
- Initial conditions and exact solutions for bundle-valued forms.
- Config schema, diagnostics (per-component errors, norms of the fiber)
  and plotting (one component per panel) extended to bundles.

Done when: bundle-valued forms with trivial bundles converge at the same
orders as their scalar components.

## Dependencies on DecLib

Things this project may need from DecLib, to raise there rather than work
around here:

- CMake packaging and an HDF5-enabled PETSc cache: planned as the first
  item of Milestone 1.
- A reconstruction of point values / proxy vectors from cochains for
  plotting k-forms with 0 < k < n.
- Non-periodic boundaries with inflow data, if non-periodic test cases are
  wanted (not planned in this first pass).

## Open questions for Chris

None at the moment.
