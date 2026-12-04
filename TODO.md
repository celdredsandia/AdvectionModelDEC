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
  convergence analysis and plotting (through DecLib's `declib.post`, on
  matplotlib and pyvista). Python talks to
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
  number of ranks), Python reads them with DecLib's `declib.post`, and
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
  equations are solved with one PETSc `SNES` (options prefix `time_`)
  through `NonlinearOperator::attach()` (DecLib#22): the right-hand side is
  wrapped as a `NonlinearOperator`, and each stage sets the attached
  residual's coefficients, right-hand side and time. One Krylov solve for
  linear schemes
  (centered, upwind, skew), with the matrix assembled once per step size
  when the velocity is steady; Jacobian-free Newton–Krylov preconditioned
  with the frozen-reconstruction Jacobian for WENO (Picard with
  `-time_snes_mf_operator 0`).
- **Energy-conserving split form:** `discretization.lie_form: skew` is
  ½(L − M⁻¹L†M) of the centered L_X (DecLib's `lie_derivative`, `mass`
  and `pairing_adjoint`), for steady, divergence-free fields. With implicit
  midpoint at CFL 2 the energy is conserved to below 1e-12 relative, for every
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

Done (see `python/advectiondec_tools/` and the README's "Sweeps and batch runs"):

- **Config schema in Python** (`config.py`): dataclasses mirroring the C++
  reader, with the same defaults, checks and dotted-key error messages
  (field and profile parameters, time method names, the skew-form
  conditions). `advect --check` prints the C++ reader's resolved config;
  the tests compare the two readers on every example config, every run of
  the example sweep and a list of invalid configs, so they cannot drift
  silently. New `run:` section in both: `ranks` (what the batch runner
  launches a run on) and `petsc_options` (set by `run()` for the run unless
  the command line set them, then cleared). There is no seed: nothing in
  the solver is random.
- **Sweep generator** (`sweep.py`, `advect-runs sweep`): a base config
  (path or inline), `set` overrides, Cartesian products over any dotted
  key, `zip` groups, labelled options for mapping values, and `exclude`
  rules. Run names are `<key>-<label>` joined by `__`; every run is
  validated before anything is written; rewriting an unchanged sweep leaves
  its inputs (and finished runs) alone. The manifest `sweep.yaml` records
  the swept options of each run.
- **Batch runner** (`runner.py`, `advect-runs run`): sweep directories, run
  directories or config files; a thread pool of `advect` processes, each
  under `mpiexec -n <ranks>` when it needs more than one rank, logged to
  `<run>/advect.log`; extra PETSc options after `--`; failures reported
  without stopping the rest. A run is complete when its `run.h5` carries
  the `complete` attribute (written last by `RunWriter::finish`, with
  `steps`, `ranks`, `wall_time`, `nonlinear_iterations` and
  `linear_iterations`) and its `config.yaml` is the same config.
- **Summary** (`summary.py`, `advect-runs summary`): `summary.h5` in the
  sweep directory, one entry per run in each dataset: name, status, the
  run's attributes, the swept options under `params/`, and the first and
  last diagnostics rows under `initial/` and `final/`; written with h5py
  (it holds no meshes or forms), read back as a `Summary` with `table()`
  and `to_pandas()`.
- **Example:** `configs/sweeps/translate_1d.yaml`, reconstruction ×
  initial condition × time method (33 runs, about 8 s with 4 jobs); the
  test suite generates, runs and summarizes it, and checks the expected
  ordering of errors and that upwind stays monotone.

Later, if needed: a scheduler backend (Slurm job arrays) for the runner,
and per-run time limits from the config.

## Milestone 4: Convergence testing and plotting

- **Convergence studies** (Python). A `convergence:` block (or
  `advect-runs converge`)
  runs a base config on a sequence of grids at fixed CFL (or fixed dt, for
  spatial-only studies, or fixed grid for temporal studies), and computes
  observed orders between successive levels in every norm. Each level is
  an ordinary run directory; the study writes `convergence.h5` (cells, dt,
  errors in every norm and the observed orders, one entry per level, and
  the paths of the level runs) and a log–log plot with reference slopes.
  Errors come from the C++ diagnostics of each level. Where the exact
  solution is unknown at the final time, the error is taken against the
  finest level with DecLib's `declib.post`: `post.restrict(fine,
  coarse.mesh)` (exact for primal-hosted cochains), `post.difference` and
  `post.norms`, on the forms `Run.form()` loads. Convergence studies can
  themselves be swept (e.g. one study per reconstruction).
- **Solution plotting: use DecLib's `declib.post`, not our own.** It reads
  `run.h5` (h5py and NumPy only) and has every plot this milestone
  planned: `plot_1d` (cell densities or nodal curves), `plot_scalar_2d` /
  `plot_vector_2d` (`pcolormesh`, contours, `quiver`, streamlines of the
  proxy from `post.proxy`, the NumPy `ProxyReconstruction`),
  `plot_scalar_3d` / `plot_vector_3d` (pyvista slices, iso-surfaces,
  glyphs, off-screen screenshots) and `animate` (GIF/MP4). Done already:
  `Run.plot()` and `Run.animate()` pick the plot by dimension and degree,
  with the 1-form reading of degree-1 forms in 2D (the flux reading for the
  flux velocity). Still to do: solution-against-exact overlays (1D) and
  side-by-side panels (2D) composed from those functions, and a
  `advect-runs plot` command. Anything generic that is missing goes into
  `declib.post`, not here.
- **Diagnostics plotting** (ours: the `/diagnostics` group is specific to
  this project). Time series of error, mass and energy drift, and min/max
  with undershoot/overshoot bands; sweep comparison plots (e.g. overshoot
  vs reconstruction for each initial condition). `post.time_series` covers
  norms of saved snapshots; the diagnostics rows are denser.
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
