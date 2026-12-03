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
  of diagnostics. No PETSc `TS`; implicit solves use DecLib's KSP inverses
  and SNES attachment.
- **Config parsing in C++.** yaml-cpp (an installed copy, e.g. Ubuntu's
  `libyaml-cpp-dev`). The
  Python side owns the schema definition and validates configs before a
  run; the C++ side rejects unknown keys so the two cannot drift silently.
- **Outputs.** One directory per run: the resolved config (YAML), a metrics
  time series (CSV), and solution snapshots; plotting derives coordinates
  and cell measures from the config's mesh. Fields are written as HDF5 through
  PETSc's HDF5 viewer (`PetscViewerHDF5`) and read in Python with h5py, so
  PETSc must be built with HDF5 (`--download-hdf5`).

## Milestone 1: Core solver

Done: DecLib packaging (celdredsandia/DecLib#13), the CMake package, the
`advect` driver, velocity fields, initial conditions, exact solutions,
the Lie derivative right-hand side, diagnostics and HDF5/CSV output, with
tests (see `README.md`). Follow-ups found on the way:

- **Rotation on a periodic box.** The solid-body field is not periodic, so a
  solution has to stay inside the inscribed ball. A non-periodic grid with
  inflow data, or a periodic rotation-like field, would lift that.
- **Solid-body rotation rates are pre-asymptotic** on the grids the unit
  test can afford (24 and 48 cells). Milestone 4's convergence studies
  should measure them on finer grids.

## Milestone 2: Time integrators

- **Explicit RK from Shu–Osher tableaux** (C++, our own implementation).
  The generic `ShuOsherRK` exists with forward Euler, SSPRK(2,2) and
  SSPRK(3,3), each knowing its order and SSP coefficient. Still to add:
  SSPRK(s,2) for any s ≥ 2, SSPRK(s,3) for s = m² (incl. SSPRK(4,3)),
  SSPRK(10,4), and classical RK4 as a reference.
- **Implicit methods** (our own stepping, solves through DecLib's KSP
  inverses and SNES): implicit midpoint first, then the
  trapezoidal rule / Crank–Nicolson and optionally Gauss–Legendre and SDIRK.
  Linear (centered) problems use a KSP solve with the assembled or
  matrix-free operator; nonlinear (upwind/WENO) problems use Newton with the
  frozen-reconstruction linearization as Jacobian (or JFNK with it as
  preconditioner). Solver options pass through to PETSc options.
- **Energy-conserving split form** (optional, from DecLib's
  `examples/advection.cpp`): the skew form ½(K − M⁻¹K†M) with implicit
  midpoint, to verify energy conservation to round-off for centered
  schemes.
- **CFL and dt.** Done for explicit methods (dt from the CFL number, max |X|
  and h, or a fixed dt, rounded to a whole number of steps). Still to do:
  scale the CFL limit by the SSP coefficient, and implicit methods' dt.

Done when: each integrator measures its design order in time on a smooth
problem with a fine grid, and implicit midpoint conserves the discrete
energy of the split form to round-off.

## Milestone 3: Configs, sweeps and the run workflow

- **YAML config schema in Python.** The C++ reader
  (`include/advectiondec/config.hpp`) defines the keys today and rejects
  unknown ones. Still to do: the same schema in `advectiondec_tools`
  (dataclasses or pydantic, with clear errors) so configs are validated
  before a run, plus solver options once implicit methods exist and run
  metadata (seed, MPI ranks). Mesh periodicity becomes a key when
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
  whose outputs are complete; collects a summary table (CSV) of final
  errors and diagnostics across the sweep.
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
  observed orders between successive levels in every norm. Output: a CSV
  table and a log–log plot with reference slopes. Convergence studies can
  themselves be swept (e.g. one study per reconstruction).
- **Solution plotting** (Python, from the output files).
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
