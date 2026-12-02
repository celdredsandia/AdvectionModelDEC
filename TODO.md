# TODO

Plan for AdvectionModelDEC: a solver for the advection equation

    ∂α/∂t + L_X α = 0

for straight and twisted k-forms α (k = 0..n, n = 1, 2, 3, scalar or
bundle-valued), built on [DecLib++](https://github.com/celdredsandia/DecLib).
No code exists yet. The solver is a C++ package on DecLib's C++ API; the
workflow around it (configs, sweeps, batch runs, convergence studies,
plotting) is Python. Work is grouped into four milestones, in the order they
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
- **Config parsing in C++.** yaml-cpp (found or fetched by CMake). The
  Python side owns the schema definition and validates configs before a
  run; the C++ side rejects unknown keys so the two cannot drift silently.
- **Outputs.** One directory per run: the resolved config (YAML), a metrics
  time series (CSV), and solution snapshots with the grid coordinates and
  cell measures needed to plot them. Proposed field format: HDF5 through
  PETSc's HDF5 viewer if the PETSc build has it, otherwise PETSc binary
  files read by `PetscBinaryIO` in Python.

## Milestone 1: Core solver

The smallest thing that advects any k-form with any supported velocity and
reports errors.

- **Package skeleton.** CMake project with `include/advectiondec/`,
  `src/`, `apps/advect.cpp`, GoogleTest `tests/`, and `python/` (a
  `pyproject.toml` for the workflow tools, with pytest). README with build
  instructions pointing at DecLib's build (or its `tools/cloud-setup.sh` +
  `petsc-cache` tarball for CI and cloud sessions).
- **Problem setup.** Build a `DiscreteManifold` from (dimension, cells,
  lengths, periodicity, grid mapping) and the form space from (degree,
  orientation, bundle).
- **Velocity fields.** A registry of analytic velocity fields, each able to
  produce both representations: flux via the de Rham map of i_X vol into a
  twisted (n−1)-form space, vector 0-form via point values into a tangent
  bundle 0-form space. Steady and time-dependent fields (time-dependent ones
  are re-evaluated at each stage time). Initial set: constant, solid-body
  rotation (2D, 3D about an axis), divergence-free deformational flow
  (LeVeque-type, reverses at T/2), and a compressible (non-divergence-free)
  field to exercise density vs scalar behaviour.
- **Lie derivative operator.** A DecLib `NonlinearOperator`,
  `F(alpha) = -L_X alpha`, that works for every reconstruction:
  - bilinear (centered): wrap DecLib's Lie derivative / `fix_left`;
  - nonlinear (upwind, WENO): apply `InteriorProduct` and d directly, with
    the Jacobian from `InteriorProduct::linearization` for implicit solves.
- **Initial conditions.** A registry of smooth and non-smooth initial forms
  given as callables for `FormSpace::from_function`: Gaussian bump, cosine
  bells, sine waves, slotted cylinder / step (for overshoot testing), and
  k-form versions (e.g. α = f(x) dx^i ∧ …) for each degree.
- **Exact solutions.** α(t) = (φ_t^{-1})^* α_0 where φ_t is the flow map.
  Closed form for constant and solid-body flows; for flows that return to
  the start (deformational flow over a period) use α(T) = α_0.
- **Single-run driver.** `advect cfg.yaml` (also `mpiexec -n N advect
  cfg.yaml`): sets up, steps to the final time, writes the outputs above.
  PETSc options can be appended on the command line.

Done when: a 2D straight 0-form and a twisted 2-form are each advected by
solid-body rotation with both velocity representations and every
reconstruction, and the errors at one revolution decrease under refinement.

## Milestone 2: Time integrators

- **Explicit RK from Shu–Osher tableaux** (C++, our own implementation), demonstrated with the SSPRK
  families: SSPRK(s,2) for any s ≥ 2, SSPRK(s,3) for s = m² (incl. SSPRK(3,3)
  and SSPRK(4,3)), SSPRK(10,4), plus forward Euler and classical RK4 as
  references. Each method knows its order and SSP coefficient, so the
  driver can set dt from a CFL number.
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
- **CFL and dt.** dt from a CFL number, max |X| and h, or fixed dt; final
  time rounded to a whole number of steps.

Done when: each integrator measures its design order in time on a smooth
problem with a fine grid, and implicit midpoint conserves the discrete
energy of the split form to round-off.

## Milestone 3: Configs, sweeps and the run workflow

- **YAML config schema,** defined in Python (dataclasses or pydantic, with
  clear errors) and mirrored by the C++ reader, covering: mesh (dim, cells, lengths, periodicity, grid
  mapping), form (degree, orientation, bundle), velocity (field,
  representation, parameters), initial condition and parameters,
  discretization (reconstruction, WENO epsilon, velocity order), time
  integrator (method, CFL or dt, final time, solver options), output
  (snapshot cadence, diagnostics, plots), and run metadata (name, seed,
  MPI ranks).
- **Sweep generator.** `advect sweep sweep.yaml -o runs/` expands a base
  config plus a `sweep:` block into one config per combination. Supports
  Cartesian products and zipped lists over any dotted key (e.g.
  `discretization.reconstruction`, `initial_condition.name`,
  `time.method`, `mesh.cells`, `velocity.representation`,
  `form.orientation`). Generated names are deterministic and readable.
- **Batch runner** (Python). `advect-runs run runs/` launches the `advect`
  executable for every config, serially or
  with a process pool, optionally each under `mpiexec -n N`; skips runs
  whose outputs are complete; collects a summary table (CSV) of final
  errors and diagnostics across the sweep.
- **Diagnostics,** computed in C++ and recorded every N steps:
  - errors against the exact solution in L1, L2 (DecLib mass/pairing
    norms) and L∞;
  - integral invariants: total mass ∫α for top forms (twisted n-forms),
    discrete energy ½⟨α, Mα⟩;
  - for scalars (0-forms) and densities (n-forms): min and max, and
    undershoot/overshoot relative to the bounds of the initial data (for a
    density under a compressible flow, relative to the exact solution's
    bounds instead, since the initial bounds do not hold).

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
    vector field; bundle-valued forms one component per panel.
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

## Dependencies on DecLib

Things this project may need from DecLib, to raise there rather than work
around here:

- A Lie derivative that accepts non-bilinear (upwind/WENO) schemes, or
  confirmation that composing `InteriorProduct` with d is the intended
  route.
- An installable CMake package config (`DecLibConfig.cmake`) so this
  project can `find_package` it. DecLib declares a `DecLibTargets` export
  set but does not install a config file yet; until it does, this project
  can pull DecLib in with `add_subdirectory`/`FetchContent`.
- The `from_vector_field` helper (an open question in DecLib's TODO), to
  build fluxes and vector 0-forms from an analytic velocity.
- A reconstruction of point values / proxy vectors from cochains for
  plotting k-forms with 0 < k < n.
- Non-periodic boundaries with inflow data, if non-periodic test cases are
  wanted (not planned in this first pass).

## Open questions for Chris

- Output format for fields: HDF5 (needs PETSc built with HDF5) or PETSc
  binary?
- Should bundle-valued forms be in the first milestone, or after scalar
  forms work end to end?
