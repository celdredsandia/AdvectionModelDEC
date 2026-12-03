# TODO

Plan for AdvectionModelDEC: a solver for the advection equation

    ∂α/∂t + L_X α = 0

for straight and twisted k-forms α (k = 0..n, n = 1, 2, 3), built on [DecLib++](https://github.com/celdredsandia/DecLib).
No code exists yet. The solver is a C++ package on DecLib's C++ API; the
workflow around it (configs, sweeps, batch runs, convergence studies,
plotting) is Python. Scalar forms come first; bundle-valued forms are a later milestone.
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
- **Config parsing in C++.** yaml-cpp (found or fetched by CMake). The
  Python side owns the schema definition and validates configs before a
  run; the C++ side rejects unknown keys so the two cannot drift silently.
- **Outputs.** One directory per run: the resolved config (YAML), a metrics
  time series (CSV), and solution snapshots with the grid coordinates and
  cell measures needed to plot them. Fields are written as HDF5 through
  PETSc's HDF5 viewer (`PetscViewerHDF5`) and read in Python with h5py, so
  PETSc must be built with HDF5 (`--download-hdf5`).

## Milestone 1: Core solver

The smallest thing that advects any k-form with any supported velocity and
reports errors.

- **DecLib packaging** (a pull request in DecLib). Install a
  `DecLibConfig.cmake` and `DecLibConfigVersion.cmake` that export the
  `DecLibTargets` set (as `DecLib::declib`) and find PETSc, Kokkos and MPI
  for the consumer; add `--download-hdf5` to DecLib's `petsc-cache` PETSc
  build and to the documented configure line. Done when a separate CMake
  project builds against an installed DecLib with `find_package(DecLib)`,
  tested in DecLib's CI. In progress: celdredsandia/DecLib#13.
- **Package skeleton.** CMake project with `include/advectiondec/`,
  `src/`, `apps/advect.cpp`, GoogleTest `tests/`, and `python/` (a
  `pyproject.toml` for the workflow tools, with pytest). README with build
  instructions pointing at DecLib's build (or its `tools/cloud-setup.sh` +
  `petsc-cache` tarball for CI and cloud sessions).
- **Problem setup.** Build a `DiscreteManifold` from (dimension, cells,
  lengths, periodicity, grid mapping) and the form space from (degree,
  orientation), scalar-valued.
- **Velocity fields.** A registry of analytic velocity fields, each able to
  produce both representations with DecLib's `FormSpace::from_vector_field`:
  the flux (`FieldKind::NMinusOneForm`) in a twisted (n−1)-form space, and
  the components (`FieldKind::Components`) in a straight tangent-bundle
  0-form space. Steady and time-dependent fields (time-dependent ones
  are re-evaluated at each stage time). Initial set: constant, solid-body
  rotation (2D, 3D about an axis), divergence-free deformational flow
  (LeVeque-type, reverses at T/2), and a compressible (non-divergence-free)
  field to exercise density vs scalar behaviour.
- **Lie derivative operator.** `F(alpha) = -L_X alpha` as a DecLib
  `NonlinearOperator`, using the composed Cartan form d i_X + i_X d that
  DecLib provides (no new Lie derivative in DecLib):
  - centered (bilinear): `declib::lie_derivative(X, space, scheme)`;
  - upwind and WENO: `declib::lie_derivative` rejects non-bilinear schemes,
    so apply the same composition from DecLib's `InteriorProduct` and
    `ExteriorDerivative` (dropping d i_X for k = 0 and i_X d for k = n), with
    the Jacobian composed the same way from `InteriorProduct::linearization`
    for implicit solves.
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
  mapping), form (degree, orientation; bundle once Milestone 5 lands),
  velocity (field,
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
