# TODO

Plan for AdvectionModelDEC: a solver for the advection equation

    ∂α/∂t + L_X α = 0

for straight and twisted k-forms α (k = 0..n, n = 1, 2, 3), built on [DecLib++](https://github.com/celdredsandia/DecLib).
The solver is a C++ package on DecLib's C++ API; the workflow around it
(configs, sweeps, batch runs, convergence studies, plotting) is Python.
The top-level `README.md` lists what works now; this file lists what remains.
Work is grouped into seven milestones, in the order they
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
  periodic or open per axis (open axes take inflow data, Milestone 6). Both grid mappings
  (`straight_on_primal`, `twisted_on_primal`) are selectable.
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

- **Documentation.** Sphinx with Doxygen, Breathe and Exhale under
  `docs/`, set up as DecLib's: a user guide, the configuration reference
  and the C++ API, built strictly on every pull request and published to
  GitHub Pages from `main`.

## Milestone 1: Core solver

Done: DecLib packaging (celdredsandia/DecLib#13), the CMake package, the
`advect` driver, velocity fields, initial conditions, exact solutions,
the Lie derivative right-hand side, diagnostics and `CheckpointFile` output (`run.h5`), with
tests (see `README.md`). Follow-ups found on the way:

- **Restart.** `run.h5` already holds everything a restart needs: open it
  with `FileMode::Append`, load the last `solution` step, `truncate()` the
  series if restarting earlier, and continue. Add `advect --restart DIR`.
- **Rotation on a periodic box.** The solid-body field is not periodic, so a
  solution has to stay inside the inscribed ball. Done both ways: `vortex`
  (Milestone 5) is a periodic rotation-like field, and open boundaries with
  inflow data (Milestone 6) let a solution cross the box edges.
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
  equations are solved with one PETSc `SNES` (options prefix `time_`),
  first through `NonlinearOperator::attach()` (DecLib#22), now by DecLib's
  `NonlinearSolver` on a `NonlinearProblem`: the right-hand side is
  wrapped as a `NonlinearOperator`, and each stage sets the problem's
  coefficients, right-hand side and time. One Krylov solve for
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

Done (see `python/advectiondec_tools/convergence.py`, `plots.py` and the
README's "Convergence studies and plots"):

- **Convergence studies** (`advect-runs converge`): a sweep file with a
  `convergence` block (levels of `cells`, optional fixed `dt`, or one grid
  with several `dt` for a temporal study). Each level is an ordinary run;
  the levels are the last axis of the sweep, so studies can be swept. Errors
  in L1, L2 and L∞ come from the C++ diagnostics, or, where the exact
  solution is unknown at the final time, from `declib.post` against the
  finest level (`restrict`, `difference`, `norms`; primal-hosted forms;
  the L1 norm was added to `declib.post` for this, DecLib#29).
  `convergence.h5` holds each study's cells, h, dt, errors, orders, labels
  and level runs; `expected` orders (per swept label) with a tolerance give
  a pass/fail per study and the command's exit status.
- **Studies for every reconstruction, degree and orientation** in
  `configs/convergence/rates_{1d,2d,3d}.yaml` (constant diagonal velocity,
  SSPRK(10,4) at fixed CFL): all 72 studies reach upwind 1, centered 2,
  WENO3 3 and WENO5 4 within 0.25 between the two finest levels (128 cells
  in 1D and 2D, 64 in 3D). Plots and tables in `docs/convergence/`. WENO5
  is held to 4 by the time stepping at fixed CFL; its fifth order in space
  is DecLib's business (its TODO).
- **Plots** (`advect-runs plot`): `plot_solution` (solution and exact
  solution overlaid in 1D; solution, exact and difference panels in 2D;
  pyvista screenshots of solution and difference in 3D), all drawn with
  `declib.post`'s field plots; `plot_diagnostics` (errors, energy and mass
  drift, min/max with undershoot and overshoot bands); `plot_sweep` (a
  summary column against a swept option); `plot_convergence` (log–log, one
  line per study, panels by a second option, line style by a third,
  reference slopes); animations through `Run.animate`.
- **Regression tests** (`python/tests/test_convergence.py`, with
  `ADVECTIONDEC_ADVECT`): observed orders for every reconstruction, degree
  and orientation in 1D, 1-forms in 2D, a 2-form in 3D, and errors against
  the finest level for the deformation field; CI runs them.

Found along the way:

- The CFL number is |X| dt / h with the Euclidean speed and the smallest
  h, so a diagonal velocity's per-axis Courant numbers add up to
  cfl · sqrt(dim): explicit WENO needs cfl about 0.4 / sqrt(dim) (0.4 in
  1D at C = 6 blows up in 2D). A CFL number based on sum_i |X_i| / h_i
  would make one value work in every dimension.

## Milestone 5: Bundle-valued forms

Done (see `form.bundle` in `include/advectiondec/config.hpp` and the
README's "Bundle-valued forms"):

- **Spaces and the Lie derivative:** `form.bundle` is `scalar`, `trivial`
  (with `form.rank`), `tangent` or `cotangent` (with `fiber_orientation`),
  in DecLib's global Cartesian frame. `declib::LieDerivative` acts
  componentwise on trivial bundles and adds the velocity-gradient term
  −(∂_b X^a) T^b or +(∂_a X^b) ω_b on tangent and cotangent fibers
  (DecLib#31, with `VelocityGradient` and a per-component WENO scale).
- **Initial conditions and exact solutions:** one profile for every fiber
  component, or `initial_condition.fiber` with one entry per component;
  the exact solution pulls each component back and applies the fiber map
  (identity, J⁻¹ for vectors, Jᵀ for covectors).
- **Velocity `vortex`:** a smooth, compactly supported rotation (rigid
  inside an inner radius), periodic on the box, with its exact flow map.
  `solid_body` is not periodic, and the jump of its gradient at the box
  boundary makes tangent and cotangent advection unstable, so it is
  rejected for them.
- **Schema, diagnostics, output and plots:** both readers carry the new
  keys (drift test); per-component L1, L2 and L∞ errors
  (`*_error_fiber<c>` datasets, in summaries too) beside the fiber norms;
  bounds per component for trivial bundles; one row of panels per fiber
  component in `plot_solution` and per-component L2 errors in
  `plot_diagnostics`.
- **Convergence:** `configs/convergence/bundles_2d.yaml` (translation;
  every bundle, reconstruction and degree) reaches the scalar orders of
  `rates_2d.yaml`; `bundles_vortex_2d.yaml` shows second order for vectors
  and covectors in the non-affine part of the vortex.

Left (in DecLib's TODO): the fiber term is second order (G at the cell
center times the cochain value), which caps WENO at second order for
tangent and cotangent fibers in non-affine flows, and it needs periodic
grids.

## Milestone 6: Open boundaries with inflow data

Done (see `mesh.boundary` and `inflow` in `include/advectiondec/config.hpp`
and the README's "Open boundaries"):

- **Inflow data in DecLib** (DecLib#33). A form carries *exterior values*:
  the de Rham projection of a continuous form onto the ghost-layer cells
  beyond each non-periodic boundary (and the outer halves of dual cells cut
  by it), stored beside the ghosted local vector and zero unless set
  (`Form::set_exterior_values`). The extrusion interior product reads them
  only on the upwind side of a face; outflow faces reconstruct from inside
  (WENO5 with its renormalized inner substencils, WENO3 by one-sided
  extrapolation, centered as before). The velocity interpolation reads the
  vector field's exterior values on both sides, and `LieDerivative` builds
  those of dα from α's, so both Cartan terms get inflow data.
- **Config.** `mesh.boundary` per axis (`periodic` or `open`, one name for
  all axes) and an `inflow` section (`data: exact` or `zero`), in both
  readers (drift test). On open grids the mapping defaults to the one that
  hosts the form on the primal complex; a dual-hosted form, the skew form,
  tangent and cotangent fibers, and `exact` data for flows whose flow map
  is not known at all times are rejected.
- **Solver.** Open axes get one ghost layer more than the stencil. The
  right-hand side sets the inflow data on a copy of each stage value at the
  stage's time (exact solution or zero), the velocity form carries its own
  exterior values, and the right-hand side is non-autonomous with exact
  data.
- **Tests and studies.** C++: open-box translation in 1D and 2D at the
  periodic rates, zero inflow empties the box (upwind stays monotone),
  `solid_body` on an open box converges and beats the periodic box.
  `configs/convergence/inflow_2d.yaml` (translation, every degree,
  orientation and reconstruction) and `inflow_rotation_2d.yaml` (open
  against periodic rotation), checked by `test_convergence.py`; example
  `configs/examples/inflow_rotation_2d.yaml`.

Left:

- **WENO5 at outflow faces** has only its third-order substencil inside
  the box at the last face, which limits 1- and 2-forms to L2 order 3.5
  (L∞ 3) on open boxes; a fourth-order one-sided closure would restore
  4 in L2 (DecLib).
- **Dual-hosted forms, tangent and cotangent fibers, and the skew form**
  on open grids: Milestone 7 (done; the skew form for 0-forms only).
- **Inflow data for `deformation` and `compressible`**, whose flow maps are
  known only at whole periods, would need the flow map at all times (or
  time-integrated characteristics); only `zero` data is allowed for them now.

## Milestone 7: Everything on open grids

Lift the three open-grid rejections left by Milestone 6, smallest first.
Each item is a DecLib PR that merges before its AdvectionModelDEC PR (CI
builds DecLib main). An item is done when its checks pass in CI, its
rejection is gone from both config readers (drift test), and
`docs/user-guide/open-boundaries.rst`, `configuration.rst` and this file
say so. Decided (Chris, 2026-12-05): the third-order WENO5 outflow closure
is acceptable for all of it, and the skew form comes in both a SAT and a
strong inflow version.

Done (DecLib#37, here PR #10):

- **Tangent and cotangent fibers.** DecLib's `VelocityGradient` uses
  one-sided second-order stencils at non-periodic boundaries (exact for
  affine velocities) and reads the velocity's exterior values. Here the
  bundle rejection on open grids is gone and `solid_body` is refused for
  tangent and cotangent fibers only on periodic grids. Vector and covector
  forms rotating on an open box converge (C++ test), and
  `configs/convergence/bundles_open_2d.yaml` (solid-body rotation, exact
  inflow, up to 256²) gives every bundle the orders of its trivial
  baseline: centered 2.00 to 2.01, WENO3 2.95 to 3.00, WENO5 3.9 for 0-forms and 2.96 to 2.99 for 1- and 2-forms (the third-order outflow closure). Deviation: 1-forms need `velocity_order: 4` there;
  with the default second-order velocity interpolation they are second
  order under any non-constant velocity (as in `bundles_vortex_2d`), and
  WENO5 1-forms reach 3, not 3.5.
- **Dual-hosted forms.** DecLib closes the cut boundary cells: boundary
  fluxes from the inflow data or extrapolated from inside, the trace of α
  for dα, exterior values clipped to the inner part of cut faces, the same
  terms in the linear part, and a stencil width of at least 3. Here the
  mapping rejection is gone, dual-hosted forms get width 3, and `zero` data
  are set as zero exterior values (the closure reads them). Zero inflow
  empties the box (C++ test). Deviation: the cut cells are first order
  locally for 1- and 2-forms, so the orders are below the primal ones:
  `configs/convergence/inflow_dual_2d.yaml` (a study of its own rather
  than a mapping sweep in `inflow_2d.yaml`) gives upwind 0.91, centered
  2.0, WENO3 2.99 for 0-forms and 2.6 to 2.8 otherwise, WENO5 3.8 for
  0-forms and 2.2 to 2.5 otherwise. Not done: the mass balance against the
  time-integrated boundary flux, which needs a mass-flux diagnostic.

Done (DecLib#39, here the skew PR):

- **The skew form**, for primal-hosted 0-forms (scalar or trivial bundle).
  DecLib's `SkewLieDerivative` builds the split form
  ½(A − M⁻¹A†M) with A the centred L_X whose exterior values are
  extrapolated linearly from inside, so that M A + Aᵀ M = B holds (a DecLib
  test checks it), and keeps the diagonal B on the boundary cells, split
  into B_out and B_in:
  - *SAT:* L α = ½(A − M⁻¹A†M)α + ½M⁻¹(B_out α + B_in(2g − α)), with g
    the exterior values of α (the inflow data).
  - *Strong:* the inflow cells are set to g after every stage (identity
    rows in an implicit solve, `RightHandSide::constrain`), and the rest
    evolve with ½(A − M⁻¹A†M)α + ½M⁻¹B_out α.

  Here `lie_form: skew` is allowed on open grids for primal-hosted 0-forms,
  with the new key `inflow.skew: sat | strong` (default `sat`, sweepable)
  and a `boundary_flux` diagnostics column (the boundary terms of the
  energy rate). With implicit midpoint, the SAT energy change per step
  equals Δt times the boundary terms at the midpoint to 1e-11 relative
  (C++ test); strong inflow keeps the inflow cells equal to the data to
  1e-12; `configs/convergence/skew_open_2d.yaml` (translation and
  solid-body rotation, both versions) gives 1.97 to 2.00. Decided (Chris,
  2026-12-05): 0-forms now, the other degrees later. Not checked
  separately: the bound on the strong version's energy growth by the
  data's inflow flux.

Left:

- **The skew form for k-forms, k ≥ 1, and dual-hosted forms** on open
  grids. For cells that extend along an axis, a constant extrapolation of
  the exterior values keeps summation by parts but is zeroth order
  locally, and a linear one makes B indefinite. It needs a different
  closure in DecLib (a boundary-modified energy norm, or boundary-adapted
  centred stencils).

## Milestone 8: Scheme options

Requested by Chris (2026-12-05): three options of DecLib's advection
schemes (DecLib#41), exposed in the config.

- [x] **Smooth upwind switch.** `discretization.upwind_switch: sign | tanh |
  algebraic` with `discretization.switch_width` (the velocity scale δ):
  upwind and WENO blend the reconstructions from both sides with a smooth
  step θ(u) instead of picking a side by the sign of u. The order is kept
  (1D translation, WENO5: 4.97 for every switch).
- [x] **Adjoint fiber term.** `discretization.fiber_term: gradient |
  adjoint`: for covector-valued twisted top-degree forms with straight
  fibers and `velocity.representation: vector`, the fiber term is the
  adjoint of the transport term, so L_u does no work on u for every
  reconstruction. Periodic grids only. `schemes_vortex_2d.yaml` sweeps both
  fiber terms and the three switches in a vortex.
- [x] **Density-weighted velocity.** `velocity.density: {profile, params}`:
  the velocity form becomes the flux F of ρu and the run advects by
  F / ρ̄, with ρ̄ the centered face average of ρ (the density is a
  prescribed profile, the recommended answer while Chris's choice is open).
  Second order on periodic and open boxes (`density_2d.yaml`); the
  second-order ρ̄ caps every reconstruction at two.

Follow-ups (Chris, 2026-12-05; DecLib#44): Chris chose both densities,
prescribed first, and asked for a fourth-order face density and the
adjoint fiber term on open grids.

- [x] **Adjoint fiber term on open grids.** The exterior values of u and
  m enter both the transport term and its adjoint, so with zero data L_u
  does no work on u. Needs the form on the primal complex and
  `velocity_order: 2` (`adjoint_open_2d.yaml`).
- [x] **Fourth-order face density.** `discretization.density_order: 2 | 4`:
  ρ̄ from the four cells along the normal and F / ρ̄ corrected to the face
  average of u at fourth order. With `velocity_order: 4` WENO5 reaches
  fourth order on a periodic box and on an open box for 0-forms; 1- and
  2-forms on the open box are third order at the outflow, with or without
  a density (`density4_2d.yaml`).
- [x] **Advected density.** `velocity.density: {profile: advected}`: ρ is
  the advected twisted top-degree form itself, transported by
  F / ρ̄(ρ), with F built from the exact density. Nonlinear, so implicit
  stages use Newton (`advected_density_2d.yaml`).
- [x] The stepper moved to DecLib's `NonlinearProblem`/`NonlinearSolver`
  (DecLib main removed `SnesResidual`).
- [x] Updated for DecLib's operator and solver follow-ups (DecLib#45):
  the stage operator reports whether the right-hand side's Jacobian is
  exact, so an advected density with `centered` runs Newton with the
  assembled exact Jacobian instead of Jacobian-free Newton–Krylov, and the
  docs no longer describe `NonlinearOperator::attach()`.

## Dependencies on DecLib

Things this project needs from DecLib are raised there rather than worked
around here. Done so far: CMake packaging and an HDF5-enabled PETSc cache
(DecLib#13), `declib.post` as an installable package (DecLib#27) with an L1
norm (DecLib#29), proxy reconstruction of point values for plotting k-forms
(`ProxyReconstruction`, `declib.post.proxy`), the `SnesResidual` returned
by `NonlinearOperator::attach()` (DecLib#22), and the Lie derivative of
bundle-valued forms (DecLib#31), inflow data on non-periodic grids
(exterior values, DecLib#33), and `VelocityGradient` and dual-hosted forms
on them (DecLib#37), and the skew form with SAT and strong inflow on open
grids for 0-forms (`SkewLieDerivative`, DecLib#39), and smooth upwind
switches, the adjoint fiber term and density-weighted velocities
(DecLib#41). Open:

- A fourth-order WENO5 closure at outflow faces (Milestone 6).
- A skew-form closure on open grids for k-forms, k ≥ 1 (Milestone 7).
- A higher-order fiber term for tangent and cotangent forms (DecLib's TODO).

## Open questions for Chris

None at the moment.
