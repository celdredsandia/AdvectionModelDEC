# AdvectionModelDEC

> **This repository is archived.** The solver moved into
> [GEMINA-DEC](https://github.com/celdredsandia/GEMINA-DEC) as its
> `prescribed-advection` model, which shares GEMINA-DEC's time integrators,
> run tools and verification report with its other models. GEMINA-DEC ports
> or covers every test here and runs the 15 convergence studies with the
> orders asserted here as minimum orders; the move is described in its
> [plan](https://github.com/celdredsandia/GEMINA-DEC/blob/main/plans/advection-and-hodge-laplacian-models.md). New work and
> open items go to GEMINA-DEC's [`TODO.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/TODO.md).
>
> | Here | In GEMINA-DEC |
> |---|---|
> | `advect` with a YAML config | `gemina-run` with `model.type: prescribed-advection`: [models page](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/models.md), examples in [`configs/tracer-advection/`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/configs/tracer-advection) |
> | equation, bundles, discretization, open boundaries | [`docs/theory/advection.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/theory/advection.md) |
> | time stepping (SSP Runge–Kutta, implicit midpoint, Crank–Nicolson, SDIRK) | [`docs/user-guide/time-integration.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/time-integration.md) |
> | configuration, output (`run.h5`) | [`configuration.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/configuration.md), [`output.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/output.md) (`statistics.h5`, `fields.h5`) |
> | `advectiondec_tools` (sweeps, batches, summaries) | `gemina_workflows`: [`workflows.md`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/user-guide/workflows.md) |
> | `configs/convergence/`, `docs/convergence/` | [`workflows/verification/advection-*.yaml`](https://github.com/celdredsandia/GEMINA-DEC/blob/main/workflows/verification) in the [verification report](https://github.com/celdredsandia/GEMINA-DEC/blob/main/docs/verification/index.md) |
>
> The rest of this README describes the code as it was when it moved.

Solves the advection equation

    ∂α/∂t + L_X α = 0

for straight and twisted k-forms α on structured grids in 1D, 2D and 3D,
periodic or open with inflow data, with discrete exterior calculus from
[DecLib++](https://github.com/celdredsandia/DecLib). The solver is a C++
library and an executable, `advect`, that runs one simulation from one YAML
config. A Python package, `advectiondec_tools`, validates configs, expands
parameter sweeps, runs them in batches, summarizes them, and reads the run
directories `advect` writes.

## Status

- **Forms:** k-forms of every degree 0 ≤ k ≤ n, straight or twisted,
  with either orientation hosted on the primal grid (`straight_on_primal`
  or `twisted_on_primal`), on uniform `DMStag` grids, periodic or open per
  axis (see "Open boundaries" below); scalar, or valued in a trivial,
  tangent or cotangent bundle (see "Bundle-valued forms" below).
- **Velocity:** a twisted (n−1)-form (the flux i_X vol) or a straight
  vector-valued 0-form (the components X^b), built with DecLib's
  `FormSpace::from_vector_field`. Analytic fields: `constant`,
  `solid_body` (2D, 3D), `vortex` (a smooth, compactly supported rotation,
  periodic; 2D, 3D), `deformation` (LeVeque's reversing swirl, 2D, 3D;
  time-dependent) and `compressible` (a periodic flow along one axis with
  non-zero divergence).
- **Lie derivative:** DecLib's `declib::LieDerivative` (Cartan's formula
  d i_X + i_X d with the extrusion interior product) for the centered,
  upwind, WENO3 and WENO5 reconstructions, with velocity interpolation of
  order 2, 4 or 6.
- **Initial conditions:** α₀ = f(x) Σ c_I dx^I with profiles `sine`,
  `gaussian`, `cosine_bell` and `box`.
- **Exact solutions:** α(t) = ψ_t^* α₀ with ψ_t the inverse flow map, for
  every degree, wherever the flow map is known (always for `constant`,
  `solid_body` and `vortex`; at multiples of the period for `deformation` and
  `compressible`).
- **Time stepping:** our own Runge–Kutta methods. Explicit, in Shu–Osher
  form: `forward_euler`, `ssprk<s>2` (s ≥ 2), `ssprk33`, `ssprk<m²>3`
  (`ssprk43`, `ssprk93`, ...), `ssprk104` and `rk4`. Diagonally implicit:
  `implicit_midpoint`, `crank_nicolson`, `sdirk2` and `sdirk3`, solved with
  PETSc's SNES (options prefix `time_`): one Krylov solve for linear
  schemes, Jacobian-free Newton–Krylov for WENO. The step comes from a CFL
  number (scaled by the SSP coefficient for SSP methods) or is fixed, and
  lands exactly on the final time.
- **Energy-conserving split form:** `discretization.lie_form: skew`, the
  skew-adjoint part ½(L − M⁻¹L†M) of the centered Lie derivative; with
  implicit midpoint it conserves the energy to round-off.
- **Diagnostics,** every N steps: errors in L1, L2 and L∞ against the exact
  solution, the energy norm, the mass of n-forms, and for scalars and
  densities the min, max, undershoot and overshoot.
- **Output:** `config.yaml` (resolved) and `run.h5`, a DecLib
  `CheckpointFile` with the mesh, the solution, exact solution and velocity
  as time series of forms, and the diagnostics; plus `run.xdmf` for
  ParaView and VisIt in 2D and 3D. The files do not depend on the number of
  MPI ranks, and C++ reloads them with `declib::CheckpointFile`. A finished
  run is marked complete with its step count, MPI ranks, wall time and
  implicit solver iterations.
- **Workflow** (`advect-runs`, Python): the config schema, checked against
  the C++ reader; sweep files (Cartesian products, zipped lists, labelled
  options, exclusions) expanded into one config per run; a batch runner
  (several runs at a time, each under `mpiexec` with its own rank count and
  PETSc options, skipping finished runs); and `summary.h5`, the options and
  first and last diagnostics of every run of a sweep, read back as a table.
- **Convergence studies** (`advect-runs converge`): a study file runs a
  config (or every combination of a sweep) on a sequence of grids at fixed
  CFL, at fixed dt, or on one grid with decreasing dt; observed orders in
  L1, L2 and L∞ from the C++ errors, or against the finest level with
  `declib.post` where the exact solution is unknown; `convergence.h5` and
  log–log plots with reference slopes.
- **Plots** (`advect-runs plot`, matplotlib and pyvista): the solution
  against the exact solution (overlaid in 1D, side by side with the
  difference in 2D and 3D), diagnostics time series (errors, energy and
  mass drift, undershoot and overshoot), sweep comparisons and convergence
  plots. The field plots are `declib.post`'s.

Measured L2 convergence rates at fixed CFL with SSPRK(3,3) (from the
tests): upwind 0.94, centered 2.0, WENO5 3.7 (time-limited) in 1D;
centered 2.0 for every degree and orientation in 2D; WENO5 4.6 to 4.7 in 2D
at CFL 0.2. Top-degree forms conserve mass to round-off in compressible and
time-dependent flows. Every time method measures its design order in time
on the advection problem, and the skew form with implicit midpoint keeps
the energy constant to below 1e-12 relative at CFL 2.

Observed L2 orders from the convergence studies in
[`configs/convergence/`](configs/convergence/) (constant diagonal velocity,
SSPRK(10,4) at fixed CFL, every degree and both orientations, between the
two finest levels: 128 cells in 1D and 2D, 64 in 3D): upwind 0.89 to 0.95,
centered 2.00, WENO3 2.86 to 2.99, WENO5 4.0 to 4.5 (fourth-order time
stepping). Plots and tables: [`docs/convergence/`](docs/convergence/).

The documentation (user guide, configuration reference, C++ API) is in
[`docs/`](docs/), built with Sphinx, Doxygen, Breathe and Exhale as
DecLib's is: `pip install -r docs/requirements.txt`, then
`make -C docs html` (needs `doxygen`). CI publishes it to GitHub Pages
from `main`.

[`plans/TODO.md`](plans/TODO.md) records the milestones and what remains.

### Bundle-valued forms

`form.bundle` makes the advected form vector-valued, in DecLib's global
Cartesian frame:

- `trivial` (with `form.rank: r`): r components, each advected like a
  scalar form;
- `tangent`: vector-valued forms, L_X T = (L_X T^a) − (∂_b X^a) T^b
  (so a vector field Y moves by L_X Y = [X, Y]);
- `cotangent` (`fiber_orientation: straight` or `twisted`): covector-valued
  forms, L_X ω = (L_X ω_a) + (∂_a X^b) ω_b.

```yaml
form: {degree: 1, bundle: tangent}       # rank = dim, filled in
velocity: {field: vortex}
initial_condition:
  profile: gaussian                      # shared by the entries below
  fiber:                                 # optional: one entry per fiber component
    - {params: {center: [0.5, 0.7], width: 0.1}, components: [1, 0]}
    - {params: {center: [0.55, 0.7], width: 0.08}}
```

The exact solution pulls each component back and maps the fiber with
J⁻¹ (vectors) or Jᵀ (covectors), J the Jacobian of the inverse flow map.
Diagnostics add per-component errors (`l2_error_fiber0`, ...) to the fiber
norms, and `plot_solution` draws one row of panels per component. The
tangent and cotangent term uses the velocity gradient at cell centers,
which is exact for affine velocities and second order otherwise, and needs
a periodic, smooth velocity (`solid_body` is rejected for them).

Observed L2 orders (SSPRK(10,4) at fixed CFL, between the two finest
levels; tables and plots in [`docs/convergence/`](docs/convergence/)):

- [`bundles_2d.yaml`](configs/convergence/bundles_2d.yaml), constant
  velocity, rank-2 trivial, tangent and cotangent 0-, 1- and 2-forms up to
  128²: every bundle measures exactly the orders of its scalar components
  (upwind 0.89, centered 2.00, WENO3 2.93 to 2.99, WENO5 4.25 to 4.28).
- [`bundles_vortex_2d.yaml`](configs/convergence/bundles_vortex_2d.yaml),
  the non-affine part of a vortex, up to 256²: tangent and cotangent forms
  track the trivial bundle (no fiber term) at every level, with errors 2
  to 5 times larger (their solutions also differ, being stretched by the
  flow). Centered 1.97 to 2.00, WENO5 2.03 to
  2.24 (capped at 2 by the velocity interpolation and the fiber term),
  WENO3 1.72 to 2.53 and upwind 0.73 to 0.80, both still approaching their
  orders, as the trivial bundle is (WENO3 1.87 to 2.61, upwind 0.78 to
  0.84).

### Open boundaries

`mesh.boundary` makes axes open (one name for every axis, or one per axis):

```yaml
mesh: {dim: 2, cells: 64, boundary: open}   # or [open, periodic]
inflow: {data: exact}                       # or zero
```

On an open axis the form leaves freely through the outflow faces and
enters through the inflow faces with *inflow data*: DecLib's exterior
values, the de Rham projection of the exact solution onto the ghost cells
beyond the boundary, set at the time of every Runge–Kutta stage (`exact`,
for `constant`, `solid_body` and `vortex`, whose flow maps are known at
all times), or nothing (`zero`). The interior product reads the data only
on the upwind side of a face; outflow faces reconstruct from inside the
box. The grid gets one ghost layer more than the scheme's stencil.

Open grids need the form hosted on the primal complex, so the mapping
defaults to `twisted_on_primal` for twisted forms there (and stays
`straight_on_primal` otherwise). The skew form and tangent and cotangent
fibers need periodic grids. Mass and energy change by what crosses the
boundary.

Observed L2 orders (tables and plots in [`docs/convergence/`](docs/convergence/)):

- [`inflow_2d.yaml`](configs/convergence/inflow_2d.yaml), a sine profile
  translated obliquely across an open box (SSPRK(10,4) at CFL 0.2, every
  degree and orientation, up to 128²): upwind 0.92 to 0.94, centered 2.00
  to 2.01 and WENO3 2.92 to 2.99, as on the periodic box; WENO5 4.92 for
  0-forms and 3.51 to 3.53 for 1- and 2-forms, whose last outflow face
  has only WENO5's third-order substencil inside the box (L∞ 3.01; an
  O(h³) error in one strip of cells gives L2 order 3.5). WENO3's L∞ order
  for 1- and 2-forms is 2.3 to 2.5, from its one-sided closure there.
- [`inflow_rotation_2d.yaml`](configs/convergence/inflow_rotation_2d.yaml),
  one revolution of `solid_body` rotation of a Gaussian density whose tails
  cross the box edges, up to 192²: on the open box centered 1.86, WENO3
  1.82 and WENO5 4.53 between the two finest levels; on the periodic box,
  where the rotation field's gradient jumps at the boundary, the errors
  stall (centered 1.21, WENO3 1.15, WENO5 0.43).

[`configs/examples/inflow_rotation_2d.yaml`](configs/examples/inflow_rotation_2d.yaml)
is the rotation example.

## Building

Needs a C++20 compiler, CMake 3.24+, MPI, PETSc 3.22 or later configured
with Kokkos and HDF5, DecLib++ installed with its CMake package, yaml-cpp
and GoogleTest. In a fresh Ubuntu 24.04 container DecLib's setup script
installs a prebuilt PETSc with Kokkos and HDF5 into `/opt/petsc`:

```bash
git clone https://github.com/celdredsandia/DecLib.git
sudo DecLib/tools/cloud-setup.sh
sudo apt-get install libyaml-cpp-dev
export PKG_CONFIG_PATH=/opt/petsc/lib/pkgconfig Kokkos_DIR=/opt/petsc/lib/cmake/Kokkos
cmake -S DecLib -B DecLib/build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDECLIB_BUILD_TESTS=OFF -DDECLIB_BUILD_EXAMPLES=OFF
cmake --build DecLib/build -j && sudo cmake --install DecLib/build --prefix /opt/declib

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_PREFIX_PATH=/opt/declib
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The Python tools: `pip install -e "python[test]"` (or `"python[plot]"` for
matplotlib and pyvista). Configs, sweeps, runs and summaries need only
NumPy, h5py and PyYAML; reading meshes and forms needs DecLib's
`declib.post` (h5py and NumPy, no PETSc), not on PyPI: put DecLib's
`python/` directory on `PYTHONPATH`. Then
`PYTHONPATH=DecLib/python python -m pytest python/tests`. With
`ADVECTIONDEC_ADVECT=build/advect` the tests also check the Python schema
against `advect --check` and run the example sweep, and with
`ADVECTIONDEC_EXAMPLE_RUNS=build/tests/runs` they read and plot the example
runs that `ctest` wrote and check the solver's diagnostics against
`declib.post`'s norms.

## Running

```bash
./build/advect configs/examples/rotate_density_2d.yaml
mpiexec -n 4 ./build/advect configs/examples/rotate_density_2d.yaml --output runs/rot
```

PETSc options can follow the config path, for example
`-time_snes_monitor -time_pc_type hypre` for an implicit method, or go in
the config's `run.petsc_options` (the command line wins).
`advect --check config.yaml` validates a config and prints it with every
default filled in. A config:

```yaml
name: rotate_density_2d
mesh: {dim: 2, cells: [48, 48], lengths: [1, 1], boundary: periodic, mapping: straight_on_primal}
form: {degree: 2, orientation: twisted}
velocity: {field: solid_body, representation: vector, params: {omega: 6.283185307179586}}
initial_condition: {profile: cosine_bell, params: {center: [0.5, 0.75], radius: 0.15}}
discretization: {reconstruction: weno5, weno_epsilon: 1, velocity_order: 2}
time: {method: ssprk33, cfl: 0.4, final_time: 1.0}
output: {directory: runs/rotate_density_2d, diagnostics_every: 10, snapshots_every: 50}
run: {ranks: 1, petsc_options: {}}   # ranks: what advect-runs launches it on
```

Unknown keys and parameters are errors. The fields, profiles and their
parameters are documented in `include/advectiondec/fields.hpp`, the keys in
`include/advectiondec/config.hpp`, and the output layout in
`include/advectiondec/output.hpp`. Reading a run in Python:

```python
from declib import post
from advectiondec_tools import Run

run = Run("runs/rotate_density_2d")
d = run.diagnostics                   # dict of arrays: time, l2_error, mass, overshoot, ...
times = run.times()                   # times of the "solution" snapshots
alpha = run.form("solution", step=-1) # a declib.post.FormData; this dual 2-form is stored on vertices:
                                      # alpha.values["vertex"], shape (1, Nx, Ny, 1)
exact = run.form("exact", time=times[-1])
err = post.norms(post.difference(alpha, exact))   # = d["l2_error"][-1]
run.plot("solution")                  # declib.post's plot for the dimension and degree
run.animate("solution", "rotate.gif")
```

Everything else in `declib.post` (densities, vector proxies, restriction
to coarser grids, mesh plots) works on `run.form(...)` and `run.h5_path`.

and in C++, on any number of ranks:

```cpp
auto file = declib::CheckpointFile::open(PETSC_COMM_WORLD, "runs/rotate_density_2d/run.h5",
                                         declib::FileMode::Read);
auto M = file->load_manifold("mesh");
declib::Form alpha = file->load(M->space(2, declib::Orientation::Twisted), "solution");  // last step
```

## Sweeps and batch runs

A sweep file varies dotted keys of a base config
([`configs/sweeps/translate_1d.yaml`](configs/sweeps/translate_1d.yaml)):

```yaml
name: translate_1d
base: ../examples/translate_1d.yaml       # or an inline config
set: {output.diagnostics_every: 16}       # in every run
sweep:
  discretization.reconstruction: [centered, upwind, weno3, weno5]
  initial_condition:                      # labelled options replace the whole section
    sine: {profile: sine}
    bell: {profile: cosine_bell, params: {radius: 0.2}}
    box: {profile: box, params: {half_widths: 0.15}}
  zip:                                    # these advance together
    time.method: [ssprk33, ssprk104, sdirk3]
    time.cfl: [0.5, 0.5, 2.0]
exclude:
  - {discretization.reconstruction: centered, initial_condition: box}
```

```bash
advect-runs sweep configs/sweeps/translate_1d.yaml -o runs/translate_1d   # 33 run configs
advect-runs run runs/translate_1d -j 4 --advect build/advect              # then writes summary.h5
advect-runs summary runs/translate_1d --no-write                          # print the table
advect-runs run runs/translate_1d --ranks 2 --mpiexec "mpiexec --oversubscribe" -- -time_snes_monitor
advect-runs check my_config.yaml --advect build/advect                    # Python and C++ readers
```

`sweep` writes `<dir>/<run>/input.yaml` for each run, named after its
options (`reconstruction-weno5__initial_condition-box__method-sdirk3`), and
the manifest `<dir>/sweep.yaml`; every config is validated before anything
is written. `run` takes sweep directories, run directories or config files,
runs `jobs` at a time, logs each run to `<run>/advect.log`, keeps going past
failures, and skips runs whose `run.h5` is marked complete by a run of the
same config. In Python:

```python
from advectiondec_tools import read_summary

s = read_summary("runs/translate_1d")
s.params["discretization.reconstruction"], s.final["l2_error"], s.info["wall_time"]
print(s.table())                         # or s.to_pandas() with pandas installed
```

## Convergence studies and plots

A study file is a sweep file with a `convergence` block
([`configs/convergence/rates_2d.yaml`](configs/convergence/rates_2d.yaml)):

```yaml
name: rates_2d
base:
  mesh: {dim: 2}
  initial_condition: {profile: sine}
  time: {method: ssprk104, cfl: 0.2, final_time: 0.5}
sweep:                                    # one study per combination
  discretization.reconstruction: [upwind, centered, weno3, weno5]
  form.degree: [0, 1, 2]
  form.orientation: [straight, twisted]
convergence:
  cells: [16, 32, 64, 128]                # or dt: [...] for fixed steps / temporal studies
  reference: auto                         # exact where known, else the finest level
  expected: {discretization.reconstruction: {upwind: 1, centered: 2, weno3: 3, weno5: 4}}
```

```bash
advect-runs converge configs/convergence/rates_2d.yaml -o runs/rates_2d -j 4 --advect build/advect
#   prints each study's errors and orders, writes convergence.h5 and convergence_{l1,l2,linf}.png,
#   and exits with 2 if a study falls short of its expected order
advect-runs plot runs/rates_2d -o rates.png                 # convergence plot
advect-runs plot runs/translate_1d --what sweep --x discretization.reconstruction \
    --y final.overshoot --hue initial_condition -o overshoot.png
advect-runs plot runs/translate_1d/<run> -o solution.png    # solution against exact
advect-runs plot runs/translate_1d/<run> --what diagnostics -o diagnostics.png
```

In Python: `advectiondec_tools.convergence` (`analyze`, `read_convergence`;
a `Study` has `h`, `dt`, `errors[norm]`, `orders(norm)`) and
`advectiondec_tools.plots` (`plot_solution`, `plot_diagnostics`,
`plot_sweep`, `plot_convergence`).

## Layout

| Path | Contents |
|---|---|
| `include/advectiondec/`, `src/` | The solver library |
| `apps/advect.cpp` | The `advect` executable |
| `tests/` | GoogleTest suite (run on 1 and 2 MPI ranks) and the example runs |
| `configs/examples/` | Example configs |
| `configs/sweeps/` | Example sweep files |
| `configs/convergence/` | Convergence studies: every reconstruction, degree and orientation in 1D, 2D, 3D |
| `python/` | `advectiondec_tools` and its tests |
| `docs/` | Sphinx documentation; `docs/convergence/` holds the study tables and plots |
| `plans/` | Planning documents: `plans/TODO.md` holds the milestones and what remains. Not part of the docs site |
| `AGENTS.md` | Guidance for coding agents |
