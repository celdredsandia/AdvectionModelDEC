# AGENTS.md

Guidance for coding agents working on AdvectionModelDEC. Read `README.md`
for what the project does and `plans/TODO.md` for the plan and what remains.

## Project at a glance

- Solves the advection equation ∂α/∂t + L_X α = 0 for straight and twisted
  k-forms α on structured grids in 1D, 2D and 3D, built on
  [DecLib++](https://github.com/celdredsandia/DecLib).
- **C++ solver, Python workflow.** The solver is a C++20 library
  `advectiondec` plus one executable, `advect`, that runs one simulation
  from one YAML config and writes its outputs. Everything that manages many
  runs is Python under `python/`: config validation, sweep generation, the
  batch runner, convergence analysis and plotting (matplotlib for 1D and 2D,
  pyvista for 3D). Python talks to the solver only through config files and
  output files. Do not add Python bindings to the solver, and do not
  move numerics into Python.
- `plans/TODO.md` holds the plan, grouped into milestones, with what marks each
  item done. Read it before starting work, and update it in the same pull
  request when you finish, start or discover an item. Any other planning
  document (design notes, milestone plans) also goes in `plans/`, never in
  `docs/`: the Sphinx site builds only `docs/`, so `plans/` stays out of it.

## Layout

| Path | What lives there |
|---|---|
| `include/advectiondec/` | Public headers: `config`, `fields` (velocities, profiles, exact solutions), `problem` (grid, spaces, right-hand side), `stepper`, `diagnostics`, `output`, `solver` |
| `src/` | Library implementation |
| `apps/advect.cpp` | The `advect` executable |
| `tests/` | GoogleTest suite; `CMakeLists.txt` also runs every `configs/examples/*.yaml` through `advect` |
| `python/` | Workflow package `advectiondec_tools` (`pyproject.toml`), with its pytest suite |
| `configs/examples/` | Example run configs, each run as a CTest test |
| `configs/sweeps/` | Example sweep files, generated and run by the pytest suite |
| `configs/convergence/` | Convergence studies (every reconstruction, degree, orientation, dimension) |
| `docs/` | Sphinx + Doxygen documentation (as in DecLib): user guide, configuration reference, C++ API; `docs/convergence/` holds study tables and plots |
| `plans/` | Planning documents (`TODO.md` and any design or milestone plans); not part of the docs site |
| `.github/workflows/ci.yml` | CI: PETSc cache, DecLib install, build, CTest, pytest |
| `.github/workflows/docs.yml` | Docs: strict Sphinx build on every PR, GitHub Pages from `main` |

## Build and test

Needs everything DecLib++ needs (C++20, CMake 3.24+, MPI, PETSc 3.22 or
later with Kokkos and real scalars), PETSc built with HDF5
(`--download-hdf5=1`), and DecLib++ itself, found with
`find_package(DecLib)`.

In a fresh Ubuntu 24.04 container (such as a cloud agent session), use
DecLib's setup script, which installs the system packages, a venv in
`/opt/venv` and the prebuilt PETSc + Kokkos + HDF5 + petsc4py in
`/opt/petsc`. Then build and install DecLib++:

```bash
git clone https://github.com/celdredsandia/DecLib.git
sudo DecLib/tools/cloud-setup.sh
export PKG_CONFIG_PATH=/opt/petsc/lib/pkgconfig
export Kokkos_DIR=/opt/petsc/lib/cmake/Kokkos
cmake -S DecLib -B DecLib/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DDECLIB_BUILD_TESTS=OFF -DDECLIB_BUILD_EXAMPLES=OFF
cmake --build DecLib/build -j
cmake --install DecLib/build --prefix /opt/declib
```

Then build this project against it with
`-DCMAKE_PREFIX_PATH=/opt/declib` (or `-DDecLib_DIR=<DecLib build dir>`
to use a DecLib build tree directly). The DecLib package configuration finds
PETSc, Kokkos and MPI where DecLib found them.

Also install yaml-cpp (`sudo apt-get install libyaml-cpp-dev`), then:

```bash
export PKG_CONFIG_PATH=/opt/petsc/lib/pkgconfig
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
      -DCMAKE_PREFIX_PATH=/opt/declib -DADVECTIONDEC_MPIEXEC_PREFLAGS=--oversubscribe
cmake --build build -j
ctest --test-dir build --output-on-failure        # C++ on 1 and 2 ranks + example runs
pip install -e "python[test]"
export PYTHONPATH=/path/to/DecLib/python   # declib.post, which advectiondec_tools uses
ADVECTIONDEC_ADVECT=build/advect ADVECTIONDEC_EXAMPLE_RUNS=build/tests/runs python -m pytest python/tests
```

- `ADVECTIONDEC_ADVECT` lets the pytest suite compare the schema with
  `advect --check` and run the example sweep; `ADVECTIONDEC_EXAMPLE_RUNS`
  lets it read the example runs `ctest` wrote. Without them those tests skip.
- Run one C++ test: `./build/tests/advectiondec_tests --gtest_filter='Solver.*'`.
  Convergence tests print their rates (`rate ...` lines).
- Set `OMP_NUM_THREADS=1` when running several MPI ranks on a small machine.
  As root, OpenMPI also needs `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`.
- Before pushing, the C++ tests and the pytest suite must both pass.

## Design rules

- **Lie derivative.** Use DecLib's composed Cartan form d i_X + i_X d:
  `declib::LieDerivative` (a `NonlinearOperator`, every reconstruction,
  with `jacobian` for implicit solves), or `declib::lie_derivative` where a
  linear operator is wanted (centered and upwind only). Do not write a
  separate Lie derivative.
- **Velocity representations.** Exactly two: a twisted (n−1)-form (flux) and
  a straight tangent-bundle 0-form (components). Build both with DecLib's
  `FormSpace::from_vector_field` (`FieldKind::NMinusOneForm` and
  `FieldKind::Components`).
- **Time stepping is our own.** Explicit RK in Shu–Osher form
  (demonstrated with the SSPRK families) and implicit methods (implicit
  midpoint, Crank–Nicolson, SDIRK) share one stepper interface. Do not use
  PETSc `TS`. Implicit stages are solved with a PETSc `SNES` (options
  prefix `time_`) by DecLib's `NonlinearSolver` on a `NonlinearProblem`,
  with the Jacobians that `RightHandSide::jacobian()` returns as DecLib
  operators.
- **Missing operator features belong in DecLib.** If the solver needs a new
  operator, scheme or fix in DecLib, raise or make it there, not with a
  local workaround here.
- **Configs.** The Python side (`advectiondec_tools/config.py`) defines
  the YAML schema and validates configs before a run. The C++ reader
  (`src/config.cpp`, yaml-cpp) mirrors it and rejects unknown keys. A change
  to the schema (a key, a default, a check, a field or profile parameter,
  a time method) updates both sides, `to_yaml`/`to_dict`, and the example
  configs together; `python/tests/test_config.py` compares the two readers
  through `advect --check` and fails if they resolve or reject a config
  differently. Add a config that exercises a new key to its lists.
- **Outputs.** One directory per run: the resolved config (YAML) and
  `run.h5`, a DecLib `CheckpointFile` holding the mesh, the forms (as time
  series) and the diagnostics (`/diagnostics`). Write fields only through
  `CheckpointFile`, not raw `PetscViewerHDF5` or CSV, so C++ can reload
  them on any number of ranks. Summaries and convergence tables are HDF5
  too.
- **Post-processing and plotting come from DecLib's `declib.post`.**
  `advectiondec_tools` loads forms and meshes with it and plots with its
  `plot_*` and `animate`; do not write our own readers, norms, proxies or
  field plots. What is specific to this project (the `/diagnostics` group,
  sweep summaries, convergence tables, diagnostics plots) lives here. A
  generic post-processing feature that is missing belongs in DecLib.
- **Convergence and plots.** Studies are sweeps with a `convergence` block
  (`advectiondec_tools/convergence.py`); errors come from the C++
  diagnostics, or from `declib.post` (`restrict`, `difference`, `norms`)
  against the finest level where the exact solution is unknown. Plots in
  `plots.py` compose `declib.post`'s field plots and draw our diagnostics,
  sweeps and studies; series take the fixed palette `plots.SERIES` in
  order. Observed orders are checked by `python/tests/test_convergence.py`;
  a change that lowers one is a regression, not a tolerance to loosen.
- **Diagnostics.** Errors against exact solutions (L1, L2, L∞; per fiber
  component too for bundles), mass and
  energy, and for scalars (0-forms) and densities (n-forms) the min, max,
  undershoot and overshoot (per component for trivial bundles). They are computed in C++ and written to the
  time series, not recomputed in Python.
- **Bundle-valued forms** (`form.bundle`: trivial, tangent, cotangent) go
  through the same `declib::LieDerivative`, which adds the velocity-gradient
  term for tangent and cotangent fibers (global Cartesian frame). Exact
  solutions pull each fiber component back and apply the fiber map
  (identity, J⁻¹, Jᵀ) in `InitialCondition::exact`. On periodic grids,
  velocities used with tangent or cotangent fibers must be periodic and
  smooth (`solid_body` is rejected for them there; use `vortex`); on open
  grids the velocity gradient is one-sided at the boundary.
- **Open boundaries** (`mesh.boundary: open`) use DecLib's exterior values
  (`Form::set_exterior_values`) as inflow data: the right-hand side sets
  them at each stage's time from the exact solution (or zero) on a copy of
  the stage value, and the velocity form carries its own. The mapping
  defaults to the primal-hosted one on open grids; dual-hosted forms are
  closed by DecLib's boundary fluxes on their cut cells and need zero
  exterior values (not none) for `zero` data. Skew and `exact` data for
  flows without a known flow map are rejected by both readers. What is
  missing for the rest belongs in DecLib.

## Conventions

- Follow DecLib's C++ conventions: PETSc calls checked, type errors thrown
  when objects are built rather than when they are applied,
  `std::shared_ptr<const T>` from factories, 4-space indent, braces on the
  next line for functions, `snake_case` functions, `PascalCase` types,
  comments only where the reason is not obvious. Its `AGENTS.md` has the
  details and the PETSc version pitfalls.
- Code must build against PETSc 3.22 and the latest release.
- Python: type hints, NumPy-style docstrings, no global state. The workflow
  package must import and run without DecLib, since it only touches files.
- Describe what the code does now in the README, docs and comments. Plans
  and remaining work belong in `plans/TODO.md`. A change to what users configure
  or see updates its page under `docs/user-guide/` (a new config key also
  goes in `docs/user-guide/configuration.rst`) in the same pull request.
- Every declaration in `include/` gets a Doxygen comment; the docs build
  (`make -C docs strict`, needs `doxygen` and `docs/requirements.txt`)
  treats warnings as errors.

## Tests

- Every change comes with tests. Prefer checking a property (design order
  of convergence, conservation of mass or energy to round-off, agreement of
  the two velocity representations, absence of overshoot for limited
  schemes) over comparing numbers.
- C++ tests must be correct on several MPI ranks; use grids with at least 4
  cells per axis.
- Loop tests over dimensions, form degrees, both orientations, both grid
  mappings and both velocity representations where that makes sense.
- Never weaken, skip or delete a test to make CI pass.

## Git

- Work on a feature branch and open a pull request against `main`.
- Keep commits focused, with a message that says what changed and why.
