Architecture
============

C++ solver, command-line workflow
---------------------------------

The solver is a C++20 library, ``advectiondec``, built with CMake against
an installed DecLib++ (``find_package(DecLib)``, with its PETSc, Kokkos and
MPI), plus one executable, ``advect``, that runs one simulation from one
YAML config and writes one run directory. Everything that manages many
runs (config validation, sweeps, the batch runner, convergence analysis
and plots) is the ``advect-runs`` tool under ``python/``, which talks to
the solver only through config files and run directories. The numerics
stay in C++.

Layout
------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Path
     - Contents
   * - ``include/advectiondec/``, ``src/``
     - The solver library
   * - ``apps/advect.cpp``
     - The ``advect`` executable
   * - ``tests/``
     - GoogleTest suite (run on 1 and 2 MPI ranks) and the example runs
   * - ``configs/examples/``
     - Example configs, each run as a CTest test
   * - ``configs/sweeps/``
     - Example sweep files
   * - ``configs/convergence/``
     - Convergence studies
   * - ``python/``
     - ``advect-runs`` and its tests
   * - ``docs/``
     - This documentation; ``docs/convergence/`` holds the study tables and plots
   * - ``plans/``
     - Planning documents; ``plans/TODO.md`` holds the plan, by milestone, and what remains. Not built into this site
   * - ``AGENTS.md``
     - Guidance for coding agents

One run
-------

:cpp:func:`advectiondec::run` goes through these steps:

#. :cpp:func:`advectiondec::load_config` reads and validates the YAML into
   a :cpp:struct:`advectiondec::Config`.
#. :cpp:func:`advectiondec::make_problem` builds the
   :cpp:struct:`advectiondec::Problem`: the ``DMStag`` grid (ghosted on open
   axes, with the scheme's stencil width plus one), the
   ``declib::DiscreteManifold`` with its grid mapping, the space of the
   advected form, the velocity space, the ``declib::ExtrusionScheme``, the
   analytic velocity and the initial condition.
#. :cpp:class:`advectiondec::AdvectionRHS` wraps
   :math:`F(\alpha, t) = -L_{X(t)} \alpha` with DecLib's
   ``LieDerivative`` (or the skew split operator), refreshing the velocity
   form when the field is time-dependent and setting the inflow data of
   each stage on open grids.
#. :cpp:func:`advectiondec::make_stepper` builds the integrator; implicit
   ones solve their stages with DecLib's ``NonlinearSolver`` on a
   ``NonlinearProblem``.
#. :cpp:class:`advectiondec::Diagnostics` computes each row, and
   :cpp:class:`advectiondec::RunWriter` appends rows and snapshots to
   ``run.h5`` and marks the run complete.

Design rules
------------

* **Lie derivative.** Use DecLib's composed Cartan form
  :math:`\dd\, i_X + i_X \dd`: ``declib::LieDerivative`` (every
  reconstruction, with a Jacobian for implicit solves). Do not write a
  separate Lie derivative.
* **Velocity representations.** Exactly two, a twisted :math:`(n-1)`-form
  and a straight vector-valued 0-form, both built with DecLib's
  ``FormSpace::from_vector_field``.
* **Time stepping is our own.** Explicit methods in Shu–Osher form and
  diagonally implicit methods share one interface; no PETSc ``TS``.
* **Missing operator features belong in DecLib.** A new operator, scheme or
  fix the solver needs is made in DecLib, not worked around here.
* **Configs.** The two readers (C++ and ``advect-runs``) define the same
  schema; a change to it updates both, their YAML writers and the examples
  together, and a test compares them through ``advect --check``.
* **Output** goes only through DecLib's ``CheckpointFile``; summaries and
  convergence tables are HDF5 too. No CSV.
* **Post-processing and plotting** use DecLib's ``declib.post``; only what
  is specific to this project (diagnostics, sweep summaries, convergence
  tables) lives here.
