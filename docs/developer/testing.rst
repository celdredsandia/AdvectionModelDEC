Testing
=======

Running the tests
-----------------

.. code-block:: bash

   ctest --test-dir build --output-on-failure        # C++ on 1 and 2 ranks + example runs
   ./build/tests/advectiondec_tests --gtest_filter='Solver.*'   # one group; prints "rate ..." lines

   pip install -e "python[test]"
   export PYTHONPATH=/path/to/DecLib/python
   ADVECTIONDEC_ADVECT=build/advect ADVECTIONDEC_EXAMPLE_RUNS=build/tests/runs \
       python -m pytest python/tests

``ADVECTIONDEC_ADVECT`` lets the ``advect-runs`` tests compare the two
config readers through ``advect --check``, run the example sweep and run
the convergence regression tests; ``ADVECTIONDEC_EXAMPLE_RUNS`` lets them
read the example runs that CTest wrote and check the solver's diagnostics
against ``declib.post``'s norms. Without them those tests skip.

On a small machine set ``OMP_NUM_THREADS=1``, and configure with
``-DADVECTIONDEC_MPIEXEC_PREFLAGS=--oversubscribe`` to run the 2-rank tests.

What the tests check
--------------------

``tests/`` (GoogleTest)
   ``test_config``: parsing, defaults and errors. ``test_fields``: the
   velocity fields, profiles and exact solutions. ``test_stepper``: every
   method's order, stage times and SSP coefficient. ``test_time``: orders
   in time on the advection problem, implicit steps beyond the explicit
   limit, the CFL step, and the skew form's energy conservation.
   ``test_solver``: orders of convergence for every reconstruction,
   degree, orientation, mapping and velocity representation in 1D, 2D and
   3D; mass conservation of densities; monotonicity of upwind; bundles;
   open boxes with inflow data. ``test_output``: the run file reloads
   through ``CheckpointFile``.
``python/tests`` (pytest)
   The config schema and its agreement with ``advect --check``, sweeps,
   the batch runner, summaries, plots, and observed orders of the
   convergence studies with ``advect``.

The example configs each run as a CTest test on 2 ranks.

Writing tests
-------------

* Every change comes with tests. Prefer checking a property (design order
  of convergence, conservation of mass or energy to round-off, agreement
  of the two velocity representations, absence of overshoot for limited
  schemes) over comparing numbers.
* C++ tests must be correct on several MPI ranks; use grids with at least
  4 cells per axis.
* Loop over dimensions, degrees, both orientations, both grid mappings and
  both velocity representations where that makes sense.
* Observed orders are regression tests: a change that lowers one is a
  regression, not a tolerance to loosen. Never weaken, skip or delete a
  test to make CI pass.
