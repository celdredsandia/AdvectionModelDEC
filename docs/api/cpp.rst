C++ API
=======

The C++ reference is generated from the Doxygen comments in the headers
under ``include/advectiondec``. Doxygen writes XML, Breathe turns it into
Sphinx objects, and Exhale lays them out as one page per class, function,
file and namespace.

The headers, in the order a run uses them:

``config.hpp``
   :cpp:struct:`advectiondec::Config` and its YAML reader.
``fields.hpp``
   Velocity fields, profiles, initial conditions and exact solutions.
``problem.hpp``
   :cpp:struct:`advectiondec::Problem` (grid, spaces, velocity, inflow
   data) and the right-hand side :cpp:class:`advectiondec::AdvectionRHS`.
``stepper.hpp``
   The time integrators.
``diagnostics.hpp``
   Errors, invariants and bounds.
``output.hpp``
   The run directory.
``solver.hpp``
   :cpp:func:`advectiondec::run`, one simulation from a config.

.. toctree::
   :maxdepth: 2

   cpp/library_root
