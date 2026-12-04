Quickstart
==========

One run
-------

A config describes one simulation. This one carries a twisted 2-form (a
density) once around by solid-body rotation
(``configs/examples/rotate_density_2d.yaml``):

.. literalinclude:: ../../configs/examples/rotate_density_2d.yaml
   :language: yaml

Run it, serially or on several ranks:

.. code-block:: bash

   ./build/advect configs/examples/rotate_density_2d.yaml
   mpiexec -n 4 ./build/advect configs/examples/rotate_density_2d.yaml --output runs/rot

``advect`` prints the number of steps and the final L2 error, and writes a
run directory (``output.directory``, or ``--output``) holding the resolved
``config.yaml``, ``run.h5`` and, in 2D and 3D, ``run.xdmf`` for ParaView and
VisIt (see :doc:`../user-guide/output`).

``advect --check config.yaml`` validates a config and prints it with every
default filled in, without running it. Unknown keys and parameters are
errors.

PETSc options can follow the config path, for example
``-time_snes_monitor -time_pc_type hypre`` for an implicit method, or go in
the config's ``run.petsc_options`` (the command line wins).

Looking at the result
---------------------

.. code-block:: bash

   advect-runs plot runs/rot -o solution.png                    # solution against exact
   advect-runs plot runs/rot --what diagnostics -o diagnostics.png
   advect-runs plot runs/rot --what animate -o rotate.gif

and in C++, on any number of ranks:

.. code-block:: cpp

   auto file = declib::CheckpointFile::open(PETSC_COMM_WORLD, "runs/rot/run.h5", declib::FileMode::Read);
   auto M = file->load_manifold("mesh");
   declib::Form alpha = file->load(M->space(2, declib::Orientation::Twisted), "solution");  // last step

A convergence study
-------------------

A study is a config (or a sweep of configs) run on a sequence of grids:

.. code-block:: bash

   advect-runs converge configs/convergence/rates_1d.yaml -o runs/rates_1d -j 4 --advect build/advect

prints every study's errors and observed orders, writes
``convergence.h5`` and log–log plots, and exits with status 2 if a study
falls short of its expected order (see :doc:`../user-guide/convergence`).

From the solver library
-----------------------

``advect`` is a thin driver over the library:

.. code-block:: cpp

   #include "advectiondec/config.hpp"
   #include "advectiondec/solver.hpp"

   advectiondec::Config c = advectiondec::load_config("configs/examples/translate_1d.yaml");
   c.mesh.cells = {64};
   const advectiondec::RunResult r = advectiondec::run(c, PETSC_COMM_WORLD, /*write_output=*/false);
   // r.steps, r.dt, r.last.l2_error, r.last.mass, ...

:cpp:func:`advectiondec::run` validates nothing beyond what the reader did,
so change a parsed config only in ways that keep it valid, or build it from
YAML text with :cpp:func:`advectiondec::parse_config`.
