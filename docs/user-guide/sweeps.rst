Sweeps and batch runs
=====================

Sweep files
-----------

A sweep file varies dotted keys of a base config
(``configs/sweeps/translate_1d.yaml``):

.. code-block:: yaml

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

The runs are the Cartesian product of the ``sweep`` entries (a ``zip``
block counts as one entry whose lists advance together), less the
combinations that match an ``exclude`` entry. Each run is named after its
options, for example
``reconstruction-weno5__initial_condition-box__method-sdirk3``.

The ``advect-runs`` command
---------------------------

.. code-block:: bash

   advect-runs sweep configs/sweeps/translate_1d.yaml -o runs/translate_1d   # 33 run configs
   advect-runs run runs/translate_1d -j 4 --advect build/advect              # then writes summary.h5
   advect-runs summary runs/translate_1d --no-write                          # print the table
   advect-runs run runs/translate_1d --ranks 2 --mpiexec "mpiexec --oversubscribe" -- -time_snes_monitor
   advect-runs check my_config.yaml --advect build/advect                    # both config readers

``sweep``
   Validates every config, then writes ``<dir>/<run>/input.yaml`` for each
   run and the manifest ``<dir>/sweep.yaml``. ``--force`` replaces inputs
   whose config changed.
``run``
   Takes sweep directories, run directories or config files; runs ``-j``
   at a time, each under ``mpiexec`` with its own rank count
   (``run.ranks``, or ``--ranks``) and PETSc options; logs each run to
   ``<run>/advect.log``; keeps going past failures; and skips runs whose
   ``run.h5`` is marked complete by a run of the same config (``--force``
   reruns them). Arguments after ``--`` go to every ``advect``. It then
   writes the summary of each sweep directory.
``summary``
   Writes ``summary.h5``: the swept options and the first and last
   diagnostics of every run, with its status, steps and wall time, and
   prints it as a table.
``check``
   Validates configs, and with ``--advect`` checks that ``advect --check``
   resolves them the same way.
``converge``, ``plot``
   See :doc:`convergence` and :doc:`output`.

The ``advect`` executable is ``--advect``, else ``$ADVECT``, else ``advect``
on ``PATH``.

Comparing runs
--------------

.. code-block:: bash

   advect-runs plot runs/translate_1d --what sweep --x discretization.reconstruction \
       --y final.overshoot --hue initial_condition -o overshoot.png

plots a summary column against a swept key, one line per value of
``--hue``.
