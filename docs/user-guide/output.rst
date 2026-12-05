Run output
==========

The run directory
-----------------

A run writes one directory (``output.directory``, or ``advect --output``):

``config.yaml``
   The config with every default filled in; ``advect`` reads it back to the
   same run.
``run.h5``
   A DecLib ``CheckpointFile`` holding

   * the mesh ``mesh``;
   * the time series ``solution`` (every snapshot), ``exact`` (the
     snapshots at which the exact solution is known, if
     ``output.write_exact``) and ``velocity`` (saved once for a steady
     field, at every snapshot otherwise);
   * the group ``/diagnostics``, with one dataset per column, each of shape
     (rows, 1), NaN where a value is unknown:

     ``step``, ``time``, ``dt``, ``l1_error``, ``l2_error``,
     ``linf_error``, ``l2_norm``, ``mass``, ``min``, ``max``,
     ``undershoot``, ``overshoot``, ``boundary_flux`` (for the skew form
     on open grids: the boundary terms of the energy rate, see
     :doc:`open-boundaries`); for a bundle of rank :math:`r > 1` also
     ``l1_error_fiber<c>``, ``l2_error_fiber<c>`` and
     ``linf_error_fiber<c>`` for :math:`c = 0, \dots, r-1`.

   Once the run has finished, ``/diagnostics`` carries the attributes
   ``steps``, ``ranks``, ``wall_time`` (seconds from the start of the run
   to its last step), ``nonlinear_iterations`` and ``linear_iterations``
   (of the implicit stage solves), and last ``complete`` (1): a file
   without it is from a run that did not finish.
``run.xdmf`` (2D and 3D)
   An XDMF description of ``run.h5`` for ParaView and VisIt, showing
   0-forms and :math:`n`-forms.
``advect.log``
   The output of a run launched by ``advect-runs``.

The files do not depend on the number of MPI ranks. All output goes
through ``CheckpointFile``; there is no CSV.

Reading a run
-------------

In C++, on any number of ranks:

.. code-block:: cpp

   auto file = declib::CheckpointFile::open(PETSC_COMM_WORLD, "runs/rot/run.h5", declib::FileMode::Read);
   auto M = file->load_manifold("mesh");
   declib::Form alpha = file->load(M->space(2, declib::Orientation::Twisted), "solution");  // last step

DecLib's ``declib.post`` reads the same files without PETSc, for norms,
restriction to coarser grids, point values of :math:`k`-forms and plots.

Plots
-----

.. code-block:: bash

   advect-runs plot runs/rot -o solution.png                     # solution against exact
   advect-runs plot runs/rot --time 0.5 -o half.png              # another snapshot
   advect-runs plot runs/rot --what diagnostics -o diagnostics.png
   advect-runs plot runs/rot --what animate -o rotate.gif

The solution plot overlays the exact solution in 1D and shows it side by
side with the difference in 2D and 3D (matplotlib in 1D and 2D, pyvista in
3D), using ``declib.post``'s field plots; bundle-valued forms get one row
of panels per fiber component. The diagnostics plot shows the errors, the
energy and mass drift, and the undershoot and overshoot over time.
