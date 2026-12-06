Convergence studies
===================

Study files
-----------

A study file is a sweep file with a ``convergence`` block: each
combination of the sweep is one study, run on a sequence of grids
(``configs/convergence/rates_2d.yaml``):

.. code-block:: yaml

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
     tolerance: 0.25

``cells``, ``dt``
   The levels: a cell count for every axis, or one list per level. Without
   ``dt`` the levels run at the config's CFL number, so space and time are
   refined together; a small fixed ``dt`` (one per level, or one for all)
   makes the study spatial only; one ``cells`` entry with several ``dt``
   makes it temporal (orders against :math:`\Delta t`).
``reference``
   ``exact`` measures errors against the exact solution (the C++
   diagnostics), ``finest`` against the finest level (with
   ``declib.post``'s restriction, for primal-hosted forms), and ``auto``
   uses the exact solution where it is known.
``expected``, ``tolerance``
   The order each study should reach: a number, or a map from a swept key
   to an order per label (the first key that matches wins). A study passes
   if its L2 order between the two finest levels is at least the expected
   order less the tolerance.

Running a study
---------------

.. code-block:: bash

   advect-runs converge configs/convergence/rates_2d.yaml -o runs/rates_2d -j 4 --advect build/advect
   advect-runs converge configs/convergence/rates_2d.yaml -o runs/rates_2d --no-run   # analyze again
   advect-runs plot runs/rates_2d --norm linf -o rates_linf.png

``converge`` writes the runs, runs what is not complete, prints each
study's errors and observed orders, writes ``convergence.h5`` and the plots
``convergence_{l1,l2,linf}.png``, and exits with status 2 if a study falls
short of its expected order.

The studies
-----------

``configs/convergence/`` holds the studies; their tables and L2 plots are
in ``docs/convergence/``. Each uses a constant diagonal velocity and
SSPRK(10,4) at fixed CFL unless noted.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Study
     - Observed L2 orders between the two finest levels
   * - ``rates_1d.yaml``, ``rates_2d.yaml``, ``rates_3d.yaml``
     - Every reconstruction, degree and orientation, up to 128 cells in 1D
       and 2D and 64 in 3D: upwind 0.89 to 0.95, centered 2.00, WENO3 2.86
       to 2.99, WENO5 4.0 to 4.5.
   * - ``bundles_2d.yaml``
     - Trivial, tangent and cotangent 0-, 1- and 2-forms: the orders of
       their scalar components.
   * - ``bundles_vortex_2d.yaml``
     - Tangent and cotangent forms in the non-affine part of a vortex, up
       to 256²: second order.
   * - ``inflow_2d.yaml``
     - Translation across an open box: the periodic orders, except WENO5
       3.5 for 1- and 2-forms (see :doc:`open-boundaries`).
   * - ``inflow_rotation_2d.yaml``
     - Solid-body rotation, open against periodic box (SSPRK(3,3)).
   * - ``inflow_dual_2d.yaml``
     - Translation across an open box of forms hosted on the dual complex:
       centered 2.0, WENO3 3.0 and WENO5 3.8 for 0-forms; WENO3 2.6 to
       2.8 and WENO5 2.2 to 2.5 for 1- and 2-forms (first-order cut cells).
   * - ``bundles_open_2d.yaml``
     - Solid-body rotation of trivial, tangent and cotangent forms on an
       open box, up to 256² with fourth-order velocity interpolation: the
       scalar orders (WENO5 3 for 1- and 2-forms).
   * - ``skew_open_2d.yaml``
     - The skew form of a scalar on an open box, translated and rotated,
       SAT and strong inflow (implicit midpoint): 1.99 to 2.00.
   * - ``density_2d.yaml``
     - Density-weighted velocities (``velocity.density``) for 0-, 1- and
       2-forms on a periodic and an open box, up to 256²: upwind 0.98,
       every other reconstruction 2.0 (WENO5 1.94 to 2.00 on the open box,
       centered 1-forms 1.77), since F/rho_bar is a second-order velocity.
   * - ``density4_2d.yaml``
     - The fourth-order face density (``density_order: 4``, fourth-order
       velocity interpolation) for twisted 0-, 1- and 2-forms on a periodic
       and an open box, up to 128²: centered 2.00, WENO5 4.07 to 4.08 on the
       periodic box and 4.02 for 0-forms on the open box; 1- and 2-forms on
       the open box 3.3, as without a density (the outflow closure).
   * - ``advected_density_2d.yaml``
     - The advected density (``density: {profile: advected}``) on a periodic
       and an open box, up to 128²: WENO5 2.0 with the second-order face
       density and 4.01 (open box 3.25) with the fourth-order one; centered
       2.0 with the fourth-order one, and only the time error (order 4)
       with the second-order one, which reproduces dF exactly.
   * - ``schemes_vortex_2d.yaml``
     - A covector-valued density in the non-affine part of a vortex, both
       fiber terms (``discretization.fiber_term``) and all three upwind
       switches (width 0.05), up to 256²: upwind 0.76, centered 1.97 to
       1.98, WENO3 1.85 to 1.88, WENO5 2.06 to 2.12. The smooth switches
       change the errors by under 1%.
   * - ``adjoint_open_2d.yaml``
     - A covector-valued density rotating through an open box with both
       fiber terms, up to 256²: upwind 0.84 to 0.85, centered 2.00 for
       both; WENO5 4.78 with the velocity-gradient term (exact for a
       rotation) and 2.00 with the adjoint term.

.. figure:: ../convergence/rates_2d_l2.png
   :alt: L2 error against cell size in 2D for every reconstruction, degree and
         orientation, with reference slopes of orders 1 to 4.

   L2 errors of ``rates_2d.yaml``.

The orders are also checked by the test suite (see
:doc:`../developer/testing`), so a change that lowers one fails the tests.
