Open boundaries
===============

``mesh.boundary`` makes axes open, one name for every axis or one per axis:

.. code-block:: yaml

   mesh: {dim: 2, cells: 64, boundary: open}   # or [open, periodic]
   inflow: {data: exact}                       # or zero

On an open axis the form leaves freely through the outflow faces and enters
through the inflow faces with *inflow data*.

Inflow data
-----------

The data are DecLib's *exterior values*: the de Rham projection of a
continuous form onto the ghost-layer cells beyond each non-periodic
boundary (and the outer halves of dual cells cut by it), stored beside the
form and zero unless set. ``inflow.data`` chooses them:

``exact``
   The exact solution, set at the time of every Runge–Kutta stage, so
   time-dependent data enter every stage. It needs a velocity whose flow
   map is known at all times: ``constant``, ``solid_body`` or ``vortex``.
``zero``
   Nothing enters.

The interior product reads exterior densities only on the upwind side of a
face. At outflow faces it reconstructs from inside the box: WENO5 with its
renormalized inner substencils (third order at the last face), WENO3 by
one-sided linear extrapolation, upwind from the inner cell, and centered
averages as everywhere else. The velocity interpolation reads the
velocity's own exterior values on both sides, and DecLib's
``LieDerivative`` derives those of :math:`\dd\alpha` from :math:`\alpha`'s,
so both Cartan terms get inflow data. Applying :math:`L_X` is then affine
in :math:`\alpha`; implicit methods use its linear part as the Jacobian.

The grid gets one ghost layer more than the scheme's stencil (at least
three for forms hosted on the dual complex).

Forms on either complex
-----------------------

On open grids the mapping defaults to the one that hosts the form on the
primal complex (``twisted_on_primal`` for twisted forms, and
``straight_on_primal`` for straight ones), where every cell is whole. The
other mapping hosts the form on the dual complex, whose boundary cells are
cut in half by the boundary. DecLib closes them with boundary fluxes: on
inflow faces from the inflow data, on outflow faces extrapolated from the
faces inside, and :math:`\dd\alpha` reads the trace of :math:`\alpha` from
the data. ``zero`` data are then set as zero exterior values, since the
closure reads them. The cut cells are first order locally for 1- and
2-forms, so WENO3 and WENO5 lose some of their order there (see below);
0-forms have no cut cells.

Tangent and cotangent fibers work on open grids: DecLib's velocity gradient
uses one-sided stencils at the boundary, exact for affine velocities, so
``solid_body`` rotation, refused for them on periodic grids (its gradient
jumps at the wrap), is allowed on open ones. They converge at the orders of
their scalar components (see :doc:`bundles`).

The skew form
-------------

On open grids the skew form (``lie_form: skew``) works for 0-forms hosted
on the primal complex, scalar or trivial bundle. DecLib's
``SkewLieDerivative`` extrapolates the form linearly beyond the boundary
inside the centered :math:`L_X`, which makes it satisfy summation by parts:
:math:`M L + L^T M = B` with :math:`B` diagonal on the boundary vertices,
:math:`X \cdot n` times the vertex's dual face. The boundary rows are
one-sided differences, first order locally and second order globally.
``inflow.skew`` picks how the inflow data :math:`g` enter:

``sat`` (the default)
   A penalty,
   :math:`\tfrac12 M^{-1}\big(B_\text{out}\alpha + B_\text{in}(2g - \alpha)\big)`.
   The energy :math:`\tfrac12\|\alpha\|_2^2` then changes by the outflow
   loss, the energy the data bring in, and a dissipative penalty
   :math:`\tfrac12 (\alpha - g)^T B_\text{in} (\alpha - g) \le 0`;
   with ``implicit_midpoint`` each step changes it by exactly
   :math:`\Delta t` times these boundary terms at the midpoint (to about
   :math:`10^{-14}` relative in the tests).
``strong``
   The inflow vertices are set to the data at every stage (identity rows
   in the implicit solves), and the rest evolve with the outflow term only.

The diagnostics column ``boundary_flux`` holds the boundary terms of the
energy rate (for ``strong``, the outflow loss and the data's inflow).
Both versions converge at second order for translation and solid-body
rotation (tests, and ``configs/convergence/skew_open_2d.yaml``). 1- and
2-forms are refused: for cells that extend along a boundary axis the
extrapolation along it is constant, zeroth order locally, and a linear one
makes :math:`B` indefinite.

Scope
-----

* The skew form needs 0-forms hosted on the primal complex.
* ``exact`` data are rejected for ``deformation`` and ``compressible``;
  use ``zero``.
* Mass and energy change by what crosses the boundary.

Measured orders
---------------

A sine profile translated obliquely across an open box
(``configs/convergence/inflow_2d.yaml``, SSPRK(10,4) at CFL 0.2, up to
128²) converges at the periodic orders: upwind 0.92 to 0.94, centered 2.00
to 2.01, WENO3 2.92 to 2.99, and WENO5 4.92 for 0-forms. For 1- and
2-forms WENO5 reaches 3.51 to 3.53 in L2 and 3.01 in L∞: at the last
outflow face only its third-order substencil fits inside the box, which
leaves an :math:`O(h^3)` error in one strip of cells, and so an L2 order of
3.5.

.. figure:: ../convergence/rates_inflow_2d_l2.png
   :alt: L2 error against cell size for the open-box translation study, one panel per
         reconstruction, every degree and orientation, with reference slopes.

   L2 errors of the open-box translation study.

The same translation with the form hosted on the dual complex
(``configs/convergence/inflow_dual_2d.yaml``, straight forms with
``twisted_on_primal``) gives upwind 0.91, centered 2.01 to 2.05 for every
degree, and for 0-forms WENO3 2.99 and WENO5 3.76 (the trace of
:math:`\alpha` at the boundary is extrapolated at third order). For 1- and
2-forms the cut boundary cells are first order locally, in one strip of
cells: WENO3 measures 2.62 to 2.82 and WENO5 2.18 to 2.53.

.. figure:: ../convergence/rates_inflow_dual_2d_l2.png
   :alt: L2 error against cell size for the open-box translation of dual-hosted forms, one
         panel per degree, every reconstruction, with reference slopes.

   L2 errors of the open-box translation of dual-hosted forms.

One revolution of ``solid_body`` rotation of a Gaussian density whose
tails cross the box edges (``configs/convergence/inflow_rotation_2d.yaml``,
up to 192²) converges on the open box (centered 1.86, WENO3 1.82, WENO5
4.53), while on a periodic box, where the rotation field's gradient jumps
at the boundary, the errors stall (centered 1.21, WENO3 1.15, WENO5 0.43).

.. figure:: ../convergence/rates_inflow_rotation_2d_l2.png
   :alt: L2 error against cell size for solid-body rotation on an open and on a periodic
         box, for the centered, WENO3 and WENO5 reconstructions.

   Solid-body rotation on an open box (with inflow data) and on a periodic box.
