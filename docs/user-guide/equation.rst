The advection problem
=====================

The equation
------------

AdvectionModelDEC solves

.. math::

   \partial_t \alpha + L_X \alpha = 0, \qquad \alpha(0) = \alpha_0,

for a :math:`k`-form :math:`\alpha` on a box in :math:`n = 1, 2, 3`
dimensions, :math:`0 \le k \le n`, advected by a velocity field
:math:`X(x, t)`. The degree sets what is transported: a 0-form is a scalar
carried along the flow, an :math:`n`-form a density whose mass is conserved,
and the forms in between are line and surface quantities that the flow
stretches and turns.

Forms are *straight* or *twisted* (``form.orientation``). A twisted form
changes sign with the orientation of space; densities are naturally twisted
:math:`n`-forms, and the flux of a velocity is a twisted :math:`(n-1)`-form.

The discrete forms
------------------

The grid is a uniform ``DMStag`` grid from DecLib, and a discrete
:math:`k`-form is a cochain: one value per :math:`k`-cell, the integral of
the form over that cell. DecLib places each form on the primal or the dual
complex according to the *grid mapping* (``mesh.mapping``):

``straight_on_primal``
   Straight forms live on the primal cells (vertices, edges, faces,
   volumes), twisted forms on the dual cells.
``twisted_on_primal``
   Twisted forms live on the primal cells, straight forms on the dual cells.

Both mappings work for every degree and orientation, on periodic and open
grids. On open grids the default mapping hosts the form on the primal
complex; on the dual complex the boundary cells are cut in half (see
:doc:`open-boundaries`).

The Lie derivative
------------------

:math:`L_X` is Cartan's formula,

.. math::

   L_X \alpha = \dd\, (i_X \alpha) + i_X (\dd \alpha),

with DecLib's exterior derivative :math:`\dd` (exact on cochains) and its
*extrusion interior product* :math:`i_X` (``declib::LieDerivative``). For
:math:`k = 0` only :math:`i_X \dd \alpha` remains, and for :math:`k = n`
only :math:`\dd\, i_X \alpha`, which makes the scheme exactly conservative
for densities. The interior product sweeps each target cell along
:math:`X` and needs the densities of :math:`\alpha` on the cells beside it;
how those densities are reconstructed sets the scheme (see
:doc:`discretization`).

The velocity has one of two representations (``velocity.representation``):

``flux``
   A twisted :math:`(n-1)`-form, the flux :math:`i_X \mathrm{vol}` through
   each face.
``vector``
   A straight vector-valued 0-form: the components :math:`X^b` at the
   vertices.

Both are built from the analytic field with DecLib's
``FormSpace::from_vector_field``, and both give the same orders of
convergence.

Exact solutions
---------------

The exact solution is the initial form pushed forward by the flow
:math:`\phi_t` of :math:`X`: :math:`\alpha(t) = \psi_t^* \alpha_0` with
:math:`\psi_t = \phi_t^{-1}`. In components, with :math:`y = \psi_t(x)`,

.. math::

   \alpha(t)_I(x) = \sum_J \alpha_{0,J}(y)\,
       \det\Big(\frac{\partial y_J}{\partial x_I}\Big),

the sum over increasing index sets :math:`J` of size :math:`k`, and the
determinant that of the :math:`k \times k` minor of the Jacobian of
:math:`\psi_t`. It is known wherever the flow map is: at all times for
``constant``, ``solid_body`` and ``vortex``, and at whole periods for
``deformation`` and ``compressible`` (see :doc:`fields`). The diagnostics
measure the error against its de Rham projection.

Bundle-valued forms (vector- and covector-valued :math:`k`-forms) are
described in :doc:`bundles`.
