Discretization
==============

The interior product
--------------------

DecLib's extrusion interior product computes, for each target
:math:`(k-1)`-cell :math:`T` and each axis :math:`b` it does not span,

.. math::

   (i_X \alpha)(T) = \sum_{b \notin T} \pm\, |T|\, u^b(T)\, a_b(T),

where :math:`u^b(T)` is the velocity component interpolated to :math:`T`
and :math:`a_b(T)` the density of :math:`\alpha` on the cells beside
:math:`T` along :math:`b`, reconstructed at :math:`T` (Mullen, Memari, de
Goes and Desbrun, *Discrete Lie advection of differential forms*, 2011,
with dimension splitting). ``discretization.reconstruction`` chooses that
reconstruction:

``centered``
   The average of the two neighbours: bilinear, second order, not
   monotone.
``upwind``
   The upwind neighbour: first order and monotone for scalars and
   densities.
``weno3``, ``weno5``
   Upwind-biased weighted essentially non-oscillatory reconstructions,
   nonlinear, of third and fifth order in space. ``weno_epsilon`` scales
   the WENO :math:`\epsilon` relative to the mean squared difference of
   neighbouring densities.

``velocity_order`` (2, 4 or 6) is the order of the centered interpolation
of the stored velocity to the targets; above 2 the average of
:math:`u^b a_b` over the target is also taken to fourth order. The
velocity order caps the spatial order in non-constant flows.

Measured L2 orders at fixed CFL with SSPRK(10,4), between the two finest
levels (128 cells in 1D and 2D, 64 in 3D), for every degree and
orientation: upwind 0.89 to 0.95, centered 2.00, WENO3 2.86 to 2.99, WENO5
4.0 to 4.5 (limited to 4 by the time stepping). See :doc:`convergence`.

The energy-conserving split form
--------------------------------

``lie_form: skew`` replaces :math:`L_X` by the skew-adjoint part of the
centered Lie derivative,

.. math::

   \tfrac12 \big(L_X - M^{-1} L_X^\dagger M\big),

with :math:`M` the diagonal Hodge star (the mass matrix) and
:math:`L_X^\dagger` the pairing adjoint. It is skew-adjoint in the energy
inner product :math:`\langle \alpha, M \alpha \rangle`, so
``implicit_midpoint`` conserves the energy to round-off. It equals
:math:`L_X` in the continuum when :math:`L_X` is skew-adjoint in
:math:`L^2`: for divergence-free :math:`X` on 0-forms and :math:`n`-forms,
and for Killing fields (translations, rotations) on every degree. It needs
``reconstruction: centered``, a steady divergence-free velocity and a scalar
or trivial bundle. On open grids it is available for 0-forms (see
:doc:`open-boundaries`).

Diagnostics
-----------

A cochain value :math:`\alpha_\sigma` is an integral over the cell
:math:`\sigma`; its density is :math:`\alpha_\sigma / |\sigma|`. Norms give
each density the volume :math:`|\sigma|\,|\sigma^*|` of the cell and its
dual, as the diagonal Hodge star does, so they approximate the continuous
:math:`L^p` norms of the form's components for every degree:

.. math::

   \|e\|_1 = \sum |e_\sigma|\, |\sigma^*|, \qquad
   \|e\|_2^2 = \sum e_\sigma^2\, \frac{|\sigma^*|}{|\sigma|}, \qquad
   \|e\|_\infty = \max \frac{|e_\sigma|}{|\sigma|}.

Every ``output.diagnostics_every`` steps a run records the errors in L1,
L2 and L∞ against the exact solution (where it is known), the L2 norm
(whose square is twice the discrete energy), the mass of :math:`n`-forms,
and for scalars and densities the minimum, maximum, undershoot and
overshoot. The bounds for undershoot and overshoot are those of the initial
data for scalars and for densities in divergence-free flows, and those of
the exact solution for densities in compressible flows.
