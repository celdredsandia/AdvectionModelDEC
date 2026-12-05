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

Scheme options
--------------

Three options of DecLib's schemes are exposed in the config:

Smooth upwind switch (``upwind_switch``, ``switch_width``)
   ``upwind`` and WENO reconstruct :math:`a_b` from the side the velocity
   comes from, which makes :math:`i_X \alpha` a non-smooth function of
   :math:`X` where :math:`u^b` changes sign. ``tanh`` and ``algebraic``
   blend the reconstructions from both sides,
   :math:`\theta(u)\, a_b^{\mathrm{left}} + (1 - \theta(u))\, a_b^{\mathrm{right}}`,
   with :math:`\theta` a smooth step of width :math:`\delta`
   (``switch_width``, in the units of the velocity). Both sides have the
   scheme's order, so the order is kept: a 1D translation with WENO5
   measures 4.97 for every switch.

Adjoint fiber term (``fiber_term: adjoint``)
   For a covector-valued density :math:`m` (a twisted top-degree form with
   straight cotangent fibers, such as a momentum density) and the velocity
   :math:`u` as a vector-valued 0-form, the fiber term is built as the
   adjoint of the transport term instead of from the velocity gradient:
   :math:`L_u m = \dd\, i_u m - K_m^\dagger u` with
   :math:`K_m w = \dd\, i_w m`. Then
   :math:`\langle L_u m, u \rangle = 0` to round-off for every
   reconstruction: the discrete Lie derivative does no work on the
   velocity, as in the continuum. Both fiber terms are second order in a
   vortex (``schemes_vortex_2d``, :doc:`convergence`). On open grids the
   exterior values of :math:`u` and :math:`m` (the inflow data) enter both
   :math:`\dd\, i_u m` and :math:`K_m^\dagger u`, so the term does no work
   when the data vanish and otherwise only the work of the boundary data;
   it needs the form on the primal complex and ``velocity_order: 2``
   (``adjoint_open_2d``).

Density-weighted velocity (``velocity.density``)
   With a prescribed density :math:`\rho`, the velocity form is the mass
   flux :math:`F`, the flux of :math:`\rho u`, and the run advects by
   :math:`X = F / \bar\rho`, with :math:`\bar\rho` the average of the
   densities on the two cells beside each face. For the centered
   reconstruction :math:`i_X \rho = F` exactly, so transporting
   :math:`\rho` itself is the continuity equation with mass flux
   :math:`F`. :math:`X` approximates :math:`u` at second order, which caps
   every reconstruction at second order (``density_2d``,
   :doc:`convergence`); on open grids the inflow data of :math:`F` and
   :math:`\rho` give the exterior values of :math:`X`.

   ``density_order: 4`` takes :math:`\bar\rho` as the fourth-order face
   average of the four cells along the normal (one-sided next to an open
   boundary, reading the exterior cells from the inflow data) and corrects
   the quotient of face averages,
   :math:`X = \big(F - \tfrac{1}{48} \sum_c \Delta_c \bar\rho\, \Delta_c (F / \bar\rho)\big) / \bar\rho`
   with :math:`\Delta_c` the difference across the face along each
   tangential axis, so that :math:`X` is the face average of :math:`u` to
   fourth order. With ``velocity_order: 4`` WENO5 then reaches fourth order
   (``density4_2d``). It needs a uniform grid.

   ``density: {profile: advected}`` makes :math:`\rho` the advected form
   itself, so the transport is nonlinear: :math:`L_{F / \bar\rho(\rho)} \rho`.
   :math:`F` is still prescribed, as the flux of the exact density times
   :math:`u`. The implicit stages use the derivative through
   :math:`\bar\rho` (exact for ``centered``, Jacobian-free otherwise),
   and with the second-order :math:`\bar\rho` the centered scheme
   reproduces :math:`\dd F` exactly (``advected_density_2d``).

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
