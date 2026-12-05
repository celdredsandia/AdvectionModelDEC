Bundle-valued forms
===================

``form.bundle`` makes the advected form vector-valued, in DecLib's global
Cartesian frame:

``trivial`` (with ``form.rank: r``)
   :math:`r` components, each advected like a scalar form.
``tangent``
   Vector-valued forms,
   :math:`L_X T = (L_X T^a) - (\partial_b X^a)\, T^b`, so a vector field
   :math:`Y` moves by :math:`L_X Y = [X, Y]`.
``cotangent`` (``fiber_orientation: straight`` or ``twisted``)
   Covector-valued forms,
   :math:`L_X \omega = (L_X \omega_a) + (\partial_a X^b)\, \omega_b`.

.. code-block:: yaml

   form: {degree: 1, bundle: tangent}       # rank = dim, filled in
   velocity: {field: vortex}
   initial_condition:
     profile: gaussian                      # shared by the entries below
     fiber:                                 # optional: one entry per fiber component
       - {params: {center: [0.5, 0.7], width: 0.1}, components: [1, 0]}
       - {params: {center: [0.55, 0.7], width: 0.08}}

DecLib's ``LieDerivative`` acts componentwise on trivial bundles and adds
the velocity-gradient term on tangent and cotangent fibers. The exact
solution pulls each component back and maps the fiber with :math:`J^{-1}`
(vectors) or :math:`J^T` (covectors), :math:`J = D\psi_t`.

Diagnostics add per-component errors (``l2_error_fiber0``, ...) to the
fiber norms, and bounds are tracked per component for trivial bundles;
tangent and cotangent fibers mix under the flow, so they have no bounds.

The velocity-gradient term uses the gradient at cell centres, which is
exact for affine velocities and second order otherwise. On a periodic grid
it needs a periodic, smooth velocity: ``solid_body`` is rejected there for
tangent and cotangent bundles (its gradient jumps at the wrap; use
``vortex``). On open grids (see :doc:`open-boundaries`) the gradient uses
one-sided stencils at the boundary, still exact for affine velocities, and
``solid_body`` is allowed.

For covector-valued densities (``form: {degree: <dim>, orientation:
twisted, bundle: cotangent}``) with ``velocity.representation: vector``,
``discretization.fiber_term: adjoint`` builds the fiber term as the adjoint
of the transport term instead (see :doc:`discretization`): the discrete
:math:`L_u` then does no work on :math:`u`. It is second order too, and
needs a periodic grid.

Measured L2 orders: in translation (``configs/convergence/bundles_2d.yaml``)
every bundle measures exactly the orders of its scalar components (upwind
0.89, centered 2.00, WENO3 2.93 to 2.99, WENO5 4.25 to 4.28); in the
non-affine part of a vortex (``bundles_vortex_2d.yaml``) tangent and
cotangent forms reach second order, capped by the velocity interpolation
and the fiber term. On an open box (``bundles_open_2d.yaml``, solid-body rotation with
exact inflow, ``velocity_order: 4``, up to 256²) tangent and cotangent forms
match the trivial baseline: centered 2.00 to 2.01, WENO3 2.95 to 3.00,
WENO5 3.9 for 0-forms and 2.96 to 2.99 for 1- and 2-forms. With the default
``velocity_order: 2``, 1-forms are second order under any non-constant
velocity.
