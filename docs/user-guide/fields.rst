Velocity fields and initial conditions
======================================

The analytic fields and profiles are built by
:cpp:func:`advectiondec::make_velocity` and
:cpp:func:`advectiondec::make_profile`. Parameters are given under
``params``; defaults are in brackets, :math:`c` is the box centre and
:math:`L` its shortest side.

Velocity fields
---------------

``constant``
   ``velocity`` [1 per axis]. :math:`X = u`. Periodic, steady,
   divergence-free; the flow map is a translation.
``solid_body`` (2D, 3D)
   ``omega`` [:math:`2\pi`], ``center`` [:math:`c`], ``axis`` (3D)
   [0, 0, 1]. Rotation at angular velocity :math:`\omega` about the centre
   (and axis). It is not periodic: on a periodic box keep the solution
   inside the inscribed ball, or use an open box (see
   :doc:`open-boundaries`). Rejected for tangent and cotangent bundles.
``vortex`` (2D, 3D)
   ``omega`` [:math:`2\pi`], ``center`` [:math:`c`], ``axis`` (3D)
   [0, 0, 1], ``inner_radius`` [:math:`0.2 L`], ``outer_radius``
   [:math:`0.45 L`, at most :math:`L/2`]. Rotation at angular velocity
   :math:`\omega S(r)`, with :math:`S` a smooth step from 1 inside the
   inner radius to 0 outside the outer one: rigid inside, compactly
   supported, so periodic and smooth everywhere. Points keep their distance
   to the centre, so the flow map is a rotation by a local angle.
``deformation`` (2D, 3D)
   ``period`` [1]. LeVeque's divergence-free swirling flows, scaled to the
   box and modulated by :math:`\cos(\pi t / T)`; the flow returns to the
   identity at multiples of :math:`T`, where the exact solution is known.
``compressible``
   ``epsilon`` [0.5], ``speed`` [1], ``axis`` [0].
   :math:`X = U (1 + \epsilon \sin(2\pi \xi_a))\, e_a`, with :math:`\xi_a`
   the normalized coordinate along axis :math:`a`; every point returns
   after :math:`P = L_a / (U \sqrt{1 - \epsilon^2})`, where the exact
   solution is known. Divergence-free only for :math:`\epsilon = 0`.

Profiles
--------

Distances use the nearest periodic image, so every profile is periodic on
the box.

``sine``
   ``wavenumbers`` [1 per axis], ``offset`` [0].
   :math:`f = \mathrm{offset} + \sin(2\pi \sum_a m_a \xi_a)`.
``gaussian``
   ``center`` [:math:`c`], ``width`` [:math:`0.1 L`].
   :math:`f = \exp(-r^2 / w^2)`.
``cosine_bell``
   ``center`` [:math:`c`], ``radius`` [:math:`0.25 L`].
   :math:`f = \tfrac12 (1 + \cos(\pi r / R))` for :math:`r < R`, else 0.
``box``
   ``center`` [:math:`c`], ``half_widths`` [:math:`L/4` per axis]. 1
   inside, 0 outside.

The initial form is :math:`f(x) \sum_I c_I\, \dd x^I` with the coefficients
``initial_condition.components`` (all 1 by default), one per increasing
index set :math:`I` of size :math:`k` in lexicographic order: for a 1-form
in 2D, ``[c_x, c_y]``; for a 2-form in 3D, ``[c_xy, c_xz, c_yz]``.
