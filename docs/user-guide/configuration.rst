Configuration reference
=======================

A config is a YAML mapping with the sections below. Every key has a
default except ``mesh.dim`` and ``mesh.cells``; unknown keys, unknown
parameters and values that do not fit are errors that name the dotted key
at fault::

   advect: mesh.cells: needs one entry per axis

``advect --check config.yaml`` prints the config with every default filled
in, which is also what a run writes as ``config.yaml``. The C++ reader
(:cpp:func:`advectiondec::load_config`) and the one in ``advect-runs`` are
kept identical by a test that runs both on the same configs.

A list key given a single value applies it to every axis (``cells: 64``,
``boundary: open``).

``name``
--------

The run name (default ``run``).

``mesh``
--------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``dim``
     - 1
     - Dimension, 1 to 3.
   * - ``cells``
     - (required)
     - Cells per axis, at least 4.
   * - ``lengths``
     - 1 per axis
     - Box extent per axis.
   * - ``origin``
     - 0 per axis
     - Low corner of the box.
   * - ``boundary``
     - ``periodic``
     - ``periodic`` or ``open`` per axis (see :doc:`open-boundaries`).
   * - ``mapping``
     - see meaning
     - ``straight_on_primal`` or ``twisted_on_primal`` (see
       :doc:`equation`). Defaults to ``straight_on_primal``, except for
       twisted forms on open grids, where ``twisted_on_primal`` hosts them
       on the primal complex. Either mapping works on open grids (see
       :doc:`open-boundaries`).

``inflow``
----------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``data``
     - ``exact``
     - What enters an open grid: ``exact`` (the exact solution, at the time
       of every stage; needs ``constant``, ``solid_body`` or ``vortex``) or
       ``zero``. Ignored on periodic grids.
   * - ``skew``
     - ``sat``
     - How the skew form (``lie_form: skew``) takes the data: ``sat`` (a
       penalty toward the data, energy-stable) or ``strong`` (the inflow
       vertices are set to the data at every stage). See
       :doc:`open-boundaries`.

``form``
--------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``degree``
     - 0
     - :math:`k`, from 0 to ``mesh.dim``.
   * - ``orientation``
     - ``straight``
     - ``straight`` or ``twisted``.
   * - ``bundle``
     - ``scalar``
     - ``scalar``, ``trivial``, ``tangent`` or ``cotangent`` (see
       :doc:`bundles`).
   * - ``rank``
     - see meaning
     - Fiber rank: required for ``trivial`` (1 to 9); filled in as 1 for
       ``scalar`` and ``dim`` for ``tangent`` and ``cotangent``.
   * - ``fiber_orientation``
     - ``straight``
     - ``twisted`` only for ``cotangent`` (covector densities).

``velocity``
------------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``field``
     - ``constant``
     - ``constant``, ``solid_body``, ``vortex``, ``deformation`` or
       ``compressible`` (see :doc:`fields`).
   * - ``representation``
     - ``flux``
     - ``flux`` (a twisted :math:`(n-1)`-form) or ``vector`` (a straight
       vector-valued 0-form).
   * - ``params``
     - field defaults
     - The field's parameters, each a number or a list of numbers.
   * - ``density``
     - ``{profile: none}``
     - A density :math:`\rho` that weights the velocity: ``profile``
       (``none``, a profile as in ``initial_condition``, or ``advected``)
       and ``params``. The run then advects by :math:`F / \bar\rho`, with
       :math:`F` the flux of :math:`\rho u` and :math:`\bar\rho` a
       centered average of :math:`\rho` on the faces
       (``discretization.density_order``; see :doc:`discretization`);
       :math:`\rho` must stay positive (for example ``sine`` with
       ``offset: 2``). ``advected`` makes :math:`\rho` the advected form
       itself (a scalar twisted top-degree form, with :math:`F` the flux of
       the exact density times :math:`u`, so the velocity field's flow must
       be known: ``constant``, ``solid_body`` or ``vortex``). Needs
       ``representation: flux`` and ``lie_form: cartan``; on open grids
       ``advected`` and ``density_order: 4`` need the density on the primal
       complex. With ``density_order: 2`` every reconstruction is capped at
       second order.

``initial_condition``
---------------------

The initial form is :math:`\alpha_0 = f(x) \sum_I c_I\, \dd x^I`.

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``profile``
     - ``sine``
     - The scalar profile :math:`f`: ``sine``, ``gaussian``,
       ``cosine_bell`` or ``box`` (see :doc:`fields`).
   * - ``params``
     - profile defaults
     - The profile's parameters.
   * - ``components``
     - all 1
     - The coefficients :math:`c_I`, one per basis :math:`k`-form
       :math:`\dd x^I` (index sets in lexicographic order).
   * - ``fiber``
     - (none)
     - For bundles: one entry per fiber component, each with ``profile``,
       ``params`` and ``components``; an entry takes what it leaves out from
       the keys above (but not ``params`` when it names another profile).

``discretization``
------------------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``reconstruction``
     - ``weno5``
     - ``centered``, ``upwind``, ``weno3`` or ``weno5`` (see
       :doc:`discretization`).
   * - ``weno_epsilon``
     - 1
     - The WENO :math:`\epsilon`, relative to the mean squared difference
       of neighbouring densities.
   * - ``velocity_order``
     - 2
     - Order of the interpolation of the velocity to the target cells: 2, 4
       or 6.
   * - ``lie_form``
     - ``cartan``
     - ``cartan`` (:math:`\dd\, i_X + i_X \dd`, any reconstruction) or
       ``skew`` (the energy-conserving split form; needs ``centered`` and a
       steady, divergence-free velocity; on open grids, 0-forms only).
   * - ``upwind_switch``
     - ``sign``
     - How ``upwind`` and WENO pick the side of a face: ``sign`` (the
       upwind side), or a smooth blend of both sides, ``tanh``
       (:math:`\theta = \tfrac12 (1 + \tanh(u/\delta))`) or ``algebraic``
       (:math:`\theta = \tfrac12 (1 + u / \sqrt{u^2 + \delta^2})`). Ignored
       by ``centered``.
   * - ``switch_width``
     - 0
     - The velocity scale :math:`\delta` of a smooth switch, in the units of
       the velocity; must be positive for ``tanh`` and ``algebraic``.
   * - ``fiber_term``
     - ``gradient``
     - The fiber term of tangent and cotangent bundles: ``gradient`` (the
       velocity gradient at cell centres) or ``adjoint`` (the adjoint of
       the transport term, so that :math:`L_u` does no work on :math:`u`).
       ``adjoint`` needs a covector-valued twisted top-degree form
       (``form: {degree: <dim>, orientation: twisted, bundle: cotangent}``),
       and ``velocity.representation: vector``; on open grids also the
       form on the primal complex (``mesh.mapping: twisted_on_primal``) and
       ``velocity_order: 2``.
   * - ``density_order``
     - 2
     - The order of the face density :math:`\bar\rho` of
       ``velocity.density``: 2 (the average of the two cells beside each
       face) or 4 (a four-cell average along the normal, with
       :math:`F / \bar\rho` corrected to fourth order; needs
       ``velocity_order`` 4 or 6 to pay off).

``time``
--------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``method``
     - ``ssprk33``
     - The time integrator (see :doc:`time-stepping`).
   * - ``cfl``
     - 0.5
     - CFL number :math:`|X|\, \Delta t / h`, used when ``dt`` is 0.
   * - ``scale_cfl_by_ssp``
     - ``true``
     - Multiply the CFL step by the method's SSP coefficient :math:`C` when
       :math:`C > 0`, so that ``cfl`` is per unit of :math:`C`.
   * - ``dt``
     - 0
     - A fixed step; 0 derives it from ``cfl``.
   * - ``final_time``
     - 1
     - End time. The step is shortened so that a whole number of steps
       lands on it.

``output``
----------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``directory``
     - ``output``
     - The run directory (``advect --output`` overrides it).
   * - ``diagnostics_every``
     - 1
     - Steps between diagnostics rows; the last step is always written.
   * - ``snapshots_every``
     - 0
     - Steps between snapshots of the solution; 0 writes only the first
       and the last.
   * - ``write_exact``
     - ``true``
     - Also write the exact solution at each snapshot where it is known.

``run``
-------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Key
     - Default
     - Meaning
   * - ``ranks``
     - 1
     - MPI ranks ``advect-runs run`` launches the run on. ``advect`` itself
       runs on however many ranks it is started with.
   * - ``petsc_options``
     - (none)
     - PETSc options for this run, without the leading ``-`` (for example
       ``time_ksp_type: gmres``). Each holds for the run unless the command
       line sets it.

Examples
--------

``configs/examples/`` holds one config per feature, each run as a CTest
test:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Config
     - What it shows
   * - ``translate_1d.yaml``
     - A 1D profile translated by a constant velocity.
   * - ``rotate_density_2d.yaml``
     - A density carried around by solid-body rotation.
   * - ``deform_oneform_2d.yaml``
     - A 1-form in LeVeque's reversing swirl.
   * - ``compressible_scalar_3d.yaml``
     - A scalar in a compressible flow in 3D.
   * - ``skew_midpoint_2d.yaml``
     - The energy-conserving skew form with implicit midpoint.
   * - ``vortex_vectors_2d.yaml``
     - Vector-valued forms in a smooth vortex.
   * - ``inflow_rotation_2d.yaml``
     - Rotation on an open box with inflow data.
   * - ``advected_density_2d.yaml``
     - A density carried across an open box by :math:`F / \bar\rho(\rho)`,
       with the fourth-order face density.
