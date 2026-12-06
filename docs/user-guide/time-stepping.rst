Time stepping
=============

The time integrators are the project's own, acting on DecLib forms through
one interface (:cpp:class:`advectiondec::TimeStepper`); PETSc's ``TS`` is
not used. ``time.method`` names one.

Explicit methods
----------------

Runge–Kutta methods in Shu–Osher form
(:cpp:class:`advectiondec::ShuOsherRK`), with their SSP coefficient
:math:`C`:

.. list-table::
   :header-rows: 1
   :widths: 30 15 15 40

   * - Name
     - Order
     - :math:`C`
     - Notes
   * - ``forward_euler``
     - 1
     - 1
     -
   * - ``ssprk<s>2``, :math:`s \ge 2`
     - 2
     - :math:`s - 1`
     - The optimal :math:`s`-stage method; ``ssprk22`` is Heun's.
   * - ``ssprk33``
     - 3
     - 1
     - Shu and Osher's method.
   * - ``ssprk<s>3``, :math:`s = m^2`
     - 3
     - :math:`s - m`
     - Ketcheson's optimal methods: ``ssprk43``, ``ssprk93``,
       ``ssprk163``, ...
   * - ``ssprk104``
     - 4
     - 6
     - Ketcheson's ten-stage method.
   * - ``rk4``
     - 4
     - 0
     - The classical method (not SSP).

Implicit methods
----------------

Diagonally implicit Runge–Kutta methods
(:cpp:class:`advectiondec::DiagonallyImplicitRK`):

``implicit_midpoint``
   Order 2, symplectic: conserves quadratic invariants, so with the skew
   form the energy is constant to round-off.
``crank_nicolson``
   The trapezoidal rule, order 2.
``sdirk2``
   Alexander's L-stable two-stage method, order 2.
``sdirk3``
   Crouzeix's A-stable two-stage method, order 3.

Each stage solves :math:`\alpha + \Delta t\, a_{ii} L_X \alpha = b` with
DecLib's ``NonlinearSolver`` (a PETSc ``SNES``) on a ``NonlinearProblem``;
its options carry the prefix ``time_``
(``-time_snes_monitor``, ``-time_ksp_type``, ``-time_pc_type``, ...), on the
command line or in ``run.petsc_options``.

* For a linear right-hand side (centered, upwind, skew) a stage is one
  Krylov solve with the assembled matrix :math:`I - \Delta t\, a_{ii} J`,
  to a relative tolerance of :math:`10^{-12}`.
* For an advected density with ``centered`` it is Newton's method with the
  assembled exact Jacobian.
* For WENO (and an advected density with ``upwind``) it is Jacobian-free
  Newton–Krylov: the Krylov solver applies the exact Jacobian by finite
  differences and is preconditioned with the frozen-reconstruction
  linearization. ``-time_snes_mf_operator 0`` runs a plain Picard iteration
  with that linearization instead.

The Krylov solver is GMRES with ILU (block Jacobi with ILU in parallel).

The step
--------

The step is ``time.dt`` if set, otherwise
:math:`\mathrm{cfl} \cdot \min h / \max |X^b|` at :math:`t = 0`, multiplied
by :math:`C` for SSP methods when ``scale_cfl_by_ssp`` is true, then
shortened so that a whole number of steps lands on ``time.final_time``.

Explicit WENO is stable for about :math:`\mathrm{cfl} \sqrt{n} \le 0.4`
with the diagonal velocities of the convergence studies, which use CFL 0.4,
0.2 and 0.15 in 1D, 2D and 3D. Every method measures its design order in
time on the advection problem.
