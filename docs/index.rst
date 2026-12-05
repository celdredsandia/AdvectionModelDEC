AdvectionModelDEC
=================

**AdvectionModelDEC** solves the advection equation

.. math::

   \partial_t \alpha + L_X \alpha = 0

for straight and twisted :math:`k`-forms :math:`\alpha` on structured grids
in 1D, 2D and 3D, periodic or open with inflow data, with discrete exterior
calculus from `DecLib++ <https://github.com/celdredsandia/DecLib>`_. The
Lie derivative is Cartan's formula :math:`L_X = \dd\, i_X + i_X \dd` with
DecLib's extrusion interior product (centered, upwind, WENO3 and WENO5
reconstructions), and time stepping is the project's own SSP Runge–Kutta
and diagonally implicit methods.

The solver is a C++ library and an executable, ``advect``, that runs one
simulation from one YAML config and writes a run directory. A command-line
tool, ``advect-runs``, validates configs, expands parameter sweeps, runs
them in batches and analyses convergence studies.

.. code-block:: bash

   ./build/advect configs/examples/rotate_density_2d.yaml
   advect-runs converge configs/convergence/rates_2d.yaml -o runs/rates_2d --advect build/advect

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   getting-started/installation
   getting-started/quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user-guide/equation
   user-guide/configuration
   user-guide/fields
   user-guide/discretization
   user-guide/time-stepping
   user-guide/open-boundaries
   user-guide/bundles
   user-guide/output
   user-guide/sweeps
   user-guide/convergence

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/cpp

.. toctree::
   :maxdepth: 1
   :caption: Developer guide

   developer/architecture
   developer/contributing
   developer/testing
   developer/writing-docs

Indices
-------

* :ref:`genindex`
* :ref:`search`
