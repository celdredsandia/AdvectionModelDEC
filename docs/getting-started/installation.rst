Installation
============

Requirements
------------

* A C++20 compiler, CMake 3.24 or later and MPI.
* PETSc 3.22 or later, configured with Kokkos, real scalars and HDF5
  (``--download-hdf5=1``): run output goes through DecLib's
  ``CheckpointFile``.
* `DecLib++ <https://github.com/celdredsandia/DecLib>`_, installed with its
  CMake package (``find_package(DecLib)``). It brings PETSc, Kokkos and MPI
  with it.
* yaml-cpp 0.7 or later (Ubuntu: ``libyaml-cpp-dev``) and GoogleTest for the
  tests.
* For ``advect-runs``: Python 3.10 or later with NumPy, h5py and PyYAML;
  matplotlib and pyvista for plots. Reading meshes and forms uses DecLib's
  ``declib.post``, which needs only NumPy and h5py.

Building
--------

In a fresh Ubuntu 24.04 container, DecLib's setup script installs the system
packages, a Python virtual environment in ``/opt/venv`` and a prebuilt PETSc
with Kokkos, HDF5 and petsc4py in ``/opt/petsc``. Build and install DecLib,
then this project against it:

.. code-block:: bash

   git clone https://github.com/celdredsandia/DecLib.git
   sudo DecLib/tools/cloud-setup.sh
   sudo apt-get install libyaml-cpp-dev
   export PKG_CONFIG_PATH=/opt/petsc/lib/pkgconfig Kokkos_DIR=/opt/petsc/lib/cmake/Kokkos

   cmake -S DecLib -B DecLib/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
         -DDECLIB_BUILD_TESTS=OFF -DDECLIB_BUILD_EXAMPLES=OFF
   cmake --build DecLib/build -j
   sudo cmake --install DecLib/build --prefix /opt/declib

   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
         -DCMAKE_PREFIX_PATH=/opt/declib
   cmake --build build -j
   ctest --test-dir build --output-on-failure

``-DDecLib_DIR=<DecLib build dir>`` uses a DecLib build tree instead of an
install. The DecLib package finds PETSc, Kokkos and MPI where DecLib found
them.

CMake options:

``ADVECTIONDEC_BUILD_TESTS`` (``ON``)
   The GoogleTest suite, run by CTest on 1 and 2 MPI ranks, and one CTest
   test per example config.
``ADVECTIONDEC_MPIEXEC_PREFLAGS`` (empty)
   Flags passed to ``mpiexec`` before the test executable, for example
   ``--oversubscribe`` on a machine with fewer cores than ranks.
``ADVECTIONDEC_BUILD_LIBRARY`` (``ON``)
   The solver library and ``advect``. Turn it off to build only the
   documentation without DecLib or PETSc.
``ADVECTIONDEC_BUILD_DOCS`` (``OFF``)
   The ``docs`` target (see :doc:`../developer/writing-docs`).

The command-line tool
---------------------

.. code-block:: bash

   pip install -e "python[plot]"        # advect-runs, with matplotlib and pyvista
   export PYTHONPATH=/path/to/DecLib/python   # declib.post, for reading and plotting forms

Configs, sweeps, runs and summaries work without ``declib.post``; reading
meshes and forms needs it.

On a small machine, set ``OMP_NUM_THREADS=1`` when running several MPI ranks.
As root, OpenMPI also needs ``OMPI_ALLOW_RUN_AS_ROOT=1
OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1``.
