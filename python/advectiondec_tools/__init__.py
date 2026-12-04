"""Workflow tools for AdvectionModelDEC.

The C++ executable ``advect`` runs one simulation from one YAML config and
writes a run directory. This package works only with those files; it does not
import the solver. Meshes and forms are read, analysed and plotted with
DecLib's :mod:`declib.post`, which needs DecLib's ``python/`` directory on
``PYTHONPATH`` (h5py and NumPy only; no PETSc or compiled extension).
"""

from advectiondec_tools.io import Run, read_config, read_diagnostics

__all__ = ["Run", "read_config", "read_diagnostics"]
__version__ = "0.1.0"
