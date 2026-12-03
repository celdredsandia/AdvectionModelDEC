"""Workflow tools for AdvectionModelDEC.

The C++ executable ``advect`` runs one simulation from one YAML config and
writes a run directory. This package works only with those files; it does not
import the solver.
"""

from advectiondec_tools.io import Run, form_times, read_config, read_diagnostics, read_form, read_mesh

__all__ = ["Run", "form_times", "read_config", "read_diagnostics", "read_form", "read_mesh"]
__version__ = "0.1.0"
