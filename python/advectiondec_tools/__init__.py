"""Workflow tools for AdvectionModelDEC.

The C++ executable ``advect`` runs one simulation from one YAML config and
writes a run directory. This package works only with those files; it does not
import the solver:

- :mod:`~advectiondec_tools.config`: the config schema, validated as ``advect`` does;
- :mod:`~advectiondec_tools.sweep`: sweep files expanded into run configs;
- :mod:`~advectiondec_tools.runner`: the batch runner;
- :mod:`~advectiondec_tools.summary`: the summary table of a sweep (``summary.h5``);
- :mod:`~advectiondec_tools.convergence`: convergence studies (``convergence.h5``);
- :mod:`~advectiondec_tools.plots`: plots of runs, sweeps and studies (matplotlib, pyvista);
- :mod:`~advectiondec_tools.io`: run directories. Meshes and forms are read,
  analysed and plotted with DecLib's :mod:`declib.post` (h5py and NumPy only;
  pip install DecLib's ``python/`` directory or put it on ``PYTHONPATH``).

The command line is ``advect-runs`` (:mod:`~advectiondec_tools.cli`).
"""

from advectiondec_tools.config import Config, ConfigError, load_config
from advectiondec_tools.convergence import Convergence, Study, analyze, read_convergence, write_study
from advectiondec_tools.io import Run, read_config, read_diagnostics, read_run_info
from advectiondec_tools.runner import RunOutcome, RunSpec, find_runs, is_complete, run_all
from advectiondec_tools.summary import Summary, read_summary, write_summary
from advectiondec_tools.sweep import Sweep, SweepError, SweepRun, load_sweep, write_sweep

__all__ = [
    "Config",
    "ConfigError",
    "Convergence",
    "Study",
    "analyze",
    "read_convergence",
    "write_study",
    "Run",
    "RunOutcome",
    "RunSpec",
    "Summary",
    "Sweep",
    "SweepError",
    "SweepRun",
    "find_runs",
    "is_complete",
    "load_config",
    "load_sweep",
    "read_config",
    "read_diagnostics",
    "read_run_info",
    "read_summary",
    "run_all",
    "write_summary",
    "write_sweep",
]
__version__ = "0.1.0"
