"""Readers for the run directories written by ``advect``.

A run directory holds ``config.yaml`` (the resolved config) and ``run.h5``,
a DecLib++ ``CheckpointFile`` with the mesh ``mesh``, the time series
``solution`` and ``exact``, the velocity ``velocity``, and the diagnostics
in the group ``/diagnostics`` (see ``include/advectiondec/output.hpp``).

Meshes and forms are read, analysed and plotted with DecLib's
:mod:`declib.post` (h5py and NumPy only; matplotlib and pyvista for plots),
which this module only points at the right file. The diagnostics group is
specific to AdvectionModelDEC and read here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from declib import post
except ImportError as _err:  # configs, sweeps and runs work without it; meshes, forms and plots do not
    _post_error: ImportError | None = _err
    post = None
else:
    _post_error = None


def _post():
    if post is None:
        raise ImportError(
            "reading meshes and forms needs DecLib's declib.post: pip install DecLib's python/ directory "
            "or put it on PYTHONPATH"
        ) from _post_error
    return post


def read_config(run_dir: str | Path) -> dict[str, Any]:
    """The resolved config of a run, as a nested dict."""
    import yaml

    with open(Path(run_dir) / "config.yaml") as f:
        return yaml.safe_load(f)


def read_diagnostics(run_dir: str | Path) -> dict[str, np.ndarray]:
    """The diagnostics time series of a run, one float array per column.

    Values the run could not compute (for example the error when the exact
    solution is unknown at that time) are NaN.
    """
    import h5py

    with h5py.File(Path(run_dir) / "run.h5", "r") as f:
        return {name: np.asarray(d)[:, 0] for name, d in f["diagnostics"].items()}


def read_run_info(run_dir: str | Path) -> dict[str, Any]:
    """What a finished run records about itself: the attributes of ``/diagnostics``.

    ``complete`` (True once the run has finished), and then ``steps``,
    ``ranks``, ``wall_time`` (seconds), ``nonlinear_iterations`` and
    ``linear_iterations`` (of the implicit stage solves). A run that did not
    finish, or a file that cannot be opened, gives ``{"complete": False}``.
    """
    import h5py

    try:
        with h5py.File(Path(run_dir) / "run.h5", "r") as f:
            attrs = {k: np.asarray(v).reshape(-1)[0].item() for k, v in f["diagnostics"].attrs.items()}
    except (OSError, KeyError, IndexError):
        return {"complete": False}
    attrs["complete"] = bool(attrs.get("complete", 0))
    return attrs


@dataclass
class Run:
    """A run directory: its config, diagnostics, and forms through :mod:`declib.post`.

    >>> run = Run("runs/rotate_density_2d")
    >>> u = run.form("solution", step=-1)        # a declib.post.FormData
    >>> post.norms(u)                            # the energy norm, as in run.diagnostics["l2_norm"]
    >>> run.plot("solution")                     # last step, plot chosen by dimension and degree
    """

    path: Path

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @property
    def h5_path(self) -> Path:
        """The run's CheckpointFile, ``run.h5``."""
        return self.path / "run.h5"

    @property
    def config(self) -> dict[str, Any]:
        """The resolved config."""
        return read_config(self.path)

    @property
    def diagnostics(self) -> dict[str, np.ndarray]:
        """The diagnostics time series."""
        return read_diagnostics(self.path)

    @property
    def info(self) -> dict[str, Any]:
        """What the run records about itself (:func:`read_run_info`)."""
        return read_run_info(self.path)

    @property
    def complete(self) -> bool:
        """Whether the run finished (its ``run.h5`` is marked complete)."""
        return self.info["complete"]

    @property
    def mesh(self) -> post.MeshData:
        """The mesh (:func:`declib.post.load_mesh`)."""
        return _post().load_mesh(self.h5_path, "mesh")

    def forms(self) -> list[str]:
        """Names of the saved forms: ``solution``, ``velocity`` and, if written, ``exact``."""
        return sorted(_post().list_forms(self.h5_path))

    def times(self, name: str = "solution") -> np.ndarray:
        """Times of the snapshots of ``name``; empty for a form saved once (a steady velocity)."""
        return _post().list_forms(self.h5_path)[name]["times"]

    def form(self, name: str = "solution", step: int | slice | None = -1, *, time: float | None = None) -> post.FormData:
        """Snapshots of ``name`` as a :class:`declib.post.FormData` (:func:`declib.post.load_form`).

        ``step`` picks snapshots (negative counts from the end, None reads all
        of them) and ``time`` the snapshot at a time. The snapshots of
        ``exact`` are those at which the exact solution is known, so its
        indices need not match those of ``solution``; ``time`` matches them.
        A steady velocity is saved once: pass ``step=None``.
        """
        return _post().load_form(self.h5_path, name, None if time is not None else step, time=time)

    def plot(self, name: str = "solution", step: int = -1, **kwargs):
        """Plot snapshot ``step`` of ``name`` with the :mod:`declib.post` plot for its dimension and degree.

        ``plot_1d`` in 1D, ``plot_scalar_2d`` / ``plot_vector_2d`` in 2D and
        ``plot_scalar_3d`` / ``plot_vector_3d`` in 3D (see
        :func:`declib.post.default_plot`); ``kwargs`` go to that function.
        A degree-1 form in 2D is drawn as the vector of a 1-form, except the
        flux velocity, drawn as the flux vector; pass ``kind`` to override.
        """
        data = self.form(name, step if self.times(name).size else None)
        return _post().default_plot(data)(data, -1, **self._plot_kwargs(name, data.dim, data.degree, kwargs))

    def animate(self, name: str = "solution", output: str | Path | None = None, **kwargs):
        """Animate the snapshots of ``name`` (:func:`declib.post.animate`), with the defaults of :meth:`plot`."""
        info = _post().list_forms(self.h5_path)[name]
        kwargs = self._plot_kwargs(name, self.mesh.dim, info["degree"], kwargs)
        return _post().animate(self.h5_path, name, output, **kwargs)

    @staticmethod
    def _plot_kwargs(name: str, dim: int, degree: int, kwargs: dict) -> dict:
        kwargs = dict(kwargs)
        if dim == 2 and degree == 1:
            # AdvectionModelDEC reads 1-forms in 2D as u.dx (see Problem::project), and
            # the flux velocity is the (n-1)-form i_X vol.
            kwargs.setdefault("kind", "n_minus_one_form" if name == "velocity" else "one_form")
        return kwargs
