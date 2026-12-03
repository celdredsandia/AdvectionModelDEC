"""Readers for the run directories written by ``advect``.

A run directory holds ``config.yaml`` (the resolved config) and ``run.h5``,
a DecLib++ ``CheckpointFile`` (layout version 1, documented in
``declib/io/checkpoint.hpp``) with the mesh ``mesh``, the time series
``solution`` and ``exact``, the velocity ``velocity``, and the diagnostics
in the group ``/diagnostics`` (see ``include/advectiondec/output.hpp``).

The functions taking an ``h5py.File`` read any CheckpointFile, not only
run directories.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: The axes ("x", "y", "z") each CheckpointFile stratum dataset extends along.
STRATUM_AXES: dict[str, str] = {
    "vertex": "",
    "edge_x": "x",
    "edge_y": "y",
    "edge_z": "z",
    "face_xy": "xy",
    "face_xz": "xz",
    "face_yz": "yz",
    "element": "xyz",
}


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def read_config(run_dir: str | Path) -> dict[str, Any]:
    """The resolved config of a run, as a nested dict."""
    import yaml

    with open(Path(run_dir) / "config.yaml") as f:
        return yaml.safe_load(f)


def read_mesh(h5: Any, name: str = "mesh") -> dict[str, Any]:
    """The attributes of the mesh ``name`` of an open CheckpointFile.

    Strings are decoded, ``cells``, ``lengths`` and ``origin`` are lists, and
    ``boundary`` is a list with one entry per axis.
    """
    attrs = h5["meshes"][name].attrs
    mesh: dict[str, Any] = {}
    for key, value in attrs.items():
        if isinstance(value, np.ndarray):
            mesh[key] = value.tolist()
        elif isinstance(value, (bytes, np.bytes_, str)):
            mesh[key] = _text(value)
        else:
            mesh[key] = value.item() if hasattr(value, "item") else value
    mesh["boundary"] = mesh["boundary"].split(",")
    return mesh


def form_times(h5: Any, name: str) -> list[float]:
    """Times of the steps of the form ``name``; empty for a form saved once."""
    group = h5["forms"][name]
    return np.asarray(group["time"])[:, 0].tolist() if "time" in group else []


def read_form(h5: Any, name: str, step: int | None = -1) -> dict[str, np.ndarray]:
    """Cochain values of the form ``name`` of an open CheckpointFile, per stratum.

    Keys are the stratum names (``vertex``, ``edge_x``, ..., ``element``).
    Each array has shape (Nz, Ny, Nx) in 3D, (Ny, Nx) in 2D and (Nx,) in 1D,
    one entry per cell (slowest axis first), followed by the fiber rank when
    it is above 1. The plane the file repeats on periodic axes is dropped,
    and on non-periodic axes a stratum keeps its N+1 planes.

    ``step`` picks a step of a time series (negative counts from the end) and
    is ignored for a form saved once.
    """
    group = h5["forms"][name]
    mesh = read_mesh(h5, _text(group.attrs["mesh"]))
    dim = int(mesh["dim"])
    series = "time" in group
    out: dict[str, np.ndarray] = {}
    for stratum, extends in STRATUM_AXES.items():
        if stratum not in group:
            continue
        data = group[stratum]
        values = np.asarray(data[step] if series else data[()])
        index: list[slice] = []
        for a in reversed(range(dim)):  # dataset axes are z, y, x
            axis = "xyz"[a]
            n = int(mesh["cells"][a])
            periodic = mesh["boundary"][a] == "periodic"
            index.append(slice(0, n) if axis in extends or periodic else slice(0, n + 1))
        out[stratum] = values[tuple(index)]
    return out


def read_diagnostics(run_dir: str | Path) -> dict[str, np.ndarray]:
    """The diagnostics time series of a run, one float array per column.

    Values the run could not compute (for example the error when the exact
    solution is unknown at that time) are NaN.
    """
    import h5py

    with h5py.File(Path(run_dir) / "run.h5", "r") as f:
        return {name: np.asarray(d)[:, 0] for name, d in f["diagnostics"].items()}


@dataclass
class Run:
    """A run directory: its config, mesh, diagnostics and snapshots."""

    path: Path

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @property
    def h5_path(self) -> Path:
        """The run's CheckpointFile, ``run.h5``."""
        return self.path / "run.h5"

    def _open(self) -> Any:
        import h5py

        return h5py.File(self.h5_path, "r")

    @property
    def config(self) -> dict[str, Any]:
        """The resolved config."""
        return read_config(self.path)

    @property
    def mesh(self) -> dict[str, Any]:
        """The mesh attributes (see read_mesh())."""
        with self._open() as f:
            return read_mesh(f)

    @property
    def diagnostics(self) -> dict[str, np.ndarray]:
        """The diagnostics time series."""
        return read_diagnostics(self.path)

    def forms(self) -> list[str]:
        """Names of the saved forms."""
        with self._open() as f:
            return sorted(f["forms"].keys())

    def snapshot_times(self, which: str = "solution") -> list[float]:
        """Times of the snapshots of ``which``, in order."""
        with self._open() as f:
            return form_times(f, which)

    def snapshot(self, index: int = -1, which: str = "solution") -> dict[str, np.ndarray]:
        """Cochain values of snapshot ``index`` of ``which``, per stratum (see read_form()).

        ``which`` is ``"solution"``, ``"exact"`` or ``"velocity"``. The
        snapshots of ``exact`` are those at which the exact solution is
        known, so its indices need not match those of ``solution``.
        """
        with self._open() as f:
            return read_form(f, which, index)
