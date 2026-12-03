"""Readers for the run directories written by ``advect``.

A run directory holds ``config.yaml`` (the resolved config),
``diagnostics.csv`` (one row per diagnostics step) and ``snapshots.h5``
(cochain values per DMStag stratum, see ``include/advectiondec/output.hpp``).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def read_config(run_dir: str | Path) -> dict[str, Any]:
    """The resolved config of a run, as a nested dict."""
    import yaml

    with open(Path(run_dir) / "config.yaml") as f:
        return yaml.safe_load(f)


def read_diagnostics(run_dir: str | Path) -> dict[str, np.ndarray]:
    """The diagnostics time series as one float array per column.

    Values the run could not compute (for example the error when the exact
    solution is unknown at that time) are NaN.
    """
    with open(Path(run_dir) / "diagnostics.csv", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    columns: dict[str, np.ndarray] = {}
    for j, name in enumerate(header):
        columns[name] = np.array([float(r[j]) if r[j] != "" else np.nan for r in body])
    return columns


@dataclass
class Run:
    """A run directory: its config, diagnostics and snapshots."""

    path: Path

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @property
    def config(self) -> dict[str, Any]:
        """The resolved config."""
        return read_config(self.path)

    @property
    def diagnostics(self) -> dict[str, np.ndarray]:
        """The diagnostics time series."""
        return read_diagnostics(self.path)

    def snapshot_times(self) -> list[float]:
        """Times of the snapshots, in order."""
        import h5py

        with h5py.File(self.path / "snapshots.h5", "r") as f:
            groups = sorted(f["snapshots"].keys())
            return [float(f["snapshots"][g].attrs["time"]) for g in groups]

    def snapshot(self, index: int, which: str = "solution") -> dict[str, np.ndarray]:
        """Cochain values of snapshot ``index`` per stratum.

        ``which`` is ``"solution"`` or ``"exact"``. Arrays are indexed by
        element, slowest axis first (shape (Nz, Ny, Nx) in 3D), with the
        trailing padding entry of periodic grids removed.
        """
        import h5py

        cells = [int(c) for c in self.config["mesh"]["cells"]]
        shape = tuple(reversed(cells))
        with h5py.File(self.path / "snapshots.h5", "r") as f:
            group = f["snapshots"][f"{index:06d}"][which]
            return {name: np.asarray(group[name])[tuple(slice(0, n) for n in shape)] for name in group}
