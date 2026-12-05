"""The summary of a set of runs: their options and their first and last diagnostics, in one table.

:func:`write_summary` collects every run of a sweep (or any list of runs)
into an HDF5 file, ``summary.h5`` in the sweep directory, with one entry
per run in each dataset:

- ``name``, ``status`` (``complete``, ``incomplete`` or ``missing``) and
  ``run_dir`` (relative to the summary file): strings;
- ``steps``, ``ranks``, ``nonlinear_iterations``, ``linear_iterations``
  (-1 where unknown) and ``wall_time`` (seconds, NaN where unknown);
- ``params/<dotted key>``: the swept options, numbers where every option is
  a number, otherwise the option labels (strings);
- ``initial/<column>`` and ``final/<column>``: the first and last rows of
  the run's diagnostics (``l2_error``, ``mass``, ``undershoot``, ...; see
  ``include/advectiondec/output.hpp``), NaN where unknown. Runs of
  bundle-valued forms add the per-component errors ``l2_error_fiber0``,
  ...; runs without them hold NaN there.

:func:`read_summary` reads it back as a :class:`Summary`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from advectiondec_tools.io import read_diagnostics, read_run_info
from advectiondec_tools.runner import RunSpec, find_runs
from advectiondec_tools.sweep import read_manifest

__all__ = ["Summary", "read_summary", "write_summary"]

FORMAT = "advectiondec-summary"
VERSION = 1
SUMMARY = "summary.h5"
COLUMNS = ("step", "time", "dt", "l1_error", "l2_error", "linf_error", "l2_norm", "mass", "min", "max",
           "undershoot", "overshoot", "boundary_flux")
INT_INFO = ("steps", "ranks", "nonlinear_iterations", "linear_iterations")


@dataclass
class Summary:
    """A summary table: one entry per run in every array."""

    name: list[str]
    status: list[str]
    run_dir: list[str]
    info: dict[str, np.ndarray]  # steps, ranks, wall_time, nonlinear_iterations, linear_iterations
    params: dict[str, np.ndarray]
    initial: dict[str, np.ndarray]
    final: dict[str, np.ndarray]
    attrs: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.name)

    def columns(self) -> dict[str, np.ndarray]:
        """Every column, flat: ``name``, ``status``, the params, the info, ``initial.<c>`` and ``final.<c>``."""
        cols: dict[str, np.ndarray] = {"name": np.array(self.name, dtype=object),
                                       "status": np.array(self.status, dtype=object)}
        cols.update(self.params)
        cols.update(self.info)
        cols.update({f"initial.{k}": v for k, v in self.initial.items()})
        cols.update({f"final.{k}": v for k, v in self.final.items()})
        return cols

    def to_pandas(self):
        """The table as a ``pandas.DataFrame`` indexed by run name (needs pandas)."""
        import pandas as pd

        cols = self.columns()
        return pd.DataFrame({k: v for k, v in cols.items() if k != "name"}, index=pd.Index(self.name, name="name"))

    def table(self, columns: Sequence[str] | None = None) -> str:
        """The table as aligned text; ``columns`` defaults to the params, status, steps, wall time and errors."""
        cols = self.columns()
        if columns is None:
            columns = [*self.params, "status", "steps", "wall_time", "final.l2_error", "final.linf_error",
                       "final.undershoot", "final.overshoot"]
            columns = [c for c in columns if c in cols and not _all_nan(cols[c])]
        unknown = [c for c in columns if c not in cols]
        if unknown:
            raise KeyError(f"no column(s) {', '.join(unknown)} (have: {', '.join(cols)})")
        header = ["name", *columns]
        rows = [[self.name[i], *(_cell(cols[c][i]) for c in columns)] for i in range(len(self))]
        widths = [max(len(h), *(len(r[j]) for r in rows)) if rows else len(h) for j, h in enumerate(header)]
        lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths))]
        lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
        return "\n".join(lines)


def _all_nan(v: np.ndarray) -> bool:
    return v.dtype.kind == "f" and bool(np.all(np.isnan(v)))


def _cell(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        if math.isnan(v):
            return "-"
        return f"{v:.3e}" if v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e4) else f"{v:.4g}"
    if isinstance(v, (int, np.integer)):
        return "-" if v < 0 else str(v)
    return str(v)


def _param_array(values: list[Any], labels: list[str]) -> np.ndarray:
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return np.array(values, dtype=float)
    return np.array(labels, dtype=object)


def write_summary(
    runs: str | Path | Sequence[RunSpec],
    path: str | Path | None = None,
) -> Path:
    """Write the summary of ``runs`` (a sweep directory, or run specs) to ``path``; returns the path.

    For a sweep directory ``path`` defaults to ``<dir>/summary.h5`` and the
    swept options come from its manifest; for a list of specs, ``path`` is
    required and the params are empty unless the specs share a sweep.
    """
    import h5py

    manifest = None
    if isinstance(runs, (str, Path)):
        directory = Path(runs)
        specs = find_runs([directory])
        try:
            manifest = read_manifest(directory)
        except FileNotFoundError:
            pass
        path = Path(path) if path is not None else directory / SUMMARY
    else:
        specs = list(runs)
        if path is None:
            raise ValueError("write_summary needs a path for a list of runs")
        path = Path(path)
        dirs = {s.sweep_dir for s in specs}
        if len(dirs) == 1 and None not in dirs:
            manifest = read_manifest(dirs.pop())

    by_name = {r["name"]: r for r in manifest["runs"]} if manifest else {}
    keys = manifest["keys"] if manifest else []
    n = len(specs)
    status, info = [], {k: np.full(n, -1, dtype=np.int64) for k in INT_INFO}
    info["wall_time"] = np.full(n, np.nan)
    initial = {c: np.full(n, np.nan) for c in COLUMNS}
    final = {c: np.full(n, np.nan) for c in COLUMNS}
    for i, spec in enumerate(specs):
        attrs = read_run_info(spec.run_dir)
        try:
            diag = read_diagnostics(spec.run_dir)
        except (OSError, KeyError):
            diag = {}
        status.append("complete" if attrs["complete"] else "incomplete" if diag else "missing")
        for k in info:
            if k in attrs:
                info[k][i] = attrs[k]
        for c in diag:
            if c not in initial:  # per-component columns of bundle-valued runs
                initial[c], final[c] = np.full(n, np.nan), np.full(n, np.nan)
            if len(diag[c]):
                initial[c][i] = diag[c][0]
                final[c][i] = diag[c][-1]
    order = [*COLUMNS, *sorted(c for c in initial if c not in COLUMNS)]
    initial, final = {c: initial[c] for c in order}, {c: final[c] for c in order}

    path.parent.mkdir(parents=True, exist_ok=True)
    text = h5py.string_dtype()
    with h5py.File(path, "w") as f:
        f.attrs["format"] = FORMAT
        f.attrs["version"] = VERSION
        if manifest:
            f.attrs["sweep"] = manifest["name"]
        f.create_dataset("name", data=[s.name for s in specs], dtype=text)
        f.create_dataset("status", data=status, dtype=text)
        rel = [_relative(s.run_dir, path.parent) for s in specs]
        f.create_dataset("run_dir", data=rel, dtype=text)
        for k, v in info.items():
            f.create_dataset(k, data=v)
        g = f.create_group("params", track_order=True)
        for key in keys:
            values = [by_name.get(s.name, {}).get("params", {}).get(key) for s in specs]
            labels = [str(by_name.get(s.name, {}).get("labels", {}).get(key, "")) for s in specs]
            arr = _param_array(values, labels)
            g.create_dataset(key, data=arr, dtype=text if arr.dtype == object else None)
        for group, data in (("initial", initial), ("final", final)):
            g = f.create_group(group, track_order=True)
            for c, v in data.items():
                g.create_dataset(c, data=v)
    return path


def _relative(p: Path, root: Path) -> str:
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(p.resolve())


def read_summary(path: str | Path) -> Summary:
    """Read a summary file written by :func:`write_summary` (or a sweep directory holding one)."""
    import h5py

    path = Path(path)
    if path.is_dir():
        path = path / SUMMARY
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != FORMAT:
            raise ValueError(f"{path} is not an AdvectionModelDEC summary")
        if int(f.attrs["version"]) > VERSION:
            raise ValueError(f"{path} has summary version {f.attrs['version']}; this reader knows {VERSION}")

        def strings(d):
            return [s.decode() if isinstance(s, bytes) else str(s) for s in d[()]]

        def array(d):
            return np.array(strings(d), dtype=object) if d.dtype.kind in "OS" else d[()]

        return Summary(
            name=strings(f["name"]),
            status=strings(f["status"]),
            run_dir=strings(f["run_dir"]),
            info={k: f[k][()] for k in (*INT_INFO, "wall_time")},
            params={k: array(d) for k, d in f["params"].items()},
            initial={k: d[()] for k, d in f["initial"].items()},
            final={k: d[()] for k, d in f["final"].items()},
            attrs=dict(f.attrs),
        )
