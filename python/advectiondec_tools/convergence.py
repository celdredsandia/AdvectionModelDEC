"""Convergence studies: a base config on a sequence of grids (or steps), and the observed orders.

A study file is a sweep file (see :mod:`advectiondec_tools.sweep`) with a
``convergence`` block; the ``sweep`` axes, if any, give one study per
combination::

    name: rates_1d
    base: ../examples/translate_1d.yaml
    set: {time.method: ssprk104, time.cfl: 0.4, time.final_time: 0.5}
    sweep:
      discretization.reconstruction: [upwind, centered, weno3, weno5]
    convergence:
      cells: [16, 32, 64, 128]   # the levels: a count for every axis, or one list per level
      dt: [...]                  # optional: a fixed time step per level (or one for all)
      reference: auto            # exact | finest | auto (exact where the run knows it)
      expected:                  # optional: the order each study should reach
        discretization.reconstruction: {upwind: 1, centered: 2, weno3: 2, weno5: 4}
      tolerance: 0.25            # how far below the expected order still passes

Without ``dt`` the levels run at the config's CFL number, so space and
time are refined together; with a small fixed ``dt`` the study is spatial
only; with one ``cells`` entry and several ``dt`` it is temporal (orders
against dt). ``expected`` is a number, or maps a swept key's labels to
numbers.

Each level is an ordinary run directory, ``<dir>/<study>__cells-<N>``.
:func:`analyze` takes each level's errors in L1, L2 and L∞ from its C++
diagnostics at the final time; where the exact solution is unknown there
(``reference: finest`` or ``auto``), it measures them against the finest
level with :mod:`declib.post` (``restrict``, ``difference``, ``norms``),
which needs a primal-hosted form. The observed order between levels i and
i+1 is ``log(e_i / e_{i+1}) / log(h_i / h_{i+1})`` (dt for a temporal
study). :func:`write_convergence` writes ``convergence.h5``, read back by
:func:`read_convergence`; :func:`advectiondec_tools.plots.plot_convergence`
draws it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from advectiondec_tools.io import Run
from advectiondec_tools.sweep import MANIFEST, Sweep, SweepError, SweepRun, read_manifest, write_sweep

__all__ = [
    "Convergence",
    "Study",
    "analyze",
    "load_study",
    "read_convergence",
    "write_convergence",
    "write_study",
]

FORMAT = "advectiondec-convergence"
VERSION = 1
CONVERGENCE = "convergence.h5"
NORMS = ("l1", "l2", "linf")


@dataclass
class StudySpec:
    """The ``convergence`` block of a study file."""

    cells: list[Any]
    dt: list[float] | None = None
    reference: str = "auto"
    expected: Any = None
    tolerance: float = 0.25

    @classmethod
    def from_dict(cls, d: Any) -> StudySpec:
        if not isinstance(d, dict):
            raise SweepError("convergence: expected a mapping with 'cells'")
        unknown = set(d) - {"cells", "dt", "reference", "expected", "tolerance"}
        if unknown:
            raise SweepError(f"convergence: unknown key(s) {', '.join(sorted(unknown))} "
                             "(allowed: cells, dt, expected, reference, tolerance)")
        cells = d.get("cells")
        if not isinstance(cells, list) or not cells:
            raise SweepError("convergence.cells: expected a list of levels")
        dt = d.get("dt")
        if dt is not None and not isinstance(dt, list):
            dt = [dt]
        n = max(len(cells), len(dt or []))
        if len(cells) not in (1, n) or (dt is not None and len(dt) not in (1, n)):
            raise SweepError("convergence: cells and dt need the same number of levels (or one entry)")
        if n < 2:
            raise SweepError("convergence: needs at least two levels")
        cells = cells * n if len(cells) == 1 else cells
        dt = (dt * n if len(dt) == 1 else dt) if dt is not None else None
        reference = d.get("reference", "auto")
        if reference not in ("auto", "exact", "finest"):
            raise SweepError(f"convergence.reference: '{reference}' is not one of auto, exact, finest")
        return cls(cells, dt, reference, d.get("expected"), float(d.get("tolerance", 0.25)))

    @property
    def temporal(self) -> bool:
        """Whether the grid is the same on every level (orders against dt)."""
        return all(c == self.cells[0] for c in self.cells)

    def level_axis(self) -> dict[str, list]:
        """The zip group that adds the levels to a sweep: the key that varies first, for the names."""
        if self.temporal:
            if self.dt is None or len(set(self.dt)) != len(self.dt):
                raise SweepError("convergence: a study on one grid needs a different dt on every level")
            return {"time.dt": self.dt, "mesh.cells": self.cells}
        axis: dict[str, list] = {"mesh.cells": self.cells}
        if self.dt is not None:
            axis["time.dt"] = self.dt
        return axis

    def expected_for(self, labels: dict[str, str]) -> float:
        """The expected order of the study with these option labels (NaN if not given)."""
        e = self.expected
        if e is None:
            return math.nan
        if isinstance(e, (int, float)) and not isinstance(e, bool):
            return float(e)
        if isinstance(e, dict):
            for key, by_label in e.items():
                if isinstance(by_label, dict) and key in labels and labels[key] in by_label:
                    return float(by_label[labels[key]])
            return math.nan
        raise SweepError("convergence.expected: expected a number or a mapping key -> {label: order}")

    def to_dict(self) -> dict[str, Any]:
        return {"cells": self.cells, "dt": self.dt, "reference": self.reference, "expected": self.expected,
                "tolerance": self.tolerance}


def load_study(path: str | Path) -> tuple[Sweep, StudySpec]:
    """Read a study file: the sweep of every level of every study, and its ``convergence`` block."""
    import yaml

    path = Path(path)
    d = yaml.safe_load(path.read_text())
    if not isinstance(d, dict) or "convergence" not in d:
        raise SweepError(f"{path}: a study file needs a 'convergence' block")
    spec = StudySpec.from_dict(d["convergence"])
    d = {k: v for k, v in d.items() if k != "convergence"}
    sweep = dict(d.get("sweep") or {})
    zips = sweep.pop("zip", [])
    zips = zips if isinstance(zips, list) else [zips]
    sweep["zip"] = [*zips, spec.level_axis()]
    d["sweep"] = sweep
    return Sweep.from_dict(d, path.parent, path), spec


def write_study(path: str | Path, out: str | Path | None = None, *, force: bool = False) -> list[SweepRun]:
    """Write the level runs of a study file (as :func:`~advectiondec_tools.sweep.write_sweep`), with the study in the manifest."""
    import yaml

    sweep, spec = load_study(path)
    out = Path(out) if out is not None else Path("runs") / sweep.name
    runs = write_sweep(sweep, out, force=force)
    m = read_manifest(out)
    m["convergence"] = {**spec.to_dict(), "level_keys": list(spec.level_axis())}
    (out / MANIFEST).write_text(
        "# Written by advect-runs converge; the runner and the analysis read it.\n"
        + yaml.safe_dump(m, sort_keys=False, default_flow_style=None)
    )
    return runs


# --- analysis ------------------------------------------------------------------------------------


@dataclass
class Study:
    """One convergence study: its levels, their errors in each norm, and the observed orders."""

    name: str
    labels: dict[str, str]  # the study's options (swept keys other than the levels)
    cells: np.ndarray  # (levels, dim)
    h: np.ndarray  # largest cell width of each level
    dt: np.ndarray
    errors: dict[str, np.ndarray]  # norm -> (levels,), NaN where unknown
    reference: str  # "exact" or "finest"
    temporal: bool = False
    expected: float = math.nan
    tolerance: float = 0.25
    run_dirs: list[str] = field(default_factory=list)

    @property
    def x(self) -> np.ndarray:
        """What the orders are measured against: dt for a temporal study, h otherwise."""
        return self.dt if self.temporal else self.h

    def orders(self, norm: str = "l2") -> np.ndarray:
        """Observed orders between successive levels, (levels - 1,); NaN where an error is unknown."""
        e, x = self.errors[norm], self.x
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(e[:-1] / e[1:]) / np.log(x[:-1] / x[1:])

    def order(self, norm: str = "l2") -> float:
        """The observed order between the two finest levels with known errors."""
        o = self.orders(norm)
        o = o[np.isfinite(o)]
        return float(o[-1]) if o.size else math.nan

    @property
    def passed(self) -> bool | None:
        """Whether the L2 order reaches the expected order less the tolerance (None if none is expected)."""
        if math.isnan(self.expected):
            return None
        return self.order("l2") >= self.expected - self.tolerance


@dataclass
class Convergence:
    """The studies of one study directory."""

    name: str
    studies: list[Study]
    attrs: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Study:
        for s in self.studies:
            if s.name == name:
                return s
        raise KeyError(f"no study {name!r} (have: {', '.join(s.name for s in self.studies)})")

    def table(self, norm: str = "l2") -> str:
        """Each study's levels, errors and orders as text."""
        lines = []
        for s in self.studies:
            x = "dt" if s.temporal else "h"
            head = f"{s.name}  ({norm} error against the {'finest level' if s.reference == 'finest' else 'exact solution'}"
            if not math.isnan(s.expected):
                head += f"; expected order {s.expected:g}: {'ok' if s.passed else 'BELOW'}"
            lines.append(head + ")")
            lines.append(f"  {'cells':>12} {x:>10} {'error':>11} {'order':>6}")
            orders = s.orders(norm)
            for i in range(len(s.h)):
                cells = "x".join(str(int(c)) for c in s.cells[i])
                o = f"{orders[i - 1]:6.2f}" if i and np.isfinite(orders[i - 1]) else "     -"
                e = s.errors[norm][i]
                lines.append(f"  {cells:>12} {s.x[i]:10.3e} {e:11.3e} {o}" if np.isfinite(e)
                             else f"  {cells:>12} {s.x[i]:10.3e} {'-':>11} {o}")
        return "\n".join(lines)


def _finest_errors(levels: list[Run]) -> dict[str, np.ndarray]:
    """Errors of every level but the finest against the finest, with declib.post."""
    from advectiondec_tools.io import _post

    post = _post()
    fine = levels[-1].form("solution", step=-1)
    if fine.complex != "primal":
        raise ValueError(
            "errors against the finest level need a primal-hosted form (declib.post.restrict); use the other "
            "mesh.mapping, or a final time at which the exact solution is known"
        )
    out = {n: np.full(len(levels), np.nan) for n in NORMS}
    for i, run in enumerate(levels[:-1]):
        u = run.form("solution", step=-1)
        e = post.difference(u, post.restrict(fine, u.mesh))
        out["l2"][i] = post.norms(e, "l2")[0, 0]
        out["linf"][i] = post.norms(e, "max")[0, 0]
        try:
            out["l1"][i] = post.norms(e, "l1")[0, 0]
        except ValueError:  # a declib.post without the L1 norm
            pass
    return out


def analyze(directory: str | Path) -> Convergence:
    """The studies of a study directory written by :func:`write_study` and run by the batch runner."""
    directory = Path(directory)
    m = read_manifest(directory)
    if "convergence" not in m:
        raise ValueError(f"{directory} is a sweep, not a convergence study (no 'convergence' in {MANIFEST})")
    c = m["convergence"]
    spec = StudySpec(c["cells"], c.get("dt"), c.get("reference", "auto"), c.get("expected"), c.get("tolerance", 0.25))
    level_keys = c["level_keys"]
    groups: dict[str, list[dict]] = {}
    for r in m["runs"]:
        # The levels are the last axis of the sweep, so the last part of a run's name.
        study = r["name"].rsplit("__", 1)[0] if "__" in r["name"] else m["name"]
        groups.setdefault(study, []).append(r)

    studies = []
    for name, runs in groups.items():
        levels = [Run(directory / r["name"]) for r in runs]
        missing = [str(run.path) for run in levels if not run.complete]
        if missing:
            raise RuntimeError(f"study {name}: level run(s) not complete: {', '.join(missing)}")
        cells = np.array([run.config["mesh"]["cells"] for run in levels], dtype=float)
        lengths = np.array([run.config["mesh"]["lengths"] for run in levels], dtype=float)
        h = (lengths / cells).max(axis=1)
        diags = [run.diagnostics for run in levels]
        dt = np.array([d["dt"][-1] for d in diags])
        exact = {n: np.array([d[f"{n}_error"][-1] for d in diags]) for n in NORMS}
        use_finest = spec.reference == "finest" or (spec.reference == "auto" and not np.all(np.isfinite(exact["l2"])))
        if spec.reference == "exact" and not np.all(np.isfinite(exact["l2"])):
            raise ValueError(f"study {name}: the exact solution is unknown at the final time; use reference: finest")
        errors = _finest_errors(levels) if use_finest else exact
        labels = {k: v for k, v in runs[0]["labels"].items() if k not in level_keys}
        studies.append(Study(
            name=name, labels=labels, cells=cells, h=h, dt=dt, errors=errors,
            reference="finest" if use_finest else "exact", temporal=spec.temporal,
            expected=spec.expected_for(labels), tolerance=spec.tolerance,
            run_dirs=[r["name"] for r in runs],
        ))
    return Convergence(m["name"], studies, {"source": m.get("source")})


def write_convergence(conv: Convergence, path: str | Path) -> Path:
    """Write ``convergence.h5``: one group per study under ``/studies``."""
    import h5py

    path = Path(path)
    text = h5py.string_dtype()
    with h5py.File(path, "w") as f:
        f.attrs["format"] = FORMAT
        f.attrs["version"] = VERSION
        f.attrs["name"] = conv.name
        root = f.create_group("studies", track_order=True)
        for s in conv.studies:
            g = root.create_group(s.name)
            g.attrs["reference"] = s.reference
            g.attrs["temporal"] = s.temporal
            g.attrs["expected"] = s.expected
            g.attrs["tolerance"] = s.tolerance
            g.create_dataset("cells", data=s.cells.astype(np.int64))
            g.create_dataset("h", data=s.h)
            g.create_dataset("dt", data=s.dt)
            g.create_dataset("run_dir", data=s.run_dirs, dtype=text)
            for n in NORMS:
                g.create_dataset(f"{n}_error", data=s.errors[n])
                g.create_dataset(f"{n}_order", data=s.orders(n))
            lg = g.create_group("labels", track_order=True)
            for k, v in s.labels.items():
                lg.attrs[k] = v
    return path


def read_convergence(path: str | Path) -> Convergence:
    """Read ``convergence.h5`` (or the study directory holding it)."""
    import h5py

    path = Path(path)
    if path.is_dir():
        path = path / CONVERGENCE
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != FORMAT:
            raise ValueError(f"{path} is not an AdvectionModelDEC convergence file")
        studies = []
        for name, g in f["studies"].items():
            studies.append(Study(
                name=name,
                labels={k: str(v) for k, v in g["labels"].attrs.items()},
                cells=g["cells"][()].astype(float),
                h=g["h"][()],
                dt=g["dt"][()],
                errors={n: g[f"{n}_error"][()] for n in NORMS},
                reference=str(g.attrs["reference"]),
                temporal=bool(g.attrs["temporal"]),
                expected=float(g.attrs["expected"]),
                tolerance=float(g.attrs["tolerance"]),
                run_dirs=[s.decode() if isinstance(s, bytes) else str(s) for s in g["run_dir"][()]],
            ))
        return Convergence(str(f.attrs["name"]), studies, dict(f.attrs))
