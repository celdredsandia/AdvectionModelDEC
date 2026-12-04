"""The batch runner: launch ``advect`` for many configs, skipping finished runs.

A run is a config file and a run directory. :func:`find_runs` gets them
from a sweep directory (its manifest ``sweep.yaml``), a run directory (its
``input.yaml``), a directory holding run directories, or config files
(whose ``output.directory`` is the run directory). :func:`run_all`
launches each one as ``[mpiexec -n <ranks>] advect <config> --output <dir>``
with its output in ``<dir>/advect.log``, a few at a time, and skips runs
that are complete: a ``run.h5`` marked complete by a run of the same config.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import yaml

from advectiondec_tools.config import Config, load_config
from advectiondec_tools.io import read_run_info
from advectiondec_tools.sweep import INPUT, MANIFEST, read_manifest

__all__ = ["RunOutcome", "RunSpec", "find_advect", "find_runs", "is_complete", "run_all"]

LOG = "advect.log"


@dataclass
class RunSpec:
    """One run: the config to give ``advect`` and the directory it writes."""

    name: str
    config_path: Path
    run_dir: Path
    sweep_dir: Path | None = None  # the sweep directory it belongs to, if any

    @property
    def config(self) -> Config:
        return load_config(self.config_path)


@dataclass
class RunOutcome:
    """What happened to a run: ``complete`` (ran now), ``skipped`` (already complete) or ``failed``."""

    spec: RunSpec
    status: str
    returncode: int | None = None
    seconds: float = 0.0
    message: str = ""


def find_runs(paths: Sequence[str | Path]) -> list[RunSpec]:
    """The runs named by ``paths`` (see the module docstring), each once, in order."""
    specs: list[RunSpec] = []
    for p in map(Path, paths):
        if p.is_dir() and (p / MANIFEST).exists():
            m = read_manifest(p)
            specs += [RunSpec(r["name"], p / r["name"] / INPUT, p / r["name"], p) for r in m["runs"]]
        elif p.is_dir() and (p / INPUT).exists():
            specs.append(RunSpec(p.name, p / INPUT, p, _sweep_of(p)))
        elif p.is_dir():
            found = sorted({q.parent for q in p.rglob(MANIFEST)})
            for d in found:
                specs += find_runs([d])
            inside = tuple(found)
            for q in sorted(p.rglob(INPUT)):
                if not any(d in q.parents for d in inside):
                    specs.append(RunSpec(q.parent.name, q, q.parent, _sweep_of(q.parent)))
        elif p.is_file():
            c = load_config(p)
            specs.append(RunSpec(c.name, p, Path(c.output.directory)))
        else:
            raise FileNotFoundError(f"{p}: no such config file or run directory")
    seen, unique = set(), []
    for s in specs:
        key = s.run_dir.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def _sweep_of(run_dir: Path) -> Path | None:
    """The sweep directory whose manifest lists ``run_dir``, if its parent is one."""
    parent = run_dir.parent
    if not (parent / MANIFEST).exists():
        return None
    return parent if any(r["name"] == run_dir.name for r in read_manifest(parent)["runs"]) else None


def _comparable(d: dict) -> dict:
    # What a run's results depend on: not where it was written or how many ranks ran it.
    d = dict(d)
    d["output"] = {k: v for k, v in d["output"].items() if k != "directory"}
    d["run"] = {k: v for k, v in d["run"].items() if k != "ranks"}
    return d


def is_complete(spec: RunSpec) -> bool:
    """Whether ``spec`` has finished: ``run.h5`` is marked complete and ``config.yaml`` matches the config."""
    if not read_run_info(spec.run_dir)["complete"]:
        return False
    try:
        done = Config.from_dict(yaml.safe_load((spec.run_dir / "config.yaml").read_text()))
    except Exception:  # missing or unreadable: not a run of this config
        return False
    return _comparable(done.to_dict()) == _comparable(spec.config.to_dict())


def find_advect(advect: str | Path | None = None) -> Path:
    """The ``advect`` executable: ``advect``, else ``$ADVECT``, else ``advect`` on ``PATH``."""
    candidate = advect or os.environ.get("ADVECT") or shutil.which("advect")
    if not candidate or not Path(candidate).is_file():
        raise FileNotFoundError(
            "cannot find the advect executable: pass --advect PATH (for example build/advect) or set ADVECT"
        )
    return Path(candidate).resolve()


def command(
    spec: RunSpec,
    advect: Path,
    *,
    ranks: int | None = None,
    mpiexec: str = "mpiexec",
    always_mpiexec: bool = False,
    petsc_args: Sequence[str] = (),
) -> list[str]:
    """The command line that runs ``spec``: under ``mpiexec -n <ranks>`` when ranks > 1."""
    n = ranks or spec.config.run.ranks
    cmd = [*shlex.split(mpiexec), "-n", str(n)] if n > 1 or always_mpiexec else []
    return cmd + [str(advect), str(spec.config_path), "--output", str(spec.run_dir), *petsc_args]


def run_all(
    specs: Sequence[RunSpec],
    advect: str | Path | None = None,
    *,
    jobs: int = 1,
    ranks: int | None = None,
    mpiexec: str = "mpiexec",
    always_mpiexec: bool = False,
    petsc_args: Sequence[str] = (),
    force: bool = False,
    timeout: float | None = None,
    dry_run: bool = False,
    report: Callable[[str], None] | None = print,
) -> list[RunOutcome]:
    """Run every spec that is not complete (all of them with ``force``), ``jobs`` at a time.

    ``ranks`` overrides each config's ``run.ranks``. A failed run does not
    stop the others; its outcome says so and its log is ``<run dir>/advect.log``.
    ``dry_run`` reports the commands without running them.
    """
    exe = find_advect(advect) if not dry_run else Path(advect or os.environ.get("ADVECT") or "advect")
    total = len(specs)
    done = 0
    lock = threading.Lock()

    def say(text: str):
        if report:
            report(text)

    def one(spec: RunSpec) -> RunOutcome:
        nonlocal done
        if not force and is_complete(spec):
            outcome = RunOutcome(spec, "skipped", message="already complete")
        else:
            cmd = command(spec, exe, ranks=ranks, mpiexec=mpiexec, always_mpiexec=always_mpiexec, petsc_args=petsc_args)
            if dry_run:
                outcome = RunOutcome(spec, "skipped", message=shlex.join(cmd))
            else:
                spec.run_dir.mkdir(parents=True, exist_ok=True)
                start = time.perf_counter()
                with open(spec.run_dir / LOG, "w") as log:
                    log.write(f"$ {shlex.join(cmd)}\n")
                    log.flush()
                    try:
                        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
                        msg = ""
                    except subprocess.TimeoutExpired:
                        rc, msg = None, f"timed out after {timeout} s"
                    except OSError as e:
                        rc, msg = None, str(e)
                seconds = time.perf_counter() - start
                if rc == 0 and read_run_info(spec.run_dir)["complete"]:
                    outcome = RunOutcome(spec, "complete", rc, seconds)
                else:
                    tail = _tail(spec.run_dir / LOG)
                    outcome = RunOutcome(spec, "failed", rc, seconds, msg or tail)
        detail = {
            "complete": f"done in {outcome.seconds:.1f} s",
            "skipped": outcome.message,
            "failed": f"FAILED (exit {outcome.returncode}): {outcome.message}; see {spec.run_dir / LOG}",
        }[outcome.status]
        with lock:
            done += 1
            say(f"[{done}/{total}] {spec.name}: {detail}")
        return outcome

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(one, specs))


def _tail(path: Path) -> str:
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
    except OSError:
        return ""
    return lines[-1][:200] if lines else ""


