"""``advect-runs``: check configs, generate sweeps, run them and summarize them.

::

    advect-runs check CONFIG...                  # validate (add --advect to also ask the C++ reader)
    advect-runs sweep SWEEP.yaml [-o DIR]        # write DIR/<run>/input.yaml and DIR/sweep.yaml
    advect-runs run PATH... [-j N] [--ranks N]   # run what is not complete, then write summary.h5
    advect-runs summary DIR [--columns ...]      # (re)write DIR/summary.h5 and print the table

``run`` takes sweep directories, run directories, directories holding them,
or config files. Arguments after ``--`` go to every ``advect`` as PETSc
options (``-- -time_ksp_monitor``).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

from advectiondec_tools.config import ConfigError, load_config
from advectiondec_tools.runner import find_advect, find_runs, run_all
from advectiondec_tools.summary import read_summary, write_summary
from advectiondec_tools.sweep import SweepError, write_sweep


def _check(args) -> int:
    advect = find_advect(args.advect) if args.advect else None
    bad = 0
    for path in args.configs:
        try:
            c = load_config(path)
        except (ConfigError, OSError) as e:
            print(f"{path}: {e}")
            bad += 1
            continue
        if advect:
            r = subprocess.run([str(advect), "--check", str(path)], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"{path}: valid here, but advect says: {r.stderr.strip()}")
                bad += 1
                continue
            if yaml.safe_load(r.stdout) != c.to_dict():
                print(f"{path}: advect resolves it differently (the Python schema has drifted from the C++ reader)")
                bad += 1
                continue
        print(f"{path}: ok ({c.name})")
    return 1 if bad else 0


def _sweep(args) -> int:
    try:
        runs = write_sweep(args.sweep, args.output, force=args.force)
    except (SweepError, ConfigError) as e:
        print(f"{args.sweep}: {e}", file=sys.stderr)
        return 1
    out = Path(args.output) if args.output else Path(runs[0].config.output.directory).parent
    print(f"{len(runs)} run(s) in {out}")
    for r in runs:
        print(f"  {r.name}")
    return 0


def _run(args) -> int:
    specs = find_runs(args.paths)
    if not specs:
        print("no runs found", file=sys.stderr)
        return 1
    outcomes = run_all(
        specs,
        args.advect,
        jobs=args.jobs,
        ranks=args.ranks,
        mpiexec=args.mpiexec,
        always_mpiexec=args.always_mpiexec,
        petsc_args=args.petsc,
        force=args.force,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        for d in sorted({s.sweep_dir for s in specs if s.sweep_dir is not None}):
            print(f"summary: {write_summary(d)}")
        if args.summary:
            print(f"summary: {write_summary(specs, args.summary)}")
    failed = [o for o in outcomes if o.status == "failed"]
    counts = {k: sum(o.status == k for o in outcomes) for k in ("complete", "skipped", "failed")}
    print(f"{counts['complete']} ran, {counts['skipped']} skipped, {counts['failed']} failed")
    return 1 if failed else 0


def _summary(args) -> int:
    path = write_summary(args.directory, args.output) if not args.no_write else Path(args.directory)
    s = read_summary(path)
    print(s.table(args.columns))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    petsc: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, petsc = argv[:i], argv[i + 1 :]

    parser = argparse.ArgumentParser(prog="advect-runs", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="validate configs")
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("--advect", help="also check with this advect executable (advect --check)")
    p.set_defaults(func=_check)

    p = sub.add_parser("sweep", help="write the run configs of a sweep file")
    p.add_argument("sweep", type=Path)
    p.add_argument("-o", "--output", type=Path, help="sweep directory (default runs/<sweep name>)")
    p.add_argument("--force", action="store_true", help="replace inputs whose config changed")
    p.set_defaults(func=_sweep)

    p = sub.add_parser("run", help="run what is not complete, then write the summaries")
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("-j", "--jobs", type=int, default=1, help="runs at a time (default 1)")
    p.add_argument("--ranks", type=int, help="MPI ranks per run (default: each config's run.ranks)")
    p.add_argument("--mpiexec", default="mpiexec", help="MPI launcher, with its flags (default mpiexec)")
    p.add_argument("--always-mpiexec", action="store_true", help="use the launcher for 1-rank runs too")
    p.add_argument("--advect", help="the advect executable (default $ADVECT, then advect on PATH)")
    p.add_argument("--force", action="store_true", help="rerun complete runs too")
    p.add_argument("--timeout", type=float, help="seconds before a run is stopped")
    p.add_argument("--summary", type=Path, help="also write a summary of all the runs here")
    p.add_argument("-n", "--dry-run", action="store_true", help="print the commands only")
    p.set_defaults(func=_run)

    p = sub.add_parser("summary", help="write and print the summary of a sweep directory")
    p.add_argument("directory", type=Path)
    p.add_argument("-o", "--output", type=Path, help="summary file (default <directory>/summary.h5)")
    p.add_argument("--columns", nargs="+", help="columns to print (default: params, status, steps, errors)")
    p.add_argument("--no-write", action="store_true", help="print an existing summary without rewriting it")
    p.set_defaults(func=_summary)

    args = parser.parse_args(argv)
    args.petsc = petsc
    try:
        return args.func(args)
    except (FileNotFoundError, ConfigError, SweepError) as e:
        print(f"advect-runs: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
