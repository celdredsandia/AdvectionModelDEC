"""The batch runner and the summary: with a stand-in for advect, then with the real one."""

import shutil

import numpy as np
import pytest
import yaml
from conftest import REPO

from advectiondec_tools import cli
from advectiondec_tools.runner import command, find_runs, is_complete, run_all
from advectiondec_tools.summary import read_summary, write_summary
from advectiondec_tools.sweep import Sweep, write_sweep

BASE = {"name": "t", "mesh": {"dim": 1, "cells": [16]}, "time": {"final_time": 0.25}}


def make_sweep(tmp_path, spec=None, base=BASE, **extra):
    s = Sweep.from_dict({"name": "s", "base": base, "sweep": spec or {"mesh.cells": [8, 16, 32]}, **extra})
    out = tmp_path / "runs"
    write_sweep(s, out)
    return out


def test_finds_runs_from_sweeps_run_directories_and_configs(tmp_path):
    out = make_sweep(tmp_path)
    specs = find_runs([out])
    assert [s.name for s in specs] == ["cells-8", "cells-16", "cells-32"]
    assert all(s.sweep_dir == out for s in specs)
    one = find_runs([out / "cells-16"])
    assert one[0].name == "cells-16" and one[0].sweep_dir == out
    assert [s.name for s in find_runs([tmp_path])] == ["cells-8", "cells-16", "cells-32"]
    assert len(find_runs([out, out / "cells-8"])) == 3  # each run once
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({**BASE, "output": {"directory": str(tmp_path / "single")}}))
    (spec,) = find_runs([cfg])
    assert spec.run_dir == tmp_path / "single" and spec.config_path == cfg
    with pytest.raises(FileNotFoundError):
        find_runs([tmp_path / "nothing"])


def test_command_lines(tmp_path):
    out = make_sweep(tmp_path, base={**BASE, "run": {"ranks": 3}})
    spec = find_runs([out])[0]
    cmd = command(spec, tmp_path / "advect", mpiexec="mpiexec --oversubscribe", petsc_args=["-ksp_view"])
    assert cmd[:4] == ["mpiexec", "--oversubscribe", "-n", "3"]
    assert cmd[4:] == [str(tmp_path / "advect"), str(spec.config_path), "--output", str(spec.run_dir), "-ksp_view"]
    assert command(spec, tmp_path / "advect", ranks=1)[0] == str(tmp_path / "advect")
    assert command(spec, tmp_path / "advect", ranks=1, always_mpiexec=True)[:3] == ["mpiexec", "-n", "1"]


def test_runs_skips_complete_reruns_changed_and_reports_failures(tmp_path, fake_advect):
    spec = {"mesh.cells": [8, 16], "name": {"ok": "s", "fail": "fail", "incomplete": "incomplete"}}
    out = make_sweep(tmp_path, spec)
    specs = find_runs([out])
    outcomes = run_all(specs, fake_advect, jobs=3, report=None, petsc_args=["-foo", "1"])
    status = {o.spec.name: o.status for o in outcomes}
    assert status == {"cells-8__name-ok": "complete", "cells-8__name-fail": "failed",
                      "cells-8__name-incomplete": "failed", "cells-16__name-ok": "complete",
                      "cells-16__name-fail": "failed", "cells-16__name-incomplete": "failed"}
    failed = next(o for o in outcomes if o.spec.name == "cells-8__name-fail")
    assert failed.returncode == 3 and "something went wrong" in failed.message
    log = (out / "cells-8__name-ok" / "advect.log").read_text()
    assert log.startswith("$ ") and "-foo 1" in log

    # A second pass runs only what did not finish.
    again = run_all(specs, fake_advect, report=None)
    assert {o.spec.name: o.status for o in again if o.status == "skipped"} == {
        "cells-8__name-ok": "skipped", "cells-16__name-ok": "skipped"}
    # A run whose config.yaml is of another config is not complete; nor is one without run.h5.
    ok = next(s for s in specs if s.name == "cells-8__name-ok")
    assert is_complete(ok)
    d = yaml.safe_load((ok.run_dir / "config.yaml").read_text())
    d["time"]["final_time"] = 0.5
    (ok.run_dir / "config.yaml").write_text(yaml.safe_dump(d))
    assert not is_complete(ok)
    # The rank count and the directory a run was written to do not matter.
    d["time"]["final_time"] = 0.25
    d["run"]["ranks"] = 4
    d["output"]["directory"] = "elsewhere"
    (ok.run_dir / "config.yaml").write_text(yaml.safe_dump(d))
    assert is_complete(ok)
    (ok.run_dir / "run.h5").unlink()
    assert not is_complete(ok)
    # force reruns everything; a dry run runs nothing.
    assert {o.status for o in run_all(specs[:1], fake_advect, force=True, report=None)} == {"complete"}
    dry = run_all(specs, fake_advect, force=True, dry_run=True, report=None)
    assert all(o.status == "skipped" and str(fake_advect) in o.message for o in dry)


def test_summary_table(tmp_path, fake_advect):
    out = make_sweep(tmp_path, {"mesh.cells": [8, 16], "initial_condition": {"sine": {"profile": "sine"},
                                                                             "box": {"profile": "box"}}})
    specs = find_runs([out])
    run_all(specs[:3], fake_advect, report=None)
    path = write_summary(out)
    assert path == out / "summary.h5"
    s = read_summary(out)
    assert s.name == ["cells-8__initial_condition-sine", "cells-8__initial_condition-box",
                      "cells-16__initial_condition-sine", "cells-16__initial_condition-box"]
    assert s.status == ["complete", "complete", "complete", "missing"]
    assert list(s.params) == ["mesh.cells", "initial_condition"]
    assert s.params["mesh.cells"].tolist() == [8, 8, 16, 16]
    assert s.params["initial_condition"].tolist() == ["sine", "box", "sine", "box"]
    assert s.final["l2_error"][:3].tolist() == pytest.approx([1 / 64, 1 / 64, 1 / 256])  # h^2 from the stand-in
    assert np.isnan(s.final["l2_error"][3]) and np.isnan(s.final["mass"][0]) and s.final["dt"][0] == 1 / 16
    assert s.info["steps"].tolist() == [10, 10, 10, -1]
    assert s.run_dir[0] == "cells-8__initial_condition-sine"
    text = s.table()
    assert text.splitlines()[0].split() == ["name", "mesh.cells", "initial_condition", "status", "steps",
                                            "wall_time", "final.l2_error", "final.linf_error"]
    assert "missing" in text.splitlines()[-1]
    with pytest.raises(KeyError):
        s.table(["final.nothing"])


def test_summary_as_a_dataframe(tmp_path, fake_advect):
    pd = pytest.importorskip("pandas")
    out = make_sweep(tmp_path)
    run_all(find_runs([out]), fake_advect, report=None)
    df = read_summary(write_summary(out)).to_pandas()
    assert isinstance(df, pd.DataFrame) and df.index.tolist() == ["cells-8", "cells-16", "cells-32"]
    assert df["final.l2_error"].tolist() == pytest.approx([1 / 64, 1 / 256, 1 / 1024])


def test_cli_with_the_stand_in(tmp_path, fake_advect, capsys):
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"name": "s", "base": BASE, "sweep": {"mesh.cells": [8, 16]}}))
    out = tmp_path / "runs"
    assert cli.main(["sweep", str(tmp_path / "s.yaml"), "-o", str(out)]) == 0
    assert cli.main(["run", str(out), "--advect", str(fake_advect), "-j", "2"]) == 0
    text = capsys.readouterr().out
    assert "2 ran, 0 skipped, 0 failed" in text and (out / "summary.h5").exists()
    assert cli.main(["run", str(out), "--advect", str(fake_advect)]) == 0
    assert "0 ran, 2 skipped" in capsys.readouterr().out
    assert cli.main(["summary", str(out), "--columns", "steps", "final.l2_error"]) == 0
    assert capsys.readouterr().out.splitlines()[0].split() == ["name", "steps", "final.l2_error"]
    assert cli.main(["check", str(out / "cells-8" / "input.yaml")]) == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("mesh: {dim: 2, cells: [8]}")
    assert cli.main(["check", str(bad)]) == 1
    assert "mesh.cells: needs one entry per axis" in capsys.readouterr().out
    assert cli.main(["run", str(out), "--advect", str(tmp_path / "missing")]) == 1


# --- with the real advect ----------------------------------------------------------------------


def test_example_sweep_end_to_end(advect, tmp_path, capsys):
    # The milestone's acceptance test: a sweep over reconstruction x initial condition x time
    # method generates configs, the runner executes them, and the summary table is written.
    out = tmp_path / "translate_1d"
    sweep = REPO / "configs" / "sweeps" / "translate_1d.yaml"
    assert cli.main(["sweep", str(sweep), "-o", str(out)]) == 0
    assert cli.main(["run", str(out), "-j", "4", "--advect", str(advect)]) == 0
    s = read_summary(out)
    assert len(s) == 33 and set(s.status) == {"complete"}
    assert list(s.params) == ["discretization.reconstruction", "initial_condition", "time.method", "time.cfl"]
    assert np.all(s.final["time"] == pytest.approx(1.0))
    err = {(r, ic, m): e for r, ic, m, e in zip(s.params["discretization.reconstruction"],
                                                 s.params["initial_condition"], s.params["time.method"],
                                                 s.final["l2_error"])}
    # Higher-order reconstructions are more accurate on smooth data; upwind is monotone at a jump.
    assert err["weno5", "sine", "ssprk33"] < err["weno3", "sine", "ssprk33"] < err["upwind", "sine", "ssprk33"]
    up = [i for i, (r, ic) in enumerate(zip(s.params["discretization.reconstruction"], s.params["initial_condition"]))
          if r == "upwind" and ic == "box"]
    assert np.all(s.final["undershoot"][up] < 1e-12) and np.all(s.final["overshoot"][up] < 1e-12)
    # The implicit runs record their solver iterations; the explicit ones none.
    implicit = s.params["time.method"] == "sdirk3"
    assert np.all(s.info["nonlinear_iterations"][implicit] > 0)
    assert np.all(s.info["nonlinear_iterations"][~implicit] == 0)
    assert np.all(s.info["wall_time"] > 0)
    # A second pass skips them all.
    capsys.readouterr()
    assert cli.main(["run", str(out), "--advect", str(advect)]) == 0
    assert "0 ran, 33 skipped, 0 failed" in capsys.readouterr().out


def test_runs_under_mpiexec_with_petsc_options(advect, tmp_path):
    if not shutil.which("mpiexec"):
        pytest.skip("no mpiexec")
    base = {"name": "p", "mesh": {"dim": 1, "cells": [32]}, "initial_condition": {"profile": "sine"},
            "discretization": {"reconstruction": "weno5"},
            "time": {"method": "sdirk3", "cfl": 2, "final_time": 0.25},
            "run": {"ranks": 2, "petsc_options": {"time_snes_mf_operator": "0"}}}
    out = make_sweep(tmp_path, {"time.method": ["sdirk3"]}, base=base)
    specs = find_runs([out])
    (o,) = run_all(specs, advect, mpiexec="mpiexec --oversubscribe", petsc_args=["-time_snes_monitor"],
                   report=None)
    assert o.status == "complete", o.message
    info = read_summary(write_summary(out)).info
    assert info["ranks"].tolist() == [2]
    assert "SNES Function norm" in (specs[0].run_dir / "advect.log").read_text()
    # The config's PETSc option reached the solver: Picard takes more iterations than JFNK.
    base["run"]["petsc_options"] = {}
    out2 = make_sweep(tmp_path / "jfnk", {"time.method": ["sdirk3"]}, base=base)
    run_all(find_runs([out2]), advect, mpiexec="mpiexec --oversubscribe", report=None)
    jfnk = read_summary(write_summary(out2)).info
    assert info["nonlinear_iterations"][0] > jfnk["nonlinear_iterations"][0]
