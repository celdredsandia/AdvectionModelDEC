"""Convergence studies: study files, the analysis, convergence.h5, and observed orders with advect."""

import math
import os

import numpy as np
import pytest
import yaml
from conftest import REPO

from advectiondec_tools import cli
from advectiondec_tools.convergence import (
    StudySpec,
    analyze,
    load_study,
    read_convergence,
    write_convergence,
    write_study,
)
from advectiondec_tools.io import read_diagnostics
from advectiondec_tools.runner import find_runs, run_all
from advectiondec_tools.sweep import SweepError

STUDIES = sorted((REPO / "configs" / "convergence").glob("*.yaml"))
BASE = {"mesh": {"dim": 1}, "initial_condition": {"profile": "sine"}, "time": {"final_time": 0.25}}


def study_file(tmp_path, convergence, sweep=None, base=BASE, name="st"):
    d = {"name": name, "base": base, "convergence": convergence}
    if sweep:
        d["sweep"] = sweep
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(d))
    return path


def test_study_spec():
    s = StudySpec.from_dict({"cells": [16, 32, 64]})
    assert not s.temporal and s.level_axis() == {"mesh.cells": [16, 32, 64]}
    s = StudySpec.from_dict({"cells": [16, 32], "dt": 0.001})
    assert s.dt == [0.001, 0.001] and list(s.level_axis()) == ["mesh.cells", "time.dt"]
    s = StudySpec.from_dict({"cells": [64], "dt": [0.02, 0.01, 0.005]})
    assert s.temporal and s.cells == [64, 64, 64] and list(s.level_axis()) == ["time.dt", "mesh.cells"]
    assert s.expected_for({}) != s.expected_for({})  # NaN without expectations
    s = StudySpec.from_dict({"cells": [8, 16], "expected": {"discretization.reconstruction": {"upwind": 1}}})
    assert s.expected_for({"discretization.reconstruction": "upwind"}) == 1
    assert math.isnan(s.expected_for({"discretization.reconstruction": "weno5"}))
    for bad in ({"cells": [16]}, {"cells": 16}, {"cells": [16, 32], "dt": [1, 2, 3]},
                {"cells": [16, 32], "reference": "best"}, {"cells": [16, 32], "steps": 2}):
        with pytest.raises(SweepError):
            StudySpec.from_dict(bad)
    with pytest.raises(SweepError, match="different dt"):
        StudySpec.from_dict({"cells": [64, 64]}).level_axis()


def test_study_runs_and_names(tmp_path):
    path = study_file(tmp_path, {"cells": [16, 32, 64]},
                      sweep={"discretization.reconstruction": ["upwind", "centered"]})
    sweep, spec = load_study(path)
    names = [r.name for r in sweep.runs()]
    assert names[:3] == ["reconstruction-upwind__cells-16", "reconstruction-upwind__cells-32",
                         "reconstruction-upwind__cells-64"]
    assert len(names) == 6
    with pytest.raises(SweepError, match="convergence"):
        p = tmp_path / "plain.yaml"
        p.write_text(yaml.safe_dump({"base": BASE, "sweep": {"mesh.cells": [8, 16]}}))
        load_study(p)


def test_analysis_with_the_stand_in(tmp_path, fake_advect):
    # The stand-in writes errors h^p (p = 1 for upwind, 2 otherwise), so the orders are exact.
    path = study_file(tmp_path, {"cells": [16, 32, 64],
                                 "expected": {"discretization.reconstruction": {"upwind": 1, "centered": 3}}},
                      sweep={"discretization.reconstruction": ["upwind", "centered"]})
    out = tmp_path / "runs"
    write_study(path, out)
    run_all(find_runs([out]), fake_advect, report=None)
    conv = analyze(out)
    assert [s.name for s in conv.studies] == ["reconstruction-upwind", "reconstruction-centered"]
    up, ce = conv.studies
    assert up.labels == {"discretization.reconstruction": "upwind"} and up.reference == "exact"
    assert up.cells[:, 0].tolist() == [16, 32, 64] and up.h.tolist() == [1 / 16, 1 / 32, 1 / 64]
    for norm in ("l1", "l2", "linf"):
        assert up.orders(norm) == pytest.approx([1, 1]) and ce.orders(norm) == pytest.approx([2, 2])
    assert up.passed is True and ce.passed is False and ce.expected == 3
    text = conv.table()
    assert "expected order 1: ok" in text and "expected order 3: BELOW" in text

    write_convergence(conv, out / "convergence.h5")
    back = read_convergence(out)
    assert [s.name for s in back.studies] == [s.name for s in conv.studies]
    b = back["reconstruction-centered"]
    assert b.orders() == pytest.approx([2, 2]) and b.labels == ce.labels and b.run_dirs == ce.run_dirs
    assert b.expected == 3 and not b.temporal
    with pytest.raises(KeyError):
        back["nothing"]


def test_temporal_study_measures_against_dt(tmp_path, fake_advect):
    path = study_file(tmp_path, {"cells": [32], "dt": [0.02, 0.01, 0.005]})
    out = tmp_path / "runs"
    write_study(path, out)
    run_all(find_runs([out]), fake_advect, report=None)
    (s,) = analyze(out).studies
    assert s.name == "st" and s.temporal and s.dt.tolist() == [0.02, 0.01, 0.005]
    assert np.all(s.orders() == 0)  # the stand-in's error depends on h only


def test_unfinished_and_unknown_errors(tmp_path, fake_advect):
    path = study_file(tmp_path, {"cells": [16, 32], "reference": "exact"}, name="noexact")
    out = tmp_path / "runs"
    write_study(path, out)
    with pytest.raises(RuntimeError, match="not complete"):
        analyze(out)
    run_all(find_runs([out]), fake_advect, report=None)
    with pytest.raises(ValueError, match="reference: finest"):
        analyze(out)


def test_cli_converge_with_the_stand_in(tmp_path, fake_advect, capsys):
    pytest.importorskip("matplotlib")
    path = study_file(tmp_path, {"cells": [16, 32, 64], "expected": 2})
    out = tmp_path / "runs"
    assert cli.main(["converge", str(path), "-o", str(out), "--advect", str(fake_advect)]) == 0
    text = capsys.readouterr().out
    assert "expected order 2: ok" in text
    assert (out / "convergence.h5").exists() and (out / "summary.h5").exists()
    assert all((out / f"convergence_{n}.png").exists() for n in ("l1", "l2", "linf"))
    # A study below its expected order exits with 2.
    path = study_file(tmp_path, {"cells": [16, 32, 64], "expected": 3}, name="st3")
    assert cli.main(["converge", str(path), "-o", str(tmp_path / "r3"), "--advect", str(fake_advect),
                     "--no-plot"]) == 2


@pytest.mark.parametrize("path", STUDIES, ids=lambda p: p.stem)
def test_example_studies_expand(path):
    sweep, spec = load_study(path)
    runs = sweep.runs()
    assert len(runs) == len(spec.cells) * (len(runs) // len(spec.cells)) and spec.expected is not None


# --- observed orders with advect (regression tests) --------------------------------------------

EXPECTED = {"upwind": 1, "centered": 2, "weno3": 3, "weno5": 4}


def converge(advect, tmp_path, base, sweep, cells, **conv):
    path = study_file(tmp_path, {"cells": cells, **conv}, sweep=sweep, base=base)
    out = tmp_path / "runs"
    write_study(path, out)
    outcomes = run_all(find_runs([out]), advect, jobs=min(4, os.cpu_count() or 1), report=None)
    assert {o.status for o in outcomes} == {"complete"}, [o.message for o in outcomes if o.status == "failed"]
    return analyze(out)


def test_orders_1d_every_reconstruction_degree_and_orientation(advect, tmp_path):
    base = {"mesh": {"dim": 1}, "initial_condition": {"profile": "sine"},
            "time": {"method": "ssprk104", "cfl": 0.4, "final_time": 0.25}, "output": {"diagnostics_every": 1000}}
    conv = converge(advect, tmp_path, base,
                    {"discretization.reconstruction": list(EXPECTED), "form.degree": [0, 1],
                     "form.orientation": ["straight", "twisted"]}, [32, 64, 128])
    for s in conv.studies:
        r = s.labels["discretization.reconstruction"]
        assert s.order("l2") == pytest.approx(EXPECTED[r], abs=0.3 if r != "upwind" else 0.15), s.name


def test_orders_2d_one_forms(advect, tmp_path):
    base = {"mesh": {"dim": 2}, "form": {"degree": 1}, "initial_condition": {"profile": "sine"},
            "time": {"method": "ssprk104", "cfl": 0.2, "final_time": 0.25}, "output": {"diagnostics_every": 1000}}
    conv = converge(advect, tmp_path, base,
                    {"discretization.reconstruction": ["centered", "weno5"], "form.orientation": ["straight", "twisted"]},
                    [16, 32, 64])
    for s in conv.studies:
        r = s.labels["discretization.reconstruction"]
        assert s.order("l2") >= EXPECTED[r] - 0.25, s.name


def test_orders_3d_two_form(advect, tmp_path):
    base = {"mesh": {"dim": 3}, "form": {"degree": 2, "orientation": "twisted"},
            "discretization": {"reconstruction": "centered"}, "initial_condition": {"profile": "sine"},
            "time": {"method": "ssprk33", "cfl": 0.3, "final_time": 0.1}, "output": {"diagnostics_every": 1000}}
    (s,) = converge(advect, tmp_path, base, None, [8, 16, 32]).studies
    assert s.order("l2") == pytest.approx(2, abs=0.2)


def test_bundles_reach_the_orders_of_their_components(advect, tmp_path):
    # Milestone 5's criterion: bundle-valued 1-forms in 2D (translated, two different components)
    # converge at the scalar orders, and the per-component errors are written.
    base = {"mesh": {"dim": 2}, "form": {"degree": 1, "rank": 2},
            "initial_condition": {"profile": "sine", "fiber": [{"params": {"wavenumbers": [1, 1]}},
                                                              {"params": {"wavenumbers": [1, -1]}}]},
            "time": {"method": "ssprk104", "cfl": 0.2, "final_time": 0.25}, "output": {"diagnostics_every": 1000}}
    conv = converge(advect, tmp_path, base,
                    {"form.bundle": ["trivial", "tangent", "cotangent"],
                     "discretization.reconstruction": ["centered", "weno5"]}, [16, 32, 64])
    for s in conv.studies:
        r = s.labels["discretization.reconstruction"]
        assert s.order("l2") >= EXPECTED[r] - 0.25, s.name
    run_dir = next((tmp_path / "runs").glob("*cells-64"))
    d = read_diagnostics(run_dir)
    assert d["l2_error"][-1] == pytest.approx(np.hypot(d["l2_error_fiber0"][-1], d["l2_error_fiber1"][-1]))


def test_orders_on_an_open_box(advect, tmp_path):
    # Milestone 6's criterion: with the exact solution as inflow data, a translated profile
    # converges on an open box at the periodic orders, except WENO5, whose third-order closure at
    # the last outflow face limits 1- and 2-forms to L2 order 3.5 (an O(h^3) error in one strip of cells).
    base = {"mesh": {"dim": 2, "boundary": "open"}, "initial_condition": {"profile": "sine"},
            "velocity": {"params": {"velocity": [1.0, -0.6]}},
            "time": {"method": "ssprk104", "cfl": 0.2, "final_time": 0.25}, "output": {"diagnostics_every": 1000}}
    conv = converge(advect, tmp_path, base,
                    {"discretization.reconstruction": ["centered", "weno5"], "form.degree": [0, 1, 2],
                     "form.orientation": ["straight", "twisted"]}, [16, 32, 64])
    assert len(conv.studies) == 12
    for s in conv.studies:
        r = s.labels["discretization.reconstruction"]
        assert s.order("l2") >= {**EXPECTED, "weno5": 3.5}[r] - 0.25, s.name


def test_orders_on_an_open_box_for_dual_hosted_forms(advect, tmp_path):
    # Milestone 7: forms hosted on the dual complex converge on an open box too. 0-forms have no
    # cut cells; for 1- and 2-forms the cut boundary cells are first order locally, which leaves
    # centered at second order and lowers WENO5 to between 2 and 2.5.
    base = {"mesh": {"dim": 2, "boundary": "open", "mapping": "twisted_on_primal"}, "form": {"orientation": "straight"},
            "initial_condition": {"profile": "sine"}, "velocity": {"params": {"velocity": [1.0, -0.6]}},
            "time": {"method": "ssprk104", "cfl": 0.2, "final_time": 0.25}, "output": {"diagnostics_every": 1000}}
    conv = converge(advect, tmp_path, base,
                    {"discretization.reconstruction": ["centered", "weno5"], "form.degree": [0, 1, 2]}, [16, 32, 64])
    assert len(conv.studies) == 6
    for s in conv.studies:
        r, k = s.labels["discretization.reconstruction"], int(s.labels["form.degree"])
        want = 2 if r == "centered" else 4.25 if k == 0 else 2.25
        assert s.order("l2") >= want - 0.25, s.name


def test_errors_against_the_finest_level(advect, tmp_path):
    # The deformation field's exact solution is known only at whole periods: at t = 0.25 the
    # errors are measured against the finest level with declib.post (a straight 0-form is
    # primal-hosted), and the centered scheme is second order against it too.
    pytest.importorskip("declib.post")
    base = {"mesh": {"dim": 2}, "velocity": {"field": "deformation"},
            "initial_condition": {"profile": "gaussian", "params": {"center": [0.5, 0.5], "width": 0.15}},
            "discretization": {"reconstruction": "centered"},
            "time": {"method": "ssprk33", "cfl": 0.3, "final_time": 0.25}, "output": {"diagnostics_every": 1000}}
    (s,) = converge(advect, tmp_path, base, None, [16, 32, 64, 128]).studies
    assert s.reference == "finest" and np.isnan(s.errors["l2"][-1])
    assert np.all(np.isfinite(s.errors["l1"][:-1])) and np.all(np.isfinite(s.errors["linf"][:-1]))
    # Against the finest level the observed order overshoots the true one; it is at least 2.
    assert s.order("l2") > 1.8
    # A twisted 0-form on this mapping lives on the dual complex: refused, with the reason.
    base["form"] = {"orientation": "twisted"}
    (tmp_path / "dual").mkdir()
    with pytest.raises(ValueError, match="primal-hosted"):
        converge(advect, tmp_path / "dual", base, None, [16, 32])
