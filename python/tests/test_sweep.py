"""Sweep files: products, zips, labels, exclusions, names, and the files they write."""

import pytest
import yaml
from conftest import SWEEPS

from advectiondec_tools.sweep import Sweep, SweepError, load_sweep, read_manifest, write_sweep

BASE = {
    "name": "t",
    "mesh": {"dim": 1, "cells": [16]},
    "initial_condition": {"profile": "sine"},
    "time": {"final_time": 0.25},
}


def sweep(spec, **extra):
    return Sweep.from_dict({"base": BASE, "sweep": spec, **extra})


def test_product_in_order_last_axis_fastest():
    runs = sweep({"discretization.reconstruction": ["upwind", "weno5"], "time.method": ["ssprk33", "rk4"]}).runs()
    assert [r.name for r in runs] == [
        "reconstruction-upwind__method-ssprk33",
        "reconstruction-upwind__method-rk4",
        "reconstruction-weno5__method-ssprk33",
        "reconstruction-weno5__method-rk4",
    ]
    r = runs[2]
    assert r.config.discretization.reconstruction == "weno5" and r.config.time.method == "ssprk33"
    assert r.config.name == "t__reconstruction-weno5__method-ssprk33"
    assert r.params == {"discretization.reconstruction": "weno5", "time.method": "ssprk33"}


def test_zip_groups_advance_together_and_are_named_by_their_first_key():
    runs = sweep({"zip": {"mesh.cells": [16, 32], "output.diagnostics_every": [2, 4]},
                  "time.method": ["ssprk33"]}).runs()
    assert [r.name for r in runs] == ["cells-16__method-ssprk33", "cells-32__method-ssprk33"]
    assert [(r.config.mesh.cells, r.config.output.diagnostics_every) for r in runs] == [([16], 2), ([32], 4)]
    assert runs[1].labels == {"mesh.cells": "32", "output.diagnostics_every": "4", "time.method": "ssprk33"}
    two = sweep({"zip": [{"mesh.cells": [16, 32]}, {"time.cfl": [0.25, 0.5], "time.method": ["rk4", "ssprk33"]}]})
    assert len(two.runs()) == 4
    with pytest.raises(SweepError, match="differ in length"):
        sweep({"zip": {"mesh.cells": [16, 32], "time.cfl": [0.5]}})


def test_labels_values_and_whole_section_replacement():
    runs = sweep({
        "initial_condition": {"bell": {"profile": "cosine_bell", "params": {"radius": 0.2}}, "sine": {"profile": "sine"}},
        "mesh": {"coarse": {"dim": 2, "cells": [8, 8]}},
        "time.cfl": [0.25, 1],
    }).runs()
    assert runs[0].name == "initial_condition-bell__mesh-coarse__cfl-0.25"
    assert runs[0].config.initial_condition.params == {"radius": [0.2]}
    assert runs[0].config.mesh.cells == [8, 8]
    # A list value is labelled by its entries.
    r = Sweep.from_dict({"base": {**BASE, "mesh": {"dim": 2, "cells": [8, 8]}},
                         "sweep": {"mesh.cells": [[8, 8], [16, 32]]}}).runs()
    assert [x.name for x in r] == ["cells-8x8", "cells-16x32"]
    with pytest.raises(SweepError, match="labels"):
        sweep({"initial_condition": [{"profile": "sine"}, {"profile": "box"}]}).runs()


def test_same_last_component_uses_the_full_key():
    base = {**BASE, "mesh": {"dim": 2, "cells": [8, 8]}, "velocity": {"field": "solid_body"},
            "initial_condition": {"profile": "gaussian"}}
    runs = Sweep.from_dict({"base": base, "sweep": {"velocity.params.center": [[0.5, 0.5]],
                                                    "initial_condition.params.center": [[0.5, 0.7]],
                                                    "time.method": ["rk4"]}}).runs()
    assert runs[0].name == "velocity.params.center-0.5x0.5__initial_condition.params.center-0.5x0.7__method-rk4"


def test_set_and_exclude():
    s = sweep(
        {"discretization.reconstruction": ["centered", "weno5"], "discretization.lie_form": ["cartan", "skew"]},
        set={"time.method": "implicit_midpoint"},
        exclude=[{"discretization.reconstruction": "weno5", "discretization.lie_form": "skew"}],
    )
    runs = s.runs()
    assert [r.name for r in runs] == ["reconstruction-centered__lie_form-cartan", "reconstruction-centered__lie_form-skew",
                                      "reconstruction-weno5__lie_form-cartan"]
    assert all(r.config.time.method == "implicit_midpoint" for r in runs)
    # An exclusion can match a label, and a key that is not swept.
    s = sweep({"initial_condition": {"a": {"profile": "sine"}, "b": {"profile": "box"}}},
              exclude=[{"initial_condition": "b", "time.final_time": 0.25}])
    assert [r.name for r in s.runs()] == ["initial_condition-a"]


def test_invalid_runs_are_reported_together():
    s = sweep({"discretization.reconstruction": ["centered", "weno5"], "discretization.lie_form": ["skew"],
               "mesh.cells": [[2], [16]]})
    with pytest.raises(SweepError) as e:
        s.runs()
    msg = str(e.value)
    assert msg.startswith("3 run(s) do not validate")
    assert "reconstruction-weno5__lie_form-skew__cells-16: discretization.lie_form: skew needs" in msg
    assert "cells-2: mesh.cells: needs at least 4" in msg


def test_bad_sweep_files():
    with pytest.raises(SweepError, match="missing 'base'"):
        Sweep.from_dict({"sweep": {}})
    with pytest.raises(SweepError, match="unknown key"):
        Sweep.from_dict({"base": BASE, "grid": {}})
    with pytest.raises(SweepError, match="same label"):
        sweep({"time.cfl": [0.5, 0.50]})
    with pytest.raises(SweepError, match="expected a list"):
        sweep({"time.cfl": 0.5})
    with pytest.raises(SweepError, match="no runs"):
        sweep({"time.cfl": [0.5]}, exclude=[{"time.cfl": 0.5}]).runs()


def test_write_sweep_files_and_rewrites(tmp_path):
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(BASE))
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"name": "s", "base": "base.yaml",
                                                     "sweep": {"time.method": ["ssprk33", "rk4"]}}))
    out = tmp_path / "runs"
    runs = write_sweep(tmp_path / "s.yaml", out)
    m = read_manifest(out)
    assert m["name"] == "s" and m["keys"] == ["time.method"]
    assert [r["name"] for r in m["runs"]] == ["method-ssprk33", "method-rk4"]
    first = out / "method-ssprk33" / "input.yaml"
    d = yaml.safe_load(first.read_text())
    assert d["output"]["directory"] == str(out / "method-ssprk33") and d["time"]["method"] == "ssprk33"
    assert runs[0].config.output.directory == d["output"]["directory"]
    # Writing it again leaves the inputs alone; a changed config needs force.
    mtime = first.stat().st_mtime_ns
    write_sweep(tmp_path / "s.yaml", out)
    assert first.stat().st_mtime_ns == mtime
    (tmp_path / "base.yaml").write_text(yaml.safe_dump({**BASE, "time": {"final_time": 0.5}}))
    with pytest.raises(SweepError, match="different config"):
        write_sweep(tmp_path / "s.yaml", out)
    write_sweep(tmp_path / "s.yaml", out, force=True)
    assert yaml.safe_load(first.read_text())["time"]["final_time"] == 0.5


@pytest.mark.parametrize("path", SWEEPS, ids=lambda p: p.stem)
def test_example_sweeps_expand(path):
    runs = load_sweep(path).runs()
    assert len(runs) > 1 and len({r.name for r in runs}) == len(runs)
