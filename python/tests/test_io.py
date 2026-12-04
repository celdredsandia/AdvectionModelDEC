import os
from pathlib import Path

import numpy as np
import pytest

from advectiondec_tools import Run, read_diagnostics

h5py = pytest.importorskip("h5py")
post = pytest.importorskip("declib.post")


def test_diagnostics_reads_columns(tmp_path):
    with h5py.File(tmp_path / "run.h5", "w") as f:
        d = f.create_group("diagnostics")
        d.create_dataset("step", data=np.array([[0.0], [2.0]]))
        d.create_dataset("l1_error", data=np.array([[0.0], [np.nan]]))
    d = read_diagnostics(tmp_path)
    assert d["step"].tolist() == [0, 2]
    assert d["l1_error"][0] == 0 and np.isnan(d["l1_error"][1])


EXAMPLES = os.environ.get("ADVECTIONDEC_EXAMPLE_RUNS")
NAMES = ["translate_1d", "rotate_density_2d", "deform_oneform_2d", "compressible_scalar_3d", "skew_midpoint_2d"]
examples = pytest.mark.skipif(not EXAMPLES, reason="set ADVECTIONDEC_EXAMPLE_RUNS to the example run directories")


@examples
@pytest.mark.parametrize("name", NAMES)
def test_example_runs_load_through_declib_post(name):
    run = Run(Path(EXAMPLES) / name)
    cells = run.config["mesh"]["cells"]
    assert list(run.mesh.cells) == cells
    assert {"solution", "velocity"} <= set(run.forms())
    d = run.diagnostics
    times = run.times()
    assert times[0] == 0 and times[-1] == pytest.approx(run.config["time"]["final_time"])
    assert d["time"][-1] == pytest.approx(times[-1])
    u = run.form()
    assert u.degree == run.config["form"]["degree"] and u.orientation == run.config["form"]["orientation"]
    for values in u.values.values():
        assert values.shape == (1, *cells, 1)  # periodic: the repeated plane is dropped
        assert np.all(np.isfinite(values))
    assert run.form(step=None).num_steps == len(times)


@examples
@pytest.mark.parametrize("name", NAMES)
def test_cpp_diagnostics_match_declib_post(name):
    # The diagnostics the solver computes in C++ at the final time agree with
    # declib.post's norms of the saved solution and exact solution.
    run = Run(Path(EXAMPLES) / name)
    d = run.diagnostics
    T = run.times()[-1]
    u = run.form(time=T)
    assert post.norms(u, "l2")[0, 0] == pytest.approx(d["l2_norm"][-1], rel=1e-10)
    if np.isfinite(d["mass"][-1]):
        assert post.norms(u, "integral")[0, 0] == pytest.approx(d["mass"][-1], rel=1e-10, abs=1e-14)
    if np.isfinite(d["l2_error"][-1]):
        e = post.difference(u, run.form("exact", time=T))
        assert post.norms(e, "l2")[0, 0] == pytest.approx(d["l2_error"][-1], rel=1e-8)
        assert post.norms(e, "max")[0, 0] == pytest.approx(d["linf_error"][-1], rel=1e-8)
    if run.config["discretization"]["lie_form"] == "skew":
        # The skew form with implicit midpoint conserves the energy.
        assert np.ptp(d["l2_norm"]) < 1e-12 * d["l2_norm"][0]


@examples
@pytest.mark.parametrize("name", ["translate_1d", "rotate_density_2d", "deform_oneform_2d"])
def test_example_runs_plot(name, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Run(Path(EXAMPLES) / name)
    for which in ("solution", "velocity"):
        run.plot(which)
        plt.savefig(tmp_path / f"{which}.png")
        plt.close("all")
        assert (tmp_path / f"{which}.png").stat().st_size > 0
    pytest.importorskip("PIL")
    run.animate("solution", tmp_path / "solution.gif")
    assert (tmp_path / "solution.gif").stat().st_size > 0
