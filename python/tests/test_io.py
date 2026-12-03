import os
from pathlib import Path

import numpy as np
import pytest

from advectiondec_tools import Run, read_diagnostics

h5py = pytest.importorskip("h5py")


def write_run(path, boundary=b"periodic,periodic"):
    """A run directory with the CheckpointFile layout, on a 4 x 3 mesh."""
    (path / "config.yaml").write_text("mesh:\n  dim: 2\n  cells: [4, 3]\n")
    with h5py.File(path / "run.h5", "w") as f:
        m = f.create_group("meshes/mesh")
        m.attrs["dim"] = 2
        m.attrs["cells"] = np.array([4, 3])
        m.attrs["boundary"] = np.bytes_(boundary)
        s = f.create_group("forms/solution")
        s.attrs["mesh"] = np.bytes_(b"mesh")
        s.create_dataset("time", data=np.array([[0.0], [0.5]]))
        # Shapes (steps, Ny, Nx): edge_x extends along x only, so y has N+1 planes.
        s.create_dataset("edge_x", data=np.arange(2 * 4 * 4).reshape(2, 4, 4))
        s.create_dataset("edge_y", data=np.zeros((2, 3, 5)))
        v = f.create_group("forms/velocity")
        v.attrs["mesh"] = np.bytes_(b"mesh")
        v.create_dataset("vertex", data=np.ones((4, 5, 2)))  # fiber rank 2, saved once
        d = f.create_group("diagnostics")
        d.create_dataset("step", data=np.array([[0.0], [2.0]]))
        d.create_dataset("l1_error", data=np.array([[0.0], [np.nan]]))


def test_diagnostics_reads_columns(tmp_path):
    write_run(tmp_path)
    d = read_diagnostics(tmp_path)
    assert d["step"].tolist() == [0, 2]
    assert d["l1_error"][0] == 0 and np.isnan(d["l1_error"][1])


def test_snapshot_drops_repeated_periodic_plane(tmp_path):
    write_run(tmp_path)
    run = Run(tmp_path)
    assert run.forms() == ["solution", "velocity"]
    assert run.snapshot_times() == [0.0, 0.5]
    s = run.snapshot(-1)
    assert s["edge_x"].shape == (3, 4) and s["edge_y"].shape == (3, 4)
    assert s["edge_x"][2, 3] == 16 + 11
    assert run.snapshot(0)["edge_x"][0, 0] == 0
    assert run.snapshot(which="velocity")["vertex"].shape == (3, 4, 2)


def test_snapshot_keeps_boundary_planes_of_open_axes(tmp_path):
    write_run(tmp_path, boundary=b"periodic,ghosted")
    s = Run(tmp_path).snapshot()
    assert s["edge_x"].shape == (4, 4) and s["edge_y"].shape == (3, 4)


EXAMPLES = os.environ.get("ADVECTIONDEC_EXAMPLE_RUNS")


@pytest.mark.skipif(not EXAMPLES, reason="set ADVECTIONDEC_EXAMPLE_RUNS to the example run directories")
@pytest.mark.parametrize("name", ["translate_1d", "rotate_density_2d", "deform_oneform_2d", "compressible_scalar_3d", "skew_midpoint_2d"])
def test_example_runs(name):
    run = Run(Path(EXAMPLES) / name)
    cells = run.mesh["cells"]
    assert cells == run.config["mesh"]["cells"]
    d = run.diagnostics
    assert d["time"][0] == 0 and d["time"][-1] == pytest.approx(run.config["time"]["final_time"])
    times = run.snapshot_times()
    assert times[0] == 0 and times[-1] == pytest.approx(d["time"][-1])
    for values in run.snapshot().values():
        assert values.shape == tuple(reversed(cells))
        assert np.all(np.isfinite(values))
    # The skew form with implicit midpoint conserves the energy.
    if run.config["discretization"]["lie_form"] == "skew":
        assert np.ptp(d["l2_norm"]) < 1e-12 * d["l2_norm"][0]
    # For a 0-form (|sigma| = 1) the L-infinity error of the last diagnostics row is the
    # largest difference between the last snapshots of the solution and the exact solution.
    if run.config["form"]["degree"] == 0 and np.isfinite(d["linf_error"][-1]):
        assert run.snapshot_times("exact")[-1] == pytest.approx(times[-1])
        u, e = run.snapshot()["vertex"], run.snapshot(which="exact")["vertex"]
        assert np.max(np.abs(u - e)) == pytest.approx(d["linf_error"][-1], rel=1e-10)
