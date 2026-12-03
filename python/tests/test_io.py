import numpy as np
import pytest

from advectiondec_tools import Run, read_diagnostics


def write_run(tmp_path):
    (tmp_path / "config.yaml").write_text("mesh:\n  dim: 2\n  cells: [4, 3]\n")
    (tmp_path / "diagnostics.csv").write_text(
        "step,time,dt,l1_error,mass\n0,0,0,0,1.5\n2,0.5,0.25,,1.5\n"
    )


def test_diagnostics_reads_missing_values_as_nan(tmp_path):
    write_run(tmp_path)
    d = read_diagnostics(tmp_path)
    assert d["step"].tolist() == [0, 2]
    assert d["l1_error"][0] == 0 and np.isnan(d["l1_error"][1])
    assert d["mass"].tolist() == [1.5, 1.5]


def test_snapshot_trims_periodic_padding(tmp_path):
    h5py = pytest.importorskip("h5py")
    write_run(tmp_path)
    with h5py.File(tmp_path / "snapshots.h5", "w") as f:
        g = f.create_group("snapshots/000000")
        g.attrs["time"] = 0.0
        g.create_dataset("solution/x", data=np.arange(4 * 4).reshape(4, 4))  # padded along y
        g.create_dataset("solution/xy", data=np.ones((3, 4)))
    run = Run(tmp_path)
    assert run.snapshot_times() == [0.0]
    s = run.snapshot(0)
    assert s["x"].shape == (3, 4) and s["xy"].shape == (3, 4)
    assert s["x"][2, 3] == 11
