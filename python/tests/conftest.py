import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((REPO / "configs" / "examples").glob("*.yaml"))
SWEEPS = sorted((REPO / "configs" / "sweeps").glob("*.yaml"))


@pytest.fixture
def advect():
    """The real advect executable, from ADVECTIONDEC_ADVECT; the test is skipped without it."""
    path = os.environ.get("ADVECTIONDEC_ADVECT")
    if not path:
        pytest.skip("set ADVECTIONDEC_ADVECT to the advect executable")
    return Path(path).resolve()


FAKE_ADVECT = r'''#!{python}
# A stand-in for advect: writes config.yaml and a run.h5 with diagnostics, without solving anything.
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

sys.path.insert(0, {pkg!r})
from advectiondec_tools.config import load_config

args = sys.argv[1:]
out = Path(args[args.index("--output") + 1])
c = load_config(args[0])
out.mkdir(parents=True, exist_ok=True)
(out / "config.yaml").write_text(c.to_yaml())
print("args:", " ".join(args))
if "fail" in c.name:
    print("advect: something went wrong")
    sys.exit(3)
# Errors h^p: p = 1 for upwind, 2 otherwise; "noexact" in the name leaves them unknown.
h = 1.0 / c.mesh.cells[0]
p = 1 if c.discretization.reconstruction == "upwind" else 2
e = np.nan if "noexact" in c.name else h**p
dt = c.time.dt or 0.5 * h
with h5py.File(out / "run.h5", "w") as f:
    d = f.create_group("diagnostics")
    d.create_dataset("time", data=np.array([[0.0], [c.time.final_time]]))
    d.create_dataset("dt", data=np.array([[0.0], [dt]]))
    d.create_dataset("l2_error", data=np.array([[0.0], [e]]))
    d.create_dataset("l1_error", data=np.array([[0.0], [0.5 * e]]))
    d.create_dataset("linf_error", data=np.array([[0.0], [2 * e]]))
    d.create_dataset("l2_norm", data=np.array([[1.0], [1.0]]))
    if "incomplete" not in c.name:
        d.attrs["complete"] = np.int32(1)
        d.attrs["steps"] = np.int32(10)
        d.attrs["wall_time"] = 0.5
'''


@pytest.fixture
def fake_advect(tmp_path):
    path = tmp_path / "fake_advect"
    path.write_text(FAKE_ADVECT.format(python=sys.executable, pkg=str(REPO / "python")))
    path.chmod(0o755)
    return path
