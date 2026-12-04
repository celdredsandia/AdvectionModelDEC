"""Plots of runs, sweeps and convergence studies: what is drawn, not pixels."""

import os
from pathlib import Path

import pytest
import yaml

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from advectiondec_tools import cli, plots  # noqa: E402
from advectiondec_tools.convergence import analyze, write_study  # noqa: E402
from advectiondec_tools.runner import find_runs, run_all  # noqa: E402
from advectiondec_tools.summary import read_summary, write_summary  # noqa: E402
from advectiondec_tools.sweep import Sweep, write_sweep  # noqa: E402

EXAMPLES = os.environ.get("ADVECTIONDEC_EXAMPLE_RUNS")
examples = pytest.mark.skipif(not EXAMPLES, reason="set ADVECTIONDEC_EXAMPLE_RUNS to the example run directories")
BASE = {"name": "t", "mesh": {"dim": 1, "cells": [16]}, "time": {"final_time": 0.25}}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_sweep_plot(tmp_path, fake_advect):
    s = Sweep.from_dict({"name": "s", "base": BASE, "sweep": {
        "discretization.reconstruction": ["upwind", "weno5"], "mesh.cells": [8, 16]}})
    write_sweep(s, tmp_path / "runs")
    run_all(find_runs([tmp_path / "runs"]), fake_advect, report=None)
    summary = read_summary(write_summary(tmp_path / "runs"))
    ax = plots.plot_sweep(summary, "mesh.cells", "final.l2_error", hue="discretization.reconstruction")
    assert [line.get_label() for line in ax.get_lines()] == ["upwind", "weno5"]
    assert ax.get_yscale() == "log" and ax.get_lines()[0].get_color() == plots.SERIES[0]
    assert list(ax.get_lines()[1].get_xdata()) == [8, 16]
    # A categorical x with other options varying: points side by side, no lines.
    ax = plots.plot_sweep(summary, "discretization.reconstruction", "final.l2_error")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["upwind", "weno5"]
    assert ax.get_lines()[0].get_linewidth() == 0
    with pytest.raises(KeyError):
        plots.plot_sweep(summary, "nothing")


def test_convergence_plot(tmp_path, fake_advect):
    path = tmp_path / "st.yaml"
    path.write_text(yaml.safe_dump({"name": "st", "base": BASE, "convergence": {"cells": [16, 32, 64]}, "sweep": {
        "discretization.reconstruction": ["upwind", "centered"], "form.degree": [0, 1],
        "form.orientation": ["straight", "twisted"]}}))
    write_study(path, tmp_path / "runs")
    run_all(find_runs([tmp_path / "runs"]), fake_advect, report=None)
    fig = plots.plot_convergence(analyze(tmp_path / "runs"))
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title(loc="left") for ax in axes] == ["degree 0", "degree 1"]
    ax = axes[0]
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1/16", "1/32", "1/64"]
    data = [line for line in ax.get_lines() if line.get_marker() != "None"]
    assert len(data) == 4  # two reconstructions x two orientations
    assert {line.get_color() for line in data} == set(plots.SERIES[:2])
    # Reference slopes of the observed orders 1 and 2.
    assert sorted(t.get_text() for t in ax.texts) == ["order 1", "order 2"]
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels == ["upwind", "centered", "orientation straight", "orientation twisted"]


def test_cli_plots(tmp_path, fake_advect, capsys):
    path = tmp_path / "st.yaml"
    path.write_text(yaml.safe_dump({"name": "st", "base": BASE, "convergence": {"cells": [16, 32]}}))
    out = tmp_path / "runs"
    assert cli.main(["converge", str(path), "-o", str(out), "--advect", str(fake_advect), "--no-plot"]) == 0
    assert cli.main(["plot", str(out), "-o", str(tmp_path / "c.png")]) == 0
    assert (tmp_path / "c.png").stat().st_size > 0
    assert cli.main(["plot", str(out), "--what", "sweep", "--x", "mesh.cells", "-o", str(tmp_path / "s.png")]) == 0
    assert cli.main(["plot", str(out), "--what", "sweep", "-o", str(tmp_path / "s.png")]) == 1


@examples
@pytest.mark.parametrize("name", ["translate_1d", "rotate_density_2d", "deform_oneform_2d"])
def test_solution_and_diagnostics_plots(name, tmp_path):
    run_dir = Path(EXAMPLES) / name
    fig = plots.plot_solution(run_dir)
    axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    if name == "translate_1d":
        (ax,) = axes
        assert [line.get_label() for line in ax.get_lines()][:2] == ["solution", "exact"]
    else:
        titles = [ax.get_title(loc="left") for ax in axes]
        assert titles == ["solution", "exact", "solution − exact"]
    fig = plots.plot_diagnostics(run_dir)
    labels = [ax.get_ylabel() for ax in fig.axes]
    assert labels[:2] == ["error", "energy change"]
    if name == "rotate_density_2d":  # a density: mass and bounds too
        assert labels[2:] == ["mass change", "density"]
    assert cli.main(["plot", str(run_dir), "-o", str(tmp_path / "p.png")]) == 0
    assert cli.main(["plot", str(run_dir), "--what", "diagnostics", "-o", str(tmp_path / "d.png")]) == 0


@examples
def test_3d_solution_screenshot(tmp_path):
    pytest.importorskip("pyvista")
    run_dir = Path(EXAMPLES) / "compressible_scalar_3d"
    try:
        plots.plot_solution(run_dir, screenshot=str(tmp_path / "s.png"))
    except Exception as e:  # no off-screen rendering (libosmesa6 / libegl1) on this machine
        pytest.skip(f"pyvista cannot render off screen: {e}")
    assert (tmp_path / "s.png").stat().st_size > 0


@examples
def test_bundle_plots_have_one_row_per_component(tmp_path):
    run_dir = Path(EXAMPLES) / "vortex_vectors_2d"
    fig = plots.plot_solution(run_dir)
    titles = [ax.get_title(loc="left") for ax in fig.axes if ax.get_label() != "<colorbar>"]
    assert titles == [f"{p}, component {c}" for c in (0, 1) for p in ("solution", "exact", "solution − exact")]
    fig = plots.plot_diagnostics(run_dir)
    labels = [line.get_label() for line in fig.axes[0].get_lines()]
    assert "L2, component 0" in labels and "L2, component 1" in labels
    assert cli.main(["plot", str(run_dir), "-o", str(tmp_path / "p.png")]) == 0
