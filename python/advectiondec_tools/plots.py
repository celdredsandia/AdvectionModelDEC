"""Plots of runs, sweeps and convergence studies (matplotlib).

Fields are drawn with DecLib's :mod:`declib.post` plots; this module only
composes them (solution against the exact solution) and draws what is
specific to AdvectionModelDEC: the ``/diagnostics`` time series, sweep
summaries and convergence studies.

- :func:`plot_solution`: the solution and the exact solution at one time;
  overlaid in 1D, side by side with their difference in 2D, and in 3D
  pyvista screenshots of the solution and the difference.
- :func:`plot_diagnostics`: errors, energy and mass drift, and min/max with
  the undershoot and overshoot of one run against time.
- :func:`plot_sweep`: one summary column against a swept option, one line
  per value of another.
- :func:`plot_convergence`: error against h (or dt) on log axes, one line
  per study, panels by a third option, with reference slopes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from advectiondec_tools.convergence import Convergence, Study
from advectiondec_tools.io import Run, _post
from advectiondec_tools.summary import Summary

__all__ = ["SERIES", "plot_convergence", "plot_diagnostics", "plot_solution", "plot_sweep", "save"]

# A validated categorical palette (light surface), in fixed order: blue, orange, aqua, yellow,
# magenta, green, violet, red. Series take slots in order, never cycled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
MARKERS = ["o", "s", "^", "D"]
DASHES = ["-", "--", ":", "-."]


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def _color(i: int) -> str:
    if i >= len(SERIES):
        raise ValueError(f"more than {len(SERIES)} series: split them into panels")
    return SERIES[i]


# --- one run -------------------------------------------------------------------------------------


def plot_solution(run: Run | str | Path, time: float | None = None, *, fig=None, screenshot: str | None = None,
                  **kwargs):
    """The solution and the exact solution of ``run`` at ``time`` (default: the last snapshot).

    1D: both on one axes (the exact solution dashed). 2D: three panels,
    solution, exact solution and their difference, on one colour scale for
    the first two. 3D: pyvista screenshots of the solution and the
    difference side by side, saved to ``screenshot``. Without an exact
    solution at that time, only the solution is drawn. ``kwargs`` go to the
    :mod:`declib.post` plot. Returns the matplotlib figure (1D, 2D) or the
    pyvista plotter (3D).

    A bundle-valued form gets one row of panels per fiber component (in 1D,
    one axes per component), each with its own colour scale. 0-forms and
    n-forms show the component as a scalar; other degrees as a vector
    field, as for scalar forms.
    """
    post = _post()
    run = run if isinstance(run, Run) else Run(run)
    times = run.times()
    t = float(times[-1] if time is None else time)
    u = run.form("solution", time=t)
    exact = None
    if "exact" in run.forms():
        et = run.times("exact")
        if et.size and np.min(np.abs(et - t)) <= 1e-9 * max(1.0, abs(t)):
            exact = run.form("exact", time=t)
    kw = run._plot_kwargs("solution", u.dim, u.degree, kwargs)
    title = f"{run.config['name']}, t = {t:g}"
    r = u.bundle_rank
    rows = [None] if r == 1 else list(range(r))

    def comp_kw(c):
        return {} if c is None else {"component": c}

    def row_label(c, label):
        return label if c is None else f"{label}, component {c}"

    if u.dim == 1:
        plt = _plt()
        fig = fig or plt.figure(figsize=(7, 3.6 if r == 1 else 2.6 * r), layout="constrained")
        axes = fig.subplots(len(rows), 1, sharex=True, squeeze=False)[:, 0]
        for ax, c in zip(axes, rows):
            post.plot_1d(u, -1, ax=ax, color=SERIES[0], linewidth=2, label="solution", **comp_kw(c), **kw)
            if exact is not None:
                post.plot_1d(exact, -1, ax=ax, color=MUTED, linewidth=1.5, linestyle="--", label="exact",
                             **comp_kw(c), **kw)
                ax.legend(frameon=False, labelcolor=TEXT)
            ax.set_title("")  # declib.post's own title, replaced by ours
            ax.set_title(title if c is None else f"component {c}", color=TEXT, loc="left")
            _style(ax)
        if r > 1:
            fig.suptitle(title, color=TEXT, x=0.01, ha="left")
        return fig

    def plot_for(d):
        if r == 1:
            return post.default_plot(d)
        vector = 0 < d.degree < d.dim
        if d.dim == 2:
            return post.plot_vector_2d if vector else post.plot_scalar_2d
        return post.plot_vector_3d if vector else post.plot_scalar_3d

    if u.dim == 2:
        plt = _plt()
        plot = plot_for(u)
        panels = [(u, "solution")] + ([(exact, "exact"), (post.difference(u, exact), "solution − exact")]
                                      if exact is not None else [])
        fig = fig or plt.figure(figsize=(4.2 * len(panels), 3.8 * len(rows)), layout="constrained")
        axes = fig.subplots(len(rows), len(panels), squeeze=False)
        scalar = plot is post.plot_scalar_2d
        for row, c in zip(axes, rows):
            rkw = {**kw, **comp_kw(c)}
            if scalar and exact is not None and "vmin" not in kw:
                values = np.concatenate([np.ravel(post.density(d).array(component=c)) for d, _ in panels[:2]])
                rkw.update(vmin=float(values.min()), vmax=float(values.max()))
            for ax, (d, label) in zip(row, panels):
                extra = dict(rkw)
                if label.startswith("solution −"):
                    extra.pop("vmin", None), extra.pop("vmax", None)
                    if scalar:
                        m = float(np.max(np.abs(post.density(d).array(component=c)))) or 1.0
                        extra.update(vmin=-m, vmax=m, cmap="RdBu_r")
                plot(d, -1, ax=ax, **extra)
                ax.set_title("")
                ax.set_title(row_label(c, label), color=TEXT, loc="left")
                ax.set_aspect("equal")
        fig.suptitle(title, color=TEXT, x=0.01, ha="left")
        return fig

    import pyvista as pv

    plot = plot_for(u)
    panels = [(u, "solution")] + ([(post.difference(u, exact), "solution − exact")] if exact is not None else [])
    plotter = pv.Plotter(shape=(len(rows), len(panels)), off_screen=screenshot is not None,
                         window_size=(600 * len(panels), 500 * len(rows)))
    for i, c in enumerate(rows):
        for j, (d, label) in enumerate(panels):
            plotter.subplot(i, j)
            extra = {**kw, **comp_kw(c)}
            if label != "solution" and plot is post.plot_scalar_3d:
                m = float(np.max(np.abs(post.density(d).array(component=c)))) or 1.0
                extra.update(clim=(-m, m), cmap="RdBu_r")
            plot(d, -1, plotter=plotter, **extra)  # declib.post titles each panel
    if screenshot:
        plotter.screenshot(screenshot)
    return plotter


def plot_diagnostics(run: Run | str | Path, *, fig=None):
    """The diagnostics of ``run`` against time, in up to four panels.

    Errors (L1, L2, L∞, and the L2 error of each fiber component of a
    bundle-valued form; log scale), the relative energy change
    ``‖α‖²/‖α₀‖² − 1``, the relative mass change (n-forms), and the minimum and
    maximum density with the reference bounds (dashed) and the undershoot
    and overshoot shaded (scalars and densities). Panels without data are
    left out.
    """
    plt = _plt()
    run = run if isinstance(run, Run) else Run(run)
    d = run.diagnostics
    t = d["time"]

    def known(c):
        return c in d and np.any(np.isfinite(d[c]))

    panels = []
    if any(known(f"{n}_error") for n in ("l1", "l2", "linf")):
        panels.append("errors")
    panels.append("energy")
    if known("mass"):
        panels.append("mass")
    if known("min"):
        panels.append("bounds")
    fig = fig or plt.figure(figsize=(7, 2.4 * len(panels)), layout="constrained")
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    for ax, p in zip(axes, panels):
        if p == "errors":
            for i, (n, label) in enumerate((("l1", "L1"), ("l2", "L2"), ("linf", "L∞"))):
                if known(f"{n}_error"):
                    ax.semilogy(t, d[f"{n}_error"], color=_color(i), linewidth=2, label=label)
            # Bundle-valued forms: the L2 error of each fiber component, thinner.
            c = 0
            while f"l2_error_fiber{c}" in d:
                if known(f"l2_error_fiber{c}"):
                    ax.semilogy(t, d[f"l2_error_fiber{c}"], color=_color(3 + c), linewidth=1.2,
                                label=f"L2, component {c}")
                c += 1
            ax.set_ylabel("error", color=TEXT)
            ax.legend(frameon=False, labelcolor=TEXT, ncols=3)
        elif p == "energy":
            e = d["l2_norm"] ** 2 / d["l2_norm"][0] ** 2 - 1
            ax.plot(t, e, color=SERIES[0], linewidth=2)
            ax.set_ylabel("energy change", color=TEXT)
        elif p == "mass":
            m0 = d["mass"][0]
            ax.plot(t, (d["mass"] - m0) / (abs(m0) or 1.0), color=SERIES[0], linewidth=2)
            ax.set_ylabel("mass change", color=TEXT)
        else:
            lo, hi = d["min"], d["max"]
            under = np.nan_to_num(d.get("undershoot", np.zeros_like(lo)))
            over = np.nan_to_num(d.get("overshoot", np.zeros_like(hi)))
            ax.plot(t, hi, color=SERIES[1], linewidth=2, label="max")
            ax.plot(t, lo, color=SERIES[0], linewidth=2, label="min")
            ax.plot(t, hi - over, color=SERIES[1], linewidth=1, linestyle="--")
            ax.plot(t, lo + under, color=SERIES[0], linewidth=1, linestyle="--")
            ax.fill_between(t, hi - over, hi, color=SERIES[1], alpha=0.25, linewidth=0, label="overshoot")
            ax.fill_between(t, lo, lo + under, color=SERIES[0], alpha=0.25, linewidth=0, label="undershoot")
            ax.set_ylabel("density", color=TEXT)
            ax.legend(frameon=False, labelcolor=TEXT, ncols=4)
        _style(ax)
    axes[-1].set_xlabel("t", color=TEXT)
    axes[0].set_title(run.config["name"], color=TEXT, loc="left")
    return fig


# --- many runs -----------------------------------------------------------------------------------


def plot_sweep(summary: Summary, x: str, y: str = "final.l2_error", hue: str | None = None, *, ax=None,
               log: bool | None = None):
    """Column ``y`` of a sweep summary against the swept option ``x``, one line per value of ``hue``.

    Runs that share ``x`` and ``hue`` (because other options vary too) are
    drawn as separate points. ``log`` defaults to a log scale for errors.
    """
    plt = _plt()
    cols = summary.columns()
    for c in (x, y, hue):
        if c is not None and c not in cols:
            raise KeyError(f"no column {c!r} (have: {', '.join(cols)})")
    xs, ys = cols[x], np.asarray(cols[y], dtype=float)
    categorical = xs.dtype == object
    xvals = list(dict.fromkeys(xs.tolist()))
    pos = {v: i for i, v in enumerate(xvals)} if categorical else None
    groups = list(dict.fromkeys(cols[hue].tolist())) if hue else [None]
    hues = cols[hue] if hue else np.zeros(len(summary), dtype=object)
    # When other options vary too, several runs share an (x, hue) pair: draw points, not lines.
    points = len({(a, b) for a, b in zip(xs.tolist(), hues.tolist())}) < len(summary)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for i, g in enumerate(groups):
        mask = np.ones(len(summary), bool) if g is None else hues == g
        px = np.array([pos[v] for v in xs[mask]], dtype=float) if categorical else np.asarray(xs[mask], dtype=float)
        if points and categorical and len(groups) > 1:
            px = px + 0.5 * (i - (len(groups) - 1) / 2) / len(groups)  # side by side within a category
        order = np.argsort(px, kind="stable")
        ax.plot(px[order], ys[mask][order], color=_color(i), linewidth=0 if points else 2, marker=MARKERS[i % 4],
                markersize=7, label=str(g) if g is not None else None)
    if categorical:
        ax.set_xticks(range(len(xvals)), [str(v) for v in xvals])
    if log if log is not None else ("error" in y and np.nanmin(ys) > 0):
        ax.set_yscale("log")
    ax.set_xlabel(x, color=TEXT)
    ax.set_ylabel(y, color=TEXT)
    if hue:
        ax.legend(title=hue, frameon=False, labelcolor=TEXT)
    _style(ax)
    return ax


def _slope_line(ax, x: np.ndarray, e: np.ndarray, order: float) -> None:
    """A dashed reference line of slope ``order`` through the finest point, below the data."""
    x0, x1 = x.min(), x.max()
    xe = np.array([x0, x1])
    i = int(np.argmin(x))
    ye = 0.5 * e[i] * (xe / x[i]) ** order
    ax.plot(xe, ye, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    # Labelled at the fine end, where lines of different slopes are furthest apart.
    ax.annotate(f"order {order:g}", (x0, ye[0]), xytext=(2, -9), textcoords="offset points", color=MUTED,
                fontsize=8, va="center", ha="left")


def _level_ticks(ax, x: np.ndarray, temporal: bool) -> None:
    """Major ticks at the levels, labelled 1/N where h (or dt) is one over an integer."""
    from matplotlib.ticker import NullFormatter, NullLocator

    def label(v):
        n = 1 / v
        return f"1/{round(n)}" if abs(n - round(n)) < 1e-6 * n else f"{v:.2g}"

    ax.set_xticks(x, [label(v) for v in x])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_convergence(conv: Convergence, norm: str = "l2", *, color_by: str | None = None,
                     panel_by: str | None = None, style_by: str | None = None, fig=None):
    """Errors against h (dt for temporal studies) on log axes, with reference slopes.

    Each study is one line. ``color_by`` (default: the first swept option)
    picks the colour, ``panel_by`` (default: the second) the panel, and
    ``style_by`` (default: the third) the line style; studies that differ
    only in ``style_by`` and agree to plotting accuracy overlap. A dashed
    line of each expected order (or, without expectations, of each rounded
    observed order) runs through the finest point of a study of that order.
    """
    plt = _plt()
    keys = list(conv.studies[0].labels)
    color_by = color_by if color_by is not None else (keys[0] if keys else None)
    rest = [k for k in keys if k != color_by]
    panel_by = panel_by if panel_by is not None else (rest[0] if rest else None)
    rest = [k for k in rest if k != panel_by]
    style_by = style_by if style_by is not None else (rest[0] if rest else None)

    def values(key):
        return list(dict.fromkeys(s.labels.get(key, "") for s in conv.studies)) if key else [None]

    colors, panels, styles = values(color_by), values(panel_by), values(style_by)
    n = len(panels)
    ncols = min(n, 4)
    nrows = math.ceil(n / ncols)
    fig = fig or plt.figure(figsize=(3.6 * ncols + 1.6, 3.4 * nrows), layout="constrained")
    axes = np.atleast_1d(fig.subplots(nrows, ncols, squeeze=False, sharey=True)).ravel()
    for ax, p in zip(axes, panels):
        studies = [s for s in conv.studies if panel_by is None or s.labels.get(panel_by) == p]
        slopes: dict[float, Study] = {}
        for s in studies:
            c = colors.index(s.labels.get(color_by)) if color_by else 0
            st = styles.index(s.labels.get(style_by)) if style_by else 0
            e = s.errors[norm]
            ok = np.isfinite(e)
            label = None
            if st == 0 or len(styles) == 1:
                label = s.labels.get(color_by, s.name) if color_by else s.name
            # The first style is drawn on top with small filled markers, the others below with
            # larger hollow ones, so studies that coincide still show both.
            ax.loglog(s.x[ok], e[ok], color=_color(c), linewidth=2 if st == 0 else 1.5, linestyle=DASHES[st % 4],
                      marker=MARKERS[st % 4], markersize=5 if st == 0 else 9,
                      markerfacecolor="white" if st else _color(c), zorder=3 if st == 0 else 2, label=label)
            order = s.expected if not math.isnan(s.expected) else round(s.order(norm))
            if math.isfinite(order) and order > 0 and order not in slopes:
                slopes[order] = s
        for order, s in sorted(slopes.items()):
            ok = np.isfinite(s.errors[norm])
            _slope_line(ax, s.x[ok], s.errors[norm][ok], order)
        _level_ticks(ax, studies[0].x, studies[0].temporal)
        ax.set_xlabel("dt" if conv.studies[0].temporal else "h", color=TEXT)
        if panel_by:
            ax.set_title(f"{panel_by.rsplit('.', 1)[-1]} {p}", color=TEXT, loc="left")
        _style(ax)
    for ax in axes[n:]:
        ax.set_visible(False)
    axes[0].set_ylabel(f"{norm} error", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    if style_by and len(styles) > 1:
        from matplotlib.lines import Line2D

        handles += [Line2D([], [], color=MUTED, linestyle=DASHES[i % 4], marker=MARKERS[i % 4],
                           markersize=5 if i == 0 else 9, markerfacecolor="white" if i else MUTED)
                    for i in range(len(styles))]
        labels += [f"{style_by.rsplit('.', 1)[-1]} {v}" for v in styles]
    if len(handles) > 1:
        fig.legend(handles, labels, loc="outside right center", frameon=False, labelcolor=TEXT)
    fig.suptitle(conv.name, color=TEXT, x=0.01, ha="left")
    return fig


def save(fig: Any, path: str | Path, dpi: int = 150) -> Path:
    """Save a matplotlib figure and close it."""
    path = Path(path)
    fig.savefig(path, dpi=dpi)
    _plt().close(fig)
    return path

