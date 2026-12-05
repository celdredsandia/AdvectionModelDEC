"""The run config schema, mirroring the C++ reader (``include/advectiondec/config.hpp``).

A config is a YAML mapping with the sections ``mesh``, ``inflow``, ``form``,
``velocity``, ``initial_condition``, ``discretization``, ``time``, ``output``
and ``run``.
:func:`load_config` / :meth:`Config.from_dict` validate it as ``advect``
does, so a sweep finds a bad config before any run starts, and fill in every
default; :meth:`Config.to_dict` gives the resolved config in the shape
``advect --check`` prints (the ``config.yaml`` a run writes). A test runs
both readers on the same configs, so the two cannot drift silently.

Errors are :class:`ConfigError` with the dotted key at fault, as in C++::

    ConfigError: mesh.cells: needs one entry per axis
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from dataclasses import field as _field
from pathlib import Path
from typing import Any

__all__ = [
    "Config",
    "ConfigError",
    "DensityConfig",
    "DiscretizationConfig",
    "FiberComponentConfig",
    "FormConfig",
    "InflowConfig",
    "InitialConditionConfig",
    "MeshConfig",
    "OutputConfig",
    "RunOptions",
    "TimeConfig",
    "VelocityConfig",
    "load_config",
    "time_method_ssp_coefficient",
    "validate_time_method",
]


class ConfigError(ValueError):
    """A config that does not validate; the message starts with the dotted key at fault."""


Params = dict[str, list[float]]

MAPPINGS = ("straight_on_primal", "twisted_on_primal")
BOUNDARIES = ("periodic", "open")
INFLOW_DATA = ("exact", "zero")
SKEW_INFLOW = ("sat", "strong")
ORIENTATIONS = ("straight", "twisted")
REPRESENTATIONS = ("flux", "vector")
RECONSTRUCTIONS = ("centered", "upwind", "weno3", "weno5")
LIE_FORMS = ("cartan", "skew")
UPWIND_SWITCHES = ("sign", "tanh", "algebraic")
FIBER_TERMS = ("gradient", "adjoint")
VELOCITY_FIELDS = ("constant", "solid_body", "vortex", "deformation", "compressible")
BUNDLES = ("scalar", "trivial", "tangent", "cotangent")
PROFILES = ("sine", "gaussian", "cosine_bell", "box")
IMPLICIT_METHODS = ("implicit_midpoint", "crank_nicolson", "sdirk2", "sdirk3")


# --- small readers -------------------------------------------------------------------------------


def _fail(where: str, what: str):
    raise ConfigError(f"{where}: {what}")


def _mapping(node: Any, where: str, allowed: tuple[str, ...]) -> dict:
    if node is None:
        return {}
    if not isinstance(node, dict):
        _fail(where, "expected a mapping")
    for key in node:
        if key not in allowed:
            _fail(where, f"unknown key '{key}' (allowed: {', '.join(sorted(allowed))})")
    return node


def _number(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        _fail(where, "invalid value")
    return float(v)


def _integer(v: Any, where: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        _fail(where, "invalid value")
    return v


def _string(v: Any, where: str) -> str:
    if not isinstance(v, str):
        _fail(where, "invalid value")
    return v


def _boolean(v: Any, where: str) -> bool:
    if not isinstance(v, bool):
        _fail(where, "invalid value")
    return v


def _list(v: Any, where: str, item) -> list:
    values = v if isinstance(v, list) else [v]
    try:
        return [item(x, where) for x in values]
    except ConfigError:
        _fail(where, "expected a number or a list of numbers")


def _names(v: Any, where: str) -> list[str]:
    values = v if isinstance(v, list) else [v]
    if not all(isinstance(x, str) for x in values):
        _fail(where, "expected a name or a list of names")
    return list(values)


def _params(node: Any, where: str) -> Params:
    if node is None:
        return {}
    if not isinstance(node, dict):
        _fail(where, "expected a mapping")
    return {str(k): _list(v, f"{where}.{k}", _number) for k, v in node.items()}


def _one_of(value: str, where: str, allowed: tuple[str, ...]):
    if value not in allowed:
        _fail(where, f"'{value}' is not one of {', '.join(allowed)}")


class _ParamReader:
    """Mirrors ParamReader in src/fields.cpp: known names, value counts, no leftovers."""

    def __init__(self, params: Params, where: str):
        self.params, self.where, self.used = params, where, set()

    def vector(self, key: str, size: int) -> list[float] | None:
        self.used.add(key)
        v = self.params.get(key)
        if v is not None and len(v) != size:
            _fail(f"{self.where}.{key}", f"needs {size} value(s)")
        return v

    def scalar(self, key: str) -> float | None:
        self.used.add(key)
        v = self.params.get(key)
        if v is not None and len(v) != 1:
            _fail(f"{self.where}.{key}", "needs 1 value")
        return None if v is None else v[0]

    def finish(self):
        for k in self.params:
            if k not in self.used:
                _fail(self.where, f"unknown parameter '{k}' (allowed: {', '.join(sorted(self.used))})")


# --- time methods ----------------------------------------------------------------------------------

_SSPRK = re.compile(r"ssprk([1-9][0-9]{0,2})([0-9])")


def validate_time_method(name: str) -> None:
    """Raise :class:`ConfigError` unless ``name`` is a method of ``make_stepper`` (src/stepper.cpp)."""
    if name in ("forward_euler", "ssprk33", "ssprk104", "rk4") + IMPLICIT_METHODS:
        return
    m = _SSPRK.fullmatch(name)
    if m:
        s, p = int(m.group(1)), int(m.group(2))
        if p == 2 and s >= 2:
            return
        if p == 3 and math.isqrt(s) ** 2 == s and s >= 4:
            return
    _fail(
        "time.method",
        f"unknown time method '{name}' (known: forward_euler, ssprk<s>2 for s >= 2, ssprk33, "
        "ssprk<m*m>3 for m >= 2, ssprk104, rk4, implicit_midpoint, crank_nicolson, sdirk2, sdirk3)",
    )


def time_method_ssp_coefficient(name: str) -> float:
    """The SSP coefficient C of a time method (0 for methods that are not SSP), as in C++."""
    validate_time_method(name)
    if name == "forward_euler" or name == "ssprk33":
        return 1.0
    if name == "ssprk104":
        return 6.0
    m = _SSPRK.fullmatch(name)
    if m:
        s, p = int(m.group(1)), int(m.group(2))
        return float(s - 1) if p == 2 else float(s - math.isqrt(s))
    return 0.0


# --- sections --------------------------------------------------------------------------------------


@dataclass
class MeshConfig:
    """The grid: a box ``[origin, origin + lengths]`` with uniform cells.

    ``boundary`` is ``periodic`` or ``open`` per axis (a single name applies
    to every axis). On an open axis the form enters with the inflow data of
    the ``inflow`` section and leaves freely. ``mapping`` defaults to the one
    hosting the form on the primal complex there (``twisted_on_primal`` for a
    twisted form on an open grid) and to ``straight_on_primal`` otherwise; a
    form hosted on the dual complex has its cut boundary cells closed by
    boundary fluxes.
    """

    dim: int = 1
    cells: list[int] = _field(default_factory=list)
    lengths: list[float] = _field(default_factory=list)
    origin: list[float] = _field(default_factory=list)
    boundary: list[str] = _field(default_factory=list)
    mapping: str = ""

    @property
    def open(self) -> bool:
        """Whether any axis is open."""
        return "open" in self.boundary


@dataclass
class InflowConfig:
    """Inflow data on open axes: the exact solution (``exact``) or nothing (``zero``).

    ``skew`` is how the skew form takes them: ``sat`` (a penalty toward the
    data) or ``strong`` (the inflow unknowns are set to the data).
    """

    data: str = "exact"
    skew: str = "sat"


@dataclass
class FormConfig:
    """The advected k-form, scalar or valued in a vector bundle (global Cartesian frame).

    ``bundle`` is ``scalar``, ``trivial`` (``rank`` components, advected one by
    one), ``tangent`` or ``cotangent`` (rank ``dim``). ``rank`` is required for
    ``trivial`` and filled in for the others; only cotangent fibers may be
    ``twisted``.
    """

    degree: int = 0
    orientation: str = "straight"
    bundle: str = "scalar"
    rank: int = 0
    fiber_orientation: str = "straight"


@dataclass
class DensityConfig:
    """A density that weights the velocity: the run advects by ``F / rho_bar``.

    ``F`` is the flux of ``rho u`` and ``rho_bar`` the face average of ``rho``
    (of order ``discretization.density_order``). ``rho`` is a prescribed
    profile, or with ``profile: advected`` the advected form itself, with ``F``
    built from the exact density. ``profile: none`` turns the weighting off.
    """

    profile: str = "none"
    params: Params = _field(default_factory=dict)


@dataclass
class VelocityConfig:
    """The advecting velocity field."""

    field: str = "constant"
    representation: str = "flux"
    params: Params = _field(default_factory=dict)
    density: DensityConfig = _field(default_factory=DensityConfig)


@dataclass
class FiberComponentConfig:
    """One fiber component of a bundle-valued initial condition, ``f(x) sum_I c_I dx^I``."""

    profile: str = "sine"
    params: Params = _field(default_factory=dict)
    components: list[float] = _field(default_factory=list)


@dataclass
class InitialConditionConfig:
    """The initial k-form ``f(x) sum_I c_I dx^I``.

    For a bundle of rank r every fiber component is this form, unless
    ``fiber`` lists r entries. Each entry takes the keys it leaves out from
    here (but not ``params`` when it names a different profile); the
    validated config holds every entry in full.
    """

    profile: str = "sine"
    params: Params = _field(default_factory=dict)
    components: list[float] = _field(default_factory=list)
    fiber: list[FiberComponentConfig] = _field(default_factory=list)


@dataclass
class DiscretizationConfig:
    """The interior product scheme."""

    reconstruction: str = "weno5"
    weno_epsilon: float = 1.0
    velocity_order: int = 2
    lie_form: str = "cartan"
    upwind_switch: str = "sign"
    switch_width: float = 0.0
    fiber_term: str = "gradient"
    density_order: int = 2


@dataclass
class TimeConfig:
    """Time integration."""

    method: str = "ssprk33"
    cfl: float = 0.5
    scale_cfl_by_ssp: bool = True
    dt: float = 0.0
    final_time: float = 1.0


@dataclass
class OutputConfig:
    """What a run writes."""

    directory: str = "output"
    diagnostics_every: int = 1
    snapshots_every: int = 0
    write_exact: bool = True


@dataclass
class RunOptions:
    """How a run is launched: MPI ranks for the batch runner, and PETSc options (no leading ``-``)."""

    ranks: int = 1
    petsc_options: dict[str, str] = _field(default_factory=dict)


_SECTIONS = ("name", "mesh", "inflow", "form", "velocity", "initial_condition", "discretization", "time", "output", "run")


@dataclass
class Config:
    """A complete, validated run configuration (see the module docstring)."""

    name: str = "run"
    mesh: MeshConfig = _field(default_factory=MeshConfig)
    inflow: InflowConfig = _field(default_factory=InflowConfig)
    form: FormConfig = _field(default_factory=FormConfig)
    velocity: VelocityConfig = _field(default_factory=VelocityConfig)
    initial_condition: InitialConditionConfig = _field(default_factory=InitialConditionConfig)
    discretization: DiscretizationConfig = _field(default_factory=DiscretizationConfig)
    time: TimeConfig = _field(default_factory=TimeConfig)
    output: OutputConfig = _field(default_factory=OutputConfig)
    run: RunOptions = _field(default_factory=RunOptions)

    # -- reading --

    @classmethod
    def from_dict(cls, d: Any) -> Config:
        """Read and validate a config mapping (as loaded from YAML); raises :class:`ConfigError`."""
        if d is None:
            raise ConfigError("config is empty")
        root = _mapping(d, "config", _SECTIONS)
        c = cls()
        if "name" in root:
            v = root["name"]
            if isinstance(v, bool) or not isinstance(v, (str, int, float)):
                _fail("config.name", "invalid value")
            c.name = str(v)

        if "mesh" not in root:
            _fail("config", "missing 'mesh'")
        m = _mapping(root["mesh"], "mesh", ("dim", "cells", "lengths", "origin", "boundary", "mapping"))
        if "dim" in m:
            c.mesh.dim = _integer(m["dim"], "mesh.dim")
        if "cells" in m:
            c.mesh.cells = _list(m["cells"], "mesh.cells", _integer)
            if not isinstance(m["cells"], list):
                c.mesh.cells = c.mesh.cells * c.mesh.dim
        if "lengths" in m:
            c.mesh.lengths = _list(m["lengths"], "mesh.lengths", _number)
        if "origin" in m:
            c.mesh.origin = _list(m["origin"], "mesh.origin", _number)
        if "boundary" in m:
            c.mesh.boundary = _names(m["boundary"], "mesh.boundary")
            if not isinstance(m["boundary"], list):
                c.mesh.boundary = c.mesh.boundary * c.mesh.dim
        if "mapping" in m:
            c.mesh.mapping = _string(m["mapping"], "mesh.mapping")
        if "inflow" in root:
            i = _mapping(root["inflow"], "inflow", ("data", "skew"))
            if "data" in i:
                c.inflow.data = _string(i["data"], "inflow.data")
            if "skew" in i:
                c.inflow.skew = _string(i["skew"], "inflow.skew")

        f = _mapping(root.get("form"), "form", ("degree", "orientation", "bundle", "rank", "fiber_orientation"))
        if "degree" in f:
            c.form.degree = _integer(f["degree"], "form.degree")
        if "orientation" in f:
            c.form.orientation = _string(f["orientation"], "form.orientation")
        if "bundle" in f:
            c.form.bundle = _string(f["bundle"], "form.bundle")
        if "rank" in f:
            c.form.rank = _integer(f["rank"], "form.rank")
        if "fiber_orientation" in f:
            c.form.fiber_orientation = _string(f["fiber_orientation"], "form.fiber_orientation")

        v = _mapping(root.get("velocity"), "velocity", ("field", "representation", "params", "density"))
        if "field" in v:
            c.velocity.field = _string(v["field"], "velocity.field")
        if "representation" in v:
            c.velocity.representation = _string(v["representation"], "velocity.representation")
        c.velocity.params = _params(v.get("params"), "velocity.params")
        if "density" in v:
            rho = _mapping(v["density"], "velocity.density", ("profile", "params"))
            if "profile" in rho:
                c.velocity.density.profile = _string(rho["profile"], "velocity.density.profile")
            c.velocity.density.params = _params(rho.get("params"), "velocity.density.params")

        ic = _mapping(root.get("initial_condition"), "initial_condition",
                      ("profile", "params", "components", "fiber"))
        out = c.initial_condition
        if "profile" in ic:
            out.profile = _string(ic["profile"], "initial_condition.profile")
        out.params = _params(ic.get("params"), "initial_condition.params")
        if "components" in ic:
            out.components = _list(ic["components"], "initial_condition.components", _number)
        if "fiber" in ic:
            if not isinstance(ic["fiber"], list):
                _fail("initial_condition.fiber", "expected a list")
            for i, entry in enumerate(ic["fiber"]):
                where = f"initial_condition.fiber[{i}]"
                e = _mapping(entry, where, ("profile", "params", "components"))
                fc = FiberComponentConfig(out.profile, dict(out.params), list(out.components))
                if "profile" in e:
                    fc.profile = _string(e["profile"], f"{where}.profile")
                if fc.profile != out.profile:
                    fc.params = {}
                if "params" in e:
                    fc.params = _params(e["params"], f"{where}.params")
                if "components" in e:
                    fc.components = _list(e["components"], f"{where}.components", _number)
                out.fiber.append(fc)

        dd = _mapping(
            root.get("discretization"),
            "discretization",
            ("reconstruction", "weno_epsilon", "velocity_order", "lie_form", "upwind_switch", "switch_width",
             "fiber_term", "density_order"),
        )
        if "reconstruction" in dd:
            c.discretization.reconstruction = _string(dd["reconstruction"], "discretization.reconstruction")
        if "weno_epsilon" in dd:
            c.discretization.weno_epsilon = _number(dd["weno_epsilon"], "discretization.weno_epsilon")
        if "velocity_order" in dd:
            c.discretization.velocity_order = _integer(dd["velocity_order"], "discretization.velocity_order")
        if "lie_form" in dd:
            c.discretization.lie_form = _string(dd["lie_form"], "discretization.lie_form")
        if "upwind_switch" in dd:
            c.discretization.upwind_switch = _string(dd["upwind_switch"], "discretization.upwind_switch")
        if "switch_width" in dd:
            c.discretization.switch_width = _number(dd["switch_width"], "discretization.switch_width")
        if "fiber_term" in dd:
            c.discretization.fiber_term = _string(dd["fiber_term"], "discretization.fiber_term")
        if "density_order" in dd:
            c.discretization.density_order = _integer(dd["density_order"], "discretization.density_order")

        t = _mapping(root.get("time"), "time", ("method", "cfl", "scale_cfl_by_ssp", "dt", "final_time"))
        if "method" in t:
            c.time.method = _string(t["method"], "time.method")
        if "cfl" in t:
            c.time.cfl = _number(t["cfl"], "time.cfl")
        if "scale_cfl_by_ssp" in t:
            c.time.scale_cfl_by_ssp = _boolean(t["scale_cfl_by_ssp"], "time.scale_cfl_by_ssp")
        if "dt" in t:
            c.time.dt = _number(t["dt"], "time.dt")
        if "final_time" in t:
            c.time.final_time = _number(t["final_time"], "time.final_time")

        o = _mapping(root.get("output"), "output", ("directory", "diagnostics_every", "snapshots_every", "write_exact"))
        if "directory" in o:
            c.output.directory = _string(o["directory"], "output.directory")
        if "diagnostics_every" in o:
            c.output.diagnostics_every = _integer(o["diagnostics_every"], "output.diagnostics_every")
        if "snapshots_every" in o:
            c.output.snapshots_every = _integer(o["snapshots_every"], "output.snapshots_every")
        if "write_exact" in o:
            c.output.write_exact = _boolean(o["write_exact"], "output.write_exact")

        r = _mapping(root.get("run"), "run", ("ranks", "petsc_options"))
        if "ranks" in r:
            c.run.ranks = _integer(r["ranks"], "run.ranks")
        if r.get("petsc_options") is not None:
            po = r["petsc_options"]
            if not isinstance(po, dict):
                _fail("run.petsc_options", "expected a mapping")
            for key, value in po.items():
                key = str(key).removeprefix("-")
                if isinstance(value, (dict, list)) or value is None:
                    _fail(f"run.petsc_options.{key}", "expected a single value")
                c.run.petsc_options[key] = _yaml_scalar_text(value)

        c._validate()
        return c

    def _validate(self) -> None:
        """Mirrors validate() in src/config.cpp and the field and profile factories in src/fields.cpp."""
        m = self.mesh
        if not 1 <= m.dim <= 3:
            _fail("mesh.dim", "must be 1, 2 or 3")
        if len(m.cells) != m.dim:
            _fail("mesh.cells", "needs one entry per axis")
        if any(n < 4 for n in m.cells):
            _fail("mesh.cells", "needs at least 4 cells per axis")
        if not m.lengths:
            m.lengths = [1.0] * m.dim
        if not m.origin:
            m.origin = [0.0] * m.dim
        if len(m.lengths) != m.dim:
            _fail("mesh.lengths", "needs one entry per axis")
        if len(m.origin) != m.dim:
            _fail("mesh.origin", "needs one entry per axis")
        if not all(L > 0 for L in m.lengths):
            _fail("mesh.lengths", "must be positive")
        if not m.boundary:
            m.boundary = ["periodic"] * m.dim
        if len(m.boundary) != m.dim:
            _fail("mesh.boundary", "needs one entry per axis")
        for b in m.boundary:
            _one_of(b, "mesh.boundary", BOUNDARIES)
        if not m.mapping:
            m.mapping = "twisted_on_primal" if m.open and self.form.orientation == "twisted" else "straight_on_primal"
        _one_of(m.mapping, "mesh.mapping", MAPPINGS)

        if not 0 <= self.form.degree <= m.dim:
            _fail("form.degree", "must be between 0 and mesh.dim")
        _one_of(self.form.orientation, "form.orientation", ORIENTATIONS)
        f = self.form
        _one_of(f.bundle, "form.bundle", BUNDLES)
        _one_of(f.fiber_orientation, "form.fiber_orientation", ORIENTATIONS)
        if f.fiber_orientation == "twisted" and f.bundle != "cotangent":
            _fail("form.fiber_orientation", "only cotangent fibers may be twisted")
        if f.bundle == "trivial":
            if f.rank < 1:
                _fail("form.rank", "a trivial bundle needs a rank of at least 1")
            if f.rank > 9:
                _fail("form.rank", "must be at most 9")
        else:
            r = 1 if f.bundle == "scalar" else m.dim
            if f.rank not in (0, r):
                _fail("form.rank", f"a {f.bundle} bundle has rank {r}")
            f.rank = r
        _one_of(self.velocity.representation, "velocity.representation", REPRESENTATIONS)

        d = self.discretization
        _one_of(d.reconstruction, "discretization.reconstruction", RECONSTRUCTIONS)
        if not d.weno_epsilon > 0:
            _fail("discretization.weno_epsilon", "must be positive")
        if d.velocity_order not in (2, 4, 6):
            _fail("discretization.velocity_order", "must be 2, 4 or 6")
        _one_of(d.lie_form, "discretization.lie_form", LIE_FORMS)
        if d.lie_form == "skew" and d.reconstruction != "centered":
            _fail("discretization.lie_form", "skew needs discretization.reconstruction: centered")
        _one_of(d.upwind_switch, "discretization.upwind_switch", UPWIND_SWITCHES)
        if d.switch_width < 0:
            _fail("discretization.switch_width", "must not be negative")
        if d.upwind_switch != "sign" and not d.switch_width > 0:
            _fail("discretization.switch_width", "must be positive for a smooth upwind switch")
        _one_of(d.fiber_term, "discretization.fiber_term", FIBER_TERMS)
        if d.fiber_term == "adjoint":
            if (f.bundle != "cotangent" or f.degree != m.dim or f.orientation != "twisted"
                    or f.fiber_orientation != "straight"):
                _fail("discretization.fiber_term", "adjoint needs a covector-valued twisted top-degree form "
                                                   "(form.bundle: cotangent, form.degree: mesh.dim, form.orientation: "
                                                   "twisted, straight fibers)")
            if self.velocity.representation != "vector":
                _fail("discretization.fiber_term", "adjoint needs velocity.representation: vector")
            if m.open and m.mapping != "twisted_on_primal":
                _fail("discretization.fiber_term", "adjoint on open grids needs the form on the primal complex "
                                                   "(mesh.mapping: twisted_on_primal, the default)")
            if m.open and d.velocity_order != 2:
                _fail("discretization.fiber_term", "adjoint on open grids needs discretization.velocity_order: 2")
            if d.lie_form != "cartan":
                _fail("discretization.fiber_term", "adjoint needs discretization.lie_form: cartan")
        if d.density_order not in (2, 4):
            _fail("discretization.density_order", "must be 2 or 4")
        rho = self.velocity.density
        if rho.profile != "none":
            if self.velocity.representation != "flux":
                _fail("velocity.density", "density weighting needs velocity.representation: flux")
            if d.lie_form != "cartan":
                _fail("velocity.density", "density weighting needs discretization.lie_form: cartan")
            if rho.profile == "advected":
                if f.degree != m.dim or f.orientation != "twisted" or f.bundle != "scalar":
                    _fail("velocity.density", "advected needs a scalar twisted top-degree form (the density)")
                if rho.params:
                    _fail("velocity.density.params", "advected takes no parameters")
                if m.open and m.mapping != "twisted_on_primal":
                    _fail("velocity.density", "advected on open grids needs the density on the primal complex "
                                              "(mesh.mapping: twisted_on_primal, the default)")
            else:
                self._validate_profile(rho.profile, rho.params, "velocity.density")
            if d.density_order == 4 and m.open and m.mapping != "twisted_on_primal":
                _fail("discretization.density_order", "4 on open grids needs the density on the primal complex "
                                                      "(mesh.mapping: twisted_on_primal, the default)")
        _one_of(self.inflow.data, "inflow.data", INFLOW_DATA)
        _one_of(self.inflow.skew, "inflow.skew", SKEW_INFLOW)

        t = self.time
        if not t.final_time > 0:
            _fail("time.final_time", "must be positive")
        if t.dt < 0:
            _fail("time.dt", "must not be negative")
        if t.dt == 0 and not t.cfl > 0:
            _fail("time.cfl", "must be positive when time.dt is not set")
        validate_time_method(t.method)

        if self.run.ranks < 1:
            _fail("run.ranks", "must be at least 1")
        for k, v in self.run.petsc_options.items():
            if not k or k[0] in " \t-" or any(ch in k for ch in " \t"):
                _fail("run.petsc_options", f"invalid option name '{k}'")
            if any(ch in v for ch in '"\\\n'):
                _fail(f"run.petsc_options.{k}", "values may not contain quotes, backslashes or newlines")

        o = self.output
        if o.diagnostics_every < 1:
            _fail("output.diagnostics_every", "must be at least 1")
        if o.snapshots_every < 0:
            _fail("output.snapshots_every", "must not be negative")

        steady, divergence_free, flow_known = self._validate_velocity()
        if d.lie_form == "skew" and not (steady and divergence_free):
            _fail("discretization.lie_form", "skew needs a steady, divergence-free velocity field")
        if rho.profile == "advected" and not flow_known:
            _fail("velocity.density", "advected builds the mass flux from the exact solution, which needs a velocity "
                                      "field whose flow map is known at all times (constant, solid_body, vortex)")
        if m.open:
            dual_hosted = (f.orientation == "twisted") != (m.mapping == "twisted_on_primal")
            if d.lie_form == "skew" and (f.degree != 0 or dual_hosted):
                _fail("discretization.lie_form", "on open grids skew supports 0-forms hosted on the primal complex "
                                                 "only (the default mapping)")
            if self.inflow.data == "exact" and not flow_known:
                _fail("inflow.data", "exact needs a velocity field whose flow map is known at all times (constant, "
                                     "solid_body, vortex); use zero")
        if not m.open and self.velocity.field == "solid_body" and f.bundle in ("tangent", "cotangent"):
            _fail("velocity.field", "solid_body is not periodic, and the jump of its gradient at the box boundary "
                                    "makes tangent and cotangent advection unstable; use vortex, or open boundaries")
        if d.lie_form == "skew" and f.bundle not in ("scalar", "trivial"):
            _fail("discretization.lie_form", "skew needs a scalar or trivial bundle")
        ic = self.initial_condition
        if ic.fiber and len(ic.fiber) != f.rank:
            _fail("initial_condition.fiber", f"needs one entry per fiber component (form.rank = {f.rank})")
        self._validate_initial_condition()

    def _validate_velocity(self) -> tuple[bool, bool, bool]:
        """Check the velocity field; returns (steady, divergence-free, flow map known at all times)."""
        n, v = self.mesh.dim, self.velocity
        p = _ParamReader(v.params, "velocity.params")
        if v.field == "constant":
            p.vector("velocity", n)
            steady, divergence_free = True, True
        elif v.field == "solid_body":
            if n < 2:
                _fail("velocity.field", "solid_body needs dim 2 or 3")
            p.scalar("omega")
            p.vector("center", n)
            if n == 3:
                axis = p.vector("axis", 3)
                if axis is not None and not math.hypot(*axis) > 0:
                    _fail("velocity.params.axis", "must be non-zero")
            steady, divergence_free = True, True
        elif v.field == "vortex":
            if n < 2:
                _fail("velocity.field", "vortex needs dim 2 or 3")
            p.scalar("omega")
            p.vector("center", n)
            axis = p.vector("axis", 3) if n == 3 else None
            L = min(self.mesh.lengths)
            r0 = p.scalar("inner_radius")
            r1 = p.scalar("outer_radius")
            if axis is not None and not math.hypot(*axis) > 0:
                _fail("velocity.params.axis", "must be non-zero")
            r0 = 0.2 * L if r0 is None else r0
            r1 = 0.45 * L if r1 is None else r1
            if not (r0 >= 0 and r1 > r0):
                _fail("velocity.params", "needs 0 <= inner_radius < outer_radius")
            if r1 > 0.5 * L * (1 + 1e-12):
                _fail("velocity.params.outer_radius", "must be at most half the shortest box side")
            steady, divergence_free = True, True
        elif v.field == "deformation":
            if n < 2:
                _fail("velocity.field", "deformation needs dim 2 or 3")
            period = p.scalar("period")
            if period is not None and not period > 0:
                _fail("velocity.params.period", "must be positive")
            steady, divergence_free = False, True
        elif v.field == "compressible":
            eps = p.scalar("epsilon")
            speed = p.scalar("speed")
            axis = p.scalar("axis")
            if axis is not None and axis != round(axis):
                _fail("velocity.params.axis", "must be an integer")
            if eps is not None and not abs(eps) < 1:
                _fail("velocity.params.epsilon", "must satisfy |epsilon| < 1")
            if speed is not None and not speed != 0:
                _fail("velocity.params.speed", "must be non-zero")
            if axis is not None and not 0 <= axis < n:
                _fail("velocity.params.axis", "must be an axis of the mesh")
            steady, divergence_free = True, (0.5 if eps is None else eps) == 0
        else:
            _fail("velocity.field", f"unknown field '{v.field}' (known: {', '.join(VELOCITY_FIELDS)})")
        p.finish()
        return steady, divergence_free, v.field in ("constant", "solid_body", "vortex")

    def _validate_profile(self, profile: str, params: Params, where: str) -> None:
        n = self.mesh.dim
        p = _ParamReader(params, f"{where}.params")
        if profile == "sine":
            p.vector("wavenumbers", n)
            p.scalar("offset")
        elif profile in ("gaussian", "cosine_bell"):
            p.vector("center", n)
            s = p.scalar("width" if profile == "gaussian" else "radius")
            if s is not None and not s > 0:
                _fail(f"{where}.params", "width or radius must be positive")
        elif profile == "box":
            p.vector("center", n)
            p.vector("half_widths", n)
        else:
            _fail(f"{where}.profile", f"unknown profile '{profile}' (known: {', '.join(PROFILES)})")
        p.finish()

    def _validate_initial_condition(self) -> None:
        n, ic = self.mesh.dim, self.initial_condition
        count = math.comb(n, self.form.degree)
        self._validate_profile(ic.profile, ic.params, "initial_condition")
        entries = [(f"initial_condition.fiber[{i}]", e.profile, e.params, e.components)
                   for i, e in enumerate(ic.fiber)] or [("initial_condition", ic.profile, ic.params, ic.components)]
        for where, profile, params, components in entries:
            self._validate_profile(profile, params, where)
            if components and len(components) != count:
                _fail(f"{where}.components", f"a {self.form.degree}-form in {n}D has {count} component(s)")

    # -- writing --

    def to_dict(self) -> dict[str, Any]:
        """The resolved config, every default filled in, in the shape ``advect --check`` prints."""
        ic: dict[str, Any] = {"profile": self.initial_condition.profile, "params": dict(self.initial_condition.params)}
        if self.initial_condition.components:
            ic["components"] = list(self.initial_condition.components)
        if self.initial_condition.fiber:
            ic["fiber"] = []
            for e in self.initial_condition.fiber:
                entry: dict[str, Any] = {"profile": e.profile, "params": dict(e.params)}
                if e.components:
                    entry["components"] = list(e.components)
                ic["fiber"].append(entry)
        return {
            "name": self.name,
            "mesh": {
                "dim": self.mesh.dim,
                "cells": list(self.mesh.cells),
                "lengths": list(self.mesh.lengths),
                "origin": list(self.mesh.origin),
                "boundary": list(self.mesh.boundary),
                "mapping": self.mesh.mapping,
            },
            "inflow": {"data": self.inflow.data, "skew": self.inflow.skew},
            "form": {
                "degree": self.form.degree,
                "orientation": self.form.orientation,
                "bundle": self.form.bundle,
                "rank": self.form.rank,
                "fiber_orientation": self.form.fiber_orientation,
            },
            "velocity": {
                "field": self.velocity.field,
                "representation": self.velocity.representation,
                "params": dict(self.velocity.params),
                "density": {"profile": self.velocity.density.profile, "params": dict(self.velocity.density.params)},
            },
            "initial_condition": ic,
            "discretization": {
                "reconstruction": self.discretization.reconstruction,
                "weno_epsilon": self.discretization.weno_epsilon,
                "velocity_order": self.discretization.velocity_order,
                "lie_form": self.discretization.lie_form,
                "upwind_switch": self.discretization.upwind_switch,
                "switch_width": self.discretization.switch_width,
                "fiber_term": self.discretization.fiber_term,
                "density_order": self.discretization.density_order,
            },
            "time": {
                "method": self.time.method,
                "cfl": self.time.cfl,
                "scale_cfl_by_ssp": self.time.scale_cfl_by_ssp,
                "dt": self.time.dt,
                "final_time": self.time.final_time,
            },
            "output": {
                "directory": self.output.directory,
                "diagnostics_every": self.output.diagnostics_every,
                "snapshots_every": self.output.snapshots_every,
                "write_exact": self.output.write_exact,
            },
            "run": {"ranks": self.run.ranks, "petsc_options": dict(self.run.petsc_options)},
        }

    def to_yaml(self) -> str:
        """The resolved config as YAML; ``advect`` reads it back to the same config."""
        import yaml

        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=None)

    def write(self, path: str | Path) -> None:
        """Write :meth:`to_yaml` to ``path``."""
        Path(path).write_text(self.to_yaml())

    @property
    def implicit(self) -> bool:
        """Whether the time method is implicit (a run that takes PETSc solver options)."""
        return self.time.method in IMPLICIT_METHODS


def _yaml_scalar_text(value: Any) -> str:
    """The text of a YAML scalar as yaml-cpp's ``Scalar()`` gives it, for the common cases."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e16:
        return repr(value)  # 1.0 stays "1.0"
    return str(value)


def load_config(source: str | Path | dict) -> Config:
    """Read and validate a config from a YAML file or a mapping."""
    if isinstance(source, dict):
        return Config.from_dict(source)
    import yaml

    with open(source) as f:
        try:
            d = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigError(f"YAML: {e}") from e
    return Config.from_dict(d)
