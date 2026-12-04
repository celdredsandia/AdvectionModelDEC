"""Parameter sweeps: one base config, many runs.

A sweep file names a base config and the keys to vary::

    name: translate_1d_sweep               # default: the base config's name
    base: ../examples/translate_1d.yaml    # a path (relative to this file) or an inline config
    set:                                   # dotted keys set in every run (optional)
      time.final_time: 0.5
    sweep:
      discretization.reconstruction: [upwind, weno3, weno5]   # an axis: a list of values
      initial_condition:                   # an axis with labels: label -> value
        sine: {profile: sine}
        bell: {profile: cosine_bell, params: {radius: 0.2}}
      time.method: [ssprk33, sdirk3]
      zip:                                 # keys that advance together form one axis
        mesh.cells: [32, 64, 128]
        output.snapshots_every: [8, 16, 32]
    exclude:                               # drop the combinations that match every key of a rule
      - {discretization.reconstruction: weno5, time.method: sdirk3}

The runs are the Cartesian product of the axes (here 3 x 2 x 2 x 3), in the
order the axes are written, the last varying fastest. ``zip`` holds one
group (a mapping) or several (a list of mappings); the lists in a group
must have the same length. A value replaces what the base config has at
that key, whole: a mapping value replaces the section, so the ``bell``
option above has only the ``radius`` it gives. An ``exclude`` rule matches
a value, or the label of a labelled option.

Each run is named by its options, ``<key>-<label>`` joined by ``__`` with
the key shortened to its last component (``reconstruction-weno5__ic...``);
a ``zip`` group is named by its first key. Labels are the values themselves
for numbers and strings, joined by ``x`` for lists (``cells-32x32``);
mapping values need labels. :func:`write_sweep` writes
``<out>/<run>/input.yaml`` for each run (the resolved config, validated as
``advect`` would) and the manifest ``<out>/sweep.yaml``.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from advectiondec_tools.config import Config, ConfigError

__all__ = ["Sweep", "SweepError", "SweepRun", "load_sweep", "read_manifest", "write_sweep"]

MANIFEST = "sweep.yaml"
INPUT = "input.yaml"


class SweepError(ValueError):
    """A sweep file that cannot be expanded, or whose runs do not validate."""


# --- dotted keys ---------------------------------------------------------------------------------


def get_key(d: dict, key: str, default: Any = None) -> Any:
    """The value at a dotted key of a nested mapping, or ``default``."""
    node: Any = d
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_key(d: dict, key: str, value: Any) -> None:
    """Set the value at a dotted key, creating the mappings on the way."""
    parts = key.split(".")
    node = d
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = node[part] = {}
        node = child
    node[parts[-1]] = _copy(value)


def _copy(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _copy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_copy(x) for x in v]
    return v


# --- labels --------------------------------------------------------------------------------------

_UNSAFE = re.compile(r"[^A-Za-z0-9._+-]+")


def label_of(value: Any, key: str) -> str:
    """The label of an unlabelled option: the value itself, made safe for a directory name."""
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, float):
        text = f"{value:g}"
    elif isinstance(value, (int, str)):
        text = str(value)
    elif isinstance(value, list) and all(not isinstance(x, (list, dict)) for x in value):
        text = "x".join(label_of(x, key) for x in value)
    else:
        raise SweepError(f"sweep.{key}: give the options labels (a mapping label -> value) for values like {value!r}")
    text = _UNSAFE.sub("_", text).strip("_")
    if not text:
        raise SweepError(f"sweep.{key}: option {value!r} gives an empty label; give the options labels")
    return text


@dataclass
class _Axis:
    keys: list[str]  # one key, or the keys of a zip group
    labels: list[str]  # the name of option i: the label of the first key
    values: list[list[Any]]  # values[i][j]: option i, key j
    key_labels: list[list[str]]  # key_labels[i][j]: the label of values[i][j]

    def __len__(self) -> int:
        return len(self.labels)


def _options(key: str, spec: Any) -> tuple[list[str], list[Any]]:
    if isinstance(spec, dict):
        if not spec:
            raise SweepError(f"sweep.{key}: no options")
        return [_UNSAFE.sub("_", str(k)) for k in spec], list(spec.values())
    if isinstance(spec, list):
        if not spec:
            raise SweepError(f"sweep.{key}: no options")
        return [label_of(v, key) for v in spec], list(spec)
    raise SweepError(f"sweep.{key}: expected a list of values or a mapping label -> value")


def _axes(spec: Any) -> list[_Axis]:
    if spec is None:
        return []
    if not isinstance(spec, dict):
        raise SweepError("sweep: expected a mapping of dotted keys to options")
    axes = []
    for key, options in spec.items():
        if key == "zip":
            groups = options if isinstance(options, list) else [options]
            for g, group in enumerate(groups):
                if not isinstance(group, dict) or not group:
                    raise SweepError("sweep.zip: expected a mapping of dotted keys to options, or a list of them")
                keys = list(group)
                parsed = [_options(k, group[k]) for k in keys]
                n = {len(labels) for labels, _ in parsed}
                if len(n) != 1:
                    raise SweepError(f"sweep.zip: the options of {', '.join(keys)} differ in length")
                labels = parsed[0][0]
                values = [[vals[i] for _, vals in parsed] for i in range(len(labels))]
                key_labels = [[labs[i] for labs, _ in parsed] for i in range(len(labels))]
                axes.append(_Axis(keys, labels, values, key_labels))
        else:
            labels, values = _options(key, options)
            axes.append(_Axis([key], labels, [[v] for v in values], [[label] for label in labels]))
    for axis in axes:
        if len(set(axis.labels)) != len(axis.labels):
            raise SweepError(f"sweep.{axis.keys[0]}: two options have the same label ({', '.join(axis.labels)})")
    return axes


def _short_names(axes: list[_Axis]) -> list[str]:
    full = [a.keys[0] for a in axes]
    last = [k.rsplit(".", 1)[-1] for k in full]
    return [s if last.count(s) == 1 else f for s, f in zip(last, full)]


# --- the sweep -----------------------------------------------------------------------------------


@dataclass
class SweepRun:
    """One run of a sweep: its name, its config (a validated :class:`Config`) and its options."""

    name: str
    config: Config
    params: dict[str, Any] = field(default_factory=dict)  # dotted key -> value
    labels: dict[str, str] = field(default_factory=dict)  # dotted key -> label


@dataclass
class Sweep:
    """A parsed sweep file (see the module docstring)."""

    name: str
    base: dict[str, Any]
    set: dict[str, Any] = field(default_factory=dict)
    axes: list[_Axis] = field(default_factory=list)
    exclude: list[dict[str, Any]] = field(default_factory=list)
    source: Path | None = None

    @classmethod
    def from_dict(cls, d: Any, root: str | Path = ".", source: Path | None = None) -> Sweep:
        """Parse a sweep mapping; a ``base`` path is relative to ``root``."""
        import yaml

        if not isinstance(d, dict):
            raise SweepError("a sweep file is a mapping with 'base' and 'sweep'")
        unknown = set(d) - {"name", "base", "set", "sweep", "exclude"}
        if unknown:
            raise SweepError(f"unknown key(s) {', '.join(sorted(unknown))} (allowed: base, exclude, name, set, sweep)")
        if "base" not in d:
            raise SweepError("missing 'base' (a config file or an inline config)")
        base = d["base"]
        if isinstance(base, str):
            path = Path(root) / base
            try:
                base = yaml.safe_load(path.read_text())
            except OSError as e:
                raise SweepError(f"base: cannot read {path}: {e.strerror}") from e
        if not isinstance(base, dict):
            raise SweepError("base: expected a config file or an inline config mapping")
        overrides = d.get("set") or {}
        if not isinstance(overrides, dict):
            raise SweepError("set: expected a mapping of dotted keys to values")
        exclude = d.get("exclude") or []
        if not isinstance(exclude, list) or not all(isinstance(r, dict) and r for r in exclude):
            raise SweepError("exclude: expected a list of mappings of dotted keys to values")
        name = d.get("name") or base.get("name") or "sweep"
        return cls(str(name), base, overrides, _axes(d.get("sweep")), exclude, source)

    def _excluded(self, config: dict, labels: dict[str, str]) -> bool:
        def match(key, want):
            return get_key(config, key, _MISSING) == want or labels.get(key) == str(want)

        return any(all(match(k, v) for k, v in rule.items()) for rule in self.exclude)

    def runs(self) -> list[SweepRun]:
        """The runs, validated; raises :class:`SweepError` listing every run that does not validate."""
        short = _short_names(self.axes)
        runs, errors, names = [], [], {}
        for choice in itertools.product(*(range(len(a)) for a in self.axes)):
            config = _copy(self.base)
            for key, value in self.set.items():
                set_key(config, key, value)
            params, labels, parts = {}, {}, []
            for axis, s, i in zip(self.axes, short, choice):
                for key, value, label in zip(axis.keys, axis.values[i], axis.key_labels[i]):
                    set_key(config, key, value)
                    params[key] = _copy(value)
                    labels[key] = label
                parts.append(f"{s}-{axis.labels[i]}")
            if self._excluded(config, labels):
                continue
            run_name = "__".join(parts) or "base"
            if run_name in names:
                raise SweepError(f"two runs are both named {run_name}; give the options distinct labels")
            names[run_name] = True
            config["name"] = f"{self.name}__{run_name}" if parts else self.name
            try:
                cfg = Config.from_dict(config)
            except ConfigError as e:
                errors.append(f"{run_name}: {e}")
                continue
            runs.append(SweepRun(run_name, cfg, params, labels))
        if errors:
            more = "" if len(errors) <= 10 else f"\n  ... and {len(errors) - 10} more"
            raise SweepError(
                f"{len(errors)} run(s) do not validate (drop them with 'exclude'):\n  "
                + "\n  ".join(errors[:10])
                + more
            )
        if not runs:
            raise SweepError("the sweep has no runs (every combination is excluded)")
        return runs

    @property
    def keys(self) -> list[str]:
        """The swept dotted keys, in order."""
        return [k for a in self.axes for k in a.keys]


_MISSING = object()


def load_sweep(path: str | Path) -> Sweep:
    """Read a sweep file."""
    import yaml

    path = Path(path)
    try:
        d = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise SweepError(f"{path}: YAML: {e}") from e
    return Sweep.from_dict(d, path.parent, path)


def write_sweep(sweep: Sweep | str | Path, out: str | Path | None = None, *, force: bool = False) -> list[SweepRun]:
    """Write the runs of a sweep: ``<out>/<run>/input.yaml`` and the manifest ``<out>/sweep.yaml``.

    ``out`` defaults to ``runs/<sweep name>``. Each config's
    ``output.directory`` is its run directory. Writing the same sweep again
    leaves existing inputs (and so finished runs) alone; an input that would
    change is an error unless ``force``.
    """
    import yaml

    if not isinstance(sweep, Sweep):
        sweep = load_sweep(sweep)
    out = Path(out) if out is not None else Path("runs") / sweep.name
    runs = sweep.runs()
    texts = {}
    for r in runs:
        r.config.output.directory = str(out / r.name)
        texts[r.name] = r.config.to_yaml()
        path = out / r.name / INPUT
        if path.exists() and path.read_text() != texts[r.name] and not force:
            raise SweepError(f"{path} exists with a different config; pass force=True (--force) to replace it")
    for r in runs:
        path = out / r.name / INPUT
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != texts[r.name]:
            path.write_text(texts[r.name])
    manifest = {
        "name": sweep.name,
        "source": str(sweep.source) if sweep.source else None,
        "keys": sweep.keys,
        "runs": [{"name": r.name, "params": r.params, "labels": r.labels} for r in runs],
    }
    (out / MANIFEST).write_text(
        "# Written by advect-runs sweep; the runner and the summary read it.\n"
        + yaml.safe_dump(manifest, sort_keys=False, default_flow_style=None)
    )
    return runs


def read_manifest(directory: str | Path) -> dict[str, Any]:
    """The manifest ``sweep.yaml`` of a sweep directory written by :func:`write_sweep`."""
    import yaml

    return yaml.safe_load((Path(directory) / MANIFEST).read_text())
