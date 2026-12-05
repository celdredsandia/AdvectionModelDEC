"""The Python config schema, and its agreement with the C++ reader (advect --check)."""

import subprocess

import pytest
import yaml
from conftest import EXAMPLES, SWEEPS

from advectiondec_tools.config import Config, ConfigError, load_config, time_method_ssp_coefficient
from advectiondec_tools.sweep import load_sweep

MINIMAL = {"mesh": {"dim": 2, "cells": [8, 16]}}


def parse(text: str) -> Config:
    return Config.from_dict(yaml.safe_load(text))


def test_fills_defaults():
    c = Config.from_dict(MINIMAL)
    assert c.mesh.cells == [8, 16] and c.mesh.lengths == [1.0, 1.0] and c.mesh.origin == [0.0, 0.0]
    assert c.form.degree == 0 and c.velocity.field == "constant" and c.discretization.reconstruction == "weno5"
    assert c.time.method == "ssprk33" and c.run.ranks == 1 and c.run.petsc_options == {}
    assert parse("mesh: {dim: 3, cells: 8}").mesh.cells == [8, 8, 8]


def test_round_trips():
    c = parse("""
name: rot
mesh: {dim: 2, cells: [16, 16], lengths: [2, 1]}
form: {degree: 1, orientation: twisted}
velocity: {field: solid_body, representation: vector, params: {omega: 3.0}}
initial_condition: {profile: gaussian, params: {center: [0.5, 0.5], width: 0.1}, components: [1, 0]}
discretization: {reconstruction: weno3, weno_epsilon: 0.1, velocity_order: 4}
time: {method: ssprk22, cfl: 0.3, scale_cfl_by_ssp: false, final_time: 0.5}
output: {directory: out/rot, diagnostics_every: 5, snapshots_every: 10, write_exact: false}
run: {ranks: 4, petsc_options: {-time_ksp_type: gmres, time_snes_mf_operator: 0}}
""")
    assert Config.from_dict(yaml.safe_load(c.to_yaml())) == c
    assert c.velocity.params == {"omega": [3.0]}
    assert c.run.petsc_options == {"time_ksp_type": "gmres", "time_snes_mf_operator": "0"}


INVALID = [
    "mesh: {dim: 1, cells: [8]}\nmesh_size: 3",
    "mesh: {dim: 1, cells: [8], periodic: false}",
    "mesh: {dim: 1, cells: [8]}\ntime: {steps: 4}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {params: {speed: 2}}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {field: vortex}",
    "mesh: {dim: 1, cells: [8]}\ninitial_condition: {profile: ramp}",
    "mesh: {dim: 1, cells: [8]}\ninitial_condition: {params: {offset: [1, 2]}}",
    "mesh: {dim: 1, cells: [8]}\ntime: {method: rk45}",
    "mesh: {dim: 1, cells: [8]}\ntime: {method: ssprk53}",
    "mesh: {dim: 4, cells: [8, 8, 8, 8]}",
    "mesh: {dim: 2, cells: [8]}",
    "mesh: {dim: 1, cells: [2]}",
    "mesh: {dim: 1, cells: [8.5]}",
    "mesh: {dim: 1, cells: [8], lengths: [0]}",
    "mesh: {dim: 1, cells: [8]}\nform: {degree: 2}",
    "mesh: {dim: 1, cells: [8]}\nform: {orientation: inner}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {representation: circulation}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {field: solid_body}",
    "mesh: {dim: 2, cells: [8, 8]}\nvelocity: {field: solid_body, params: {axis: [0, 0, 1]}}",
    "mesh: {dim: 3, cells: 8}\nvelocity: {field: solid_body, params: {axis: [0, 0, 0]}}",
    "mesh: {dim: 2, cells: [8, 8]}\nvelocity: {field: deformation, params: {period: 0}}",
    "mesh: {dim: 2, cells: [8, 8]}\nform: {degree: 1}\ninitial_condition: {components: [1, 1, 1]}",
    "mesh: {dim: 1, cells: [8]}\ninitial_condition: {profile: gaussian, params: {width: -1}}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {velocity_order: 3}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {weno_epsilon: 0}",
    "mesh: {dim: 1, cells: [8]}\ntime: {final_time: 0}",
    "mesh: {dim: 1, cells: [8]}\ntime: {cfl: 0}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {field: compressible, params: {epsilon: 1}}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {field: compressible, params: {axis: 1}}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {field: compressible, params: {axis: 0.5}}",
    "mesh: {dim: 2, cells: [8, 8]}\ndiscretization: {lie_form: skew}",
    "mesh: {dim: 2, cells: [8, 8]}\ndiscretization: {reconstruction: centered, lie_form: skew}\n"
    "velocity: {field: deformation}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {reconstruction: centered, lie_form: skew}\n"
    "velocity: {field: compressible}",
    "mesh: {dim: 1, cells: [8]}\noutput: {diagnostics_every: 0}",
    "mesh: {dim: 1, cells: [8]}\nrun: {ranks: 0}",
    "mesh: {dim: 1, cells: [8]}\nrun: {seed: 1}",
    "mesh: {dim: 1, cells: [8]}\nrun: {petsc_options: [a, b]}",
    "mesh: {dim: 1, cells: [8]}\nrun: {petsc_options: {a: [1, 2]}}",
    "mesh: {dim: 1, cells: [8]}\nrun: {petsc_options: {--a: 1}}",
    "form: {degree: 0}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: vector}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial, rank: 10}",
    "mesh: {dim: 2, cells: [8, 8]}\nform: {bundle: tangent, rank: 3}",
    "mesh: {dim: 1, cells: [8]}\nform: {rank: 2}",
    "mesh: {dim: 2, cells: [8, 8]}\nform: {bundle: tangent, fiber_orientation: twisted}",
    "mesh: {dim: 2, cells: [8, 8]}\nform: {bundle: tangent}\nvelocity: {field: solid_body}",
    "mesh: {dim: 2, cells: [8, 8]}\nform: {bundle: cotangent}\n"
    "discretization: {reconstruction: centered, lie_form: skew}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial, rank: 2}\ninitial_condition: {fiber: [{}]}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial, rank: 2}\ninitial_condition: {fiber: {profile: sine}}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial, rank: 2}\n"
    "initial_condition: {fiber: [{}, {profile: gaussian, params: {wavenumbers: 2}}]}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial, rank: 2}\n"
    "initial_condition: {fiber: [{}, {components: [1, 2]}]}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial, rank: 2}\ninitial_condition: {fiber: [{}, {seed: 1}]}",
    "mesh: {dim: 1, cells: [8]}\nform: {bundle: trivial, rank: 2}\n"
    "initial_condition: {profile: ramp, fiber: [{profile: sine}, {profile: sine}]}",
    "mesh: {dim: 2, cells: [8, 8]}\nvelocity: {field: vortex, params: {inner_radius: 0.3, outer_radius: 0.2}}",
    "mesh: {dim: 2, cells: [8, 8]}\nvelocity: {field: vortex, params: {outer_radius: 0.6}}",
    "mesh: {dim: 3, cells: 8}\nvelocity: {field: vortex, params: {axis: [0, 0, 0]}}",
    "mesh: {dim: 2, cells: 8, boundary: [open]}",
    "mesh: {dim: 1, cells: [8], boundary: closed}",
    "mesh: {dim: 1, cells: [8], boundary: [1]}",
    "mesh: {dim: 1, cells: [8], boundary: open}\ninflow: {data: periodic}",
    "mesh: {dim: 1, cells: [8], boundary: open}\ninflow: {data: exact, values: 1}",
    "mesh: {dim: 1, cells: [8]}\ninflow: [exact]",
    "mesh: {dim: 2, cells: 8, boundary: open}\nform: {degree: 1}\n"
    "discretization: {reconstruction: centered, lie_form: skew}",
    "mesh: {dim: 2, cells: 8, boundary: open, mapping: twisted_on_primal}\n"
    "discretization: {reconstruction: centered, lie_form: skew}",
    "mesh: {dim: 1, cells: [8], boundary: open}\ninflow: {skew: weak}",
    "mesh: {dim: 2, cells: 8, boundary: open}\nvelocity: {field: deformation}",
    "mesh: {dim: 1, cells: [8], boundary: open}\nvelocity: {field: compressible}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {upwind_switch: smooth}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {upwind_switch: tanh}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {switch_width: -1}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {fiber_term: covariant}",
    "mesh: {dim: 2, cells: 8}\nform: {degree: 1, bundle: cotangent}\nvelocity: {representation: vector}\n"
    "discretization: {fiber_term: adjoint}",
    "mesh: {dim: 2, cells: 8}\nform: {degree: 2, orientation: twisted, bundle: cotangent}\n"
    "discretization: {fiber_term: adjoint}",
    "mesh: {dim: 2, cells: 8, boundary: open, mapping: straight_on_primal}\n"
    "form: {degree: 2, orientation: twisted, bundle: cotangent}\n"
    "velocity: {field: solid_body, representation: vector}\ndiscretization: {fiber_term: adjoint}",
    "mesh: {dim: 2, cells: 8, boundary: open}\nform: {degree: 2, orientation: twisted, bundle: cotangent}\n"
    "velocity: {field: solid_body, representation: vector}\ndiscretization: {fiber_term: adjoint, velocity_order: 4}",
    "mesh: {dim: 1, cells: [8]}\ndiscretization: {density_order: 3}",
    "mesh: {dim: 2, cells: 8, boundary: open, mapping: straight_on_primal}\n"
    "velocity: {field: solid_body, density: {profile: sine, params: {offset: 2}}}\ndiscretization: {density_order: 4}",
    "mesh: {dim: 2, cells: 8}\nvelocity: {density: {profile: advected}}",
    "mesh: {dim: 2, cells: 8}\nform: {degree: 2, orientation: twisted}\n"
    "velocity: {density: {profile: advected, params: {offset: 2}}}",
    "mesh: {dim: 2, cells: 8}\nform: {degree: 2, orientation: twisted}\n"
    "velocity: {field: deformation, density: {profile: advected}}",
    "mesh: {dim: 2, cells: 8, boundary: open, mapping: straight_on_primal}\nform: {degree: 2, orientation: twisted}\n"
    "velocity: {density: {profile: advected}}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {representation: vector, density: {profile: sine}}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {density: {profile: ramp}}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {density: {profile: sine, width: 1}}",
    "mesh: {dim: 1, cells: [8]}\nvelocity: {density: {profile: sine, params: {offset: 2}}}\n"
    "discretization: {reconstruction: centered, lie_form: skew}",
]


@pytest.mark.parametrize("text", INVALID)
def test_rejects_invalid_configs(text):
    with pytest.raises(ConfigError):
        parse(text)


def test_errors_name_the_key():
    with pytest.raises(ConfigError, match=r"^mesh\.cells: needs one entry per axis"):
        parse("mesh: {dim: 2, cells: [8]}")
    with pytest.raises(ConfigError, match=r"^velocity\.params: unknown parameter 'speed'"):
        parse("mesh: {dim: 1, cells: [8]}\nvelocity: {params: {speed: 2}}")
    with pytest.raises(ConfigError, match=r"^time\.method: unknown time method 'rk45'"):
        parse("mesh: {dim: 1, cells: [8]}\ntime: {method: rk45}")


def test_open_boundaries():
    c = parse("mesh: {dim: 2, cells: 8}")
    assert c.mesh.boundary == ["periodic", "periodic"] and not c.mesh.open
    assert c.mesh.mapping == "straight_on_primal" and c.inflow.data == "exact"
    c = parse("mesh: {dim: 2, cells: 8, boundary: open}\nform: {orientation: twisted}")
    assert c.mesh.boundary == ["open", "open"] and c.mesh.open
    assert c.mesh.mapping == "twisted_on_primal"  # the primal complex hosts the form
    c = parse("mesh: {dim: 2, cells: 8, boundary: [periodic, open]}\nvelocity: {field: deformation}\n"
              "inflow: {data: zero}")
    assert c.mesh.boundary == ["periodic", "open"] and c.inflow.data == "zero"
    assert Config.from_dict(yaml.safe_load(c.to_yaml())) == c
    # Periodic grids keep the straight default for twisted forms (hosted on the dual complex).
    assert parse("mesh: {dim: 2, cells: 8}\nform: {orientation: twisted}").mesh.mapping == "straight_on_primal"
    with pytest.raises(ConfigError, match=r"^inflow\.data: exact needs a velocity field"):
        parse("mesh: {dim: 2, cells: 8, boundary: open}\nvelocity: {field: deformation}")


def test_time_methods_and_ssp_coefficients():
    expected = {"forward_euler": 1, "ssprk22": 1, "ssprk52": 4, "ssprk102": 9, "ssprk33": 1, "ssprk43": 2,
                "ssprk93": 6, "ssprk163": 12, "ssprk104": 6, "rk4": 0, "implicit_midpoint": 0,
                "crank_nicolson": 0, "sdirk2": 0, "sdirk3": 0}
    for name, C in expected.items():
        assert time_method_ssp_coefficient(name) == C, name
    for bad in ("ssprk12", "ssprk53", "ssprk023", "ssprk", "rk45"):
        with pytest.raises(ConfigError):
            time_method_ssp_coefficient(bad)


# --- agreement with the C++ reader -------------------------------------------------------------


def configs_to_compare():
    """The example configs, every run of the example sweeps, and a few hand-written ones."""
    out = [(p.stem, yaml.safe_load(p.read_text())) for p in EXAMPLES]
    for s in SWEEPS:
        out += [(f"{s.stem}/{r.name}", r.config.to_dict()) for r in load_sweep(s).runs()]
    out += [
        ("3d_cells_scalar", {"mesh": {"dim": 3, "cells": 6}, "velocity": {"field": "solid_body",
                                                                          "params": {"axis": [1, 1, 0]}}}),
        ("petsc", {"mesh": {"dim": 1, "cells": [8]}, "time": {"method": "sdirk3"},
                   "run": {"ranks": 2, "petsc_options": {"-time_ksp_type": "gmres", "time_snes_mf_operator": 0}}}),
        ("box", {"mesh": {"dim": 2, "cells": [8, 10], "origin": [-1, 0.5]}, "form": {"degree": 1},
                 "initial_condition": {"profile": "box", "params": {"half_widths": [0.1, 0.2]},
                                       "components": [1, -2]}}),
        ("trivial_bundle", {"mesh": {"dim": 2, "cells": 8}, "form": {"degree": 1, "bundle": "trivial", "rank": 3},
                            "initial_condition": {"profile": "sine", "params": {"wavenumbers": [1, 2]},
                                                  "fiber": [{}, {"components": [0, 1]},
                                                            {"profile": "gaussian", "params": {"width": 0.2}}]}}),
        ("tangent_vortex", {"mesh": {"dim": 3, "cells": 8}, "form": {"degree": 2, "bundle": "tangent"},
                            "velocity": {"field": "vortex", "params": {"axis": [1, 0, 0], "inner_radius": 0.1}}}),
        ("twisted_covectors", {"mesh": {"dim": 2, "cells": 8},
                               "form": {"bundle": "cotangent", "fiber_orientation": "twisted"}}),
        ("open_rotation", {"mesh": {"dim": 2, "cells": 8, "boundary": "open"}, "form": {"degree": 2,
                                                                                    "orientation": "twisted"},
                           "velocity": {"field": "solid_body"}}),
        ("open_covectors", {"mesh": {"dim": 2, "cells": 8, "boundary": "open"},
                            "form": {"degree": 1, "bundle": "cotangent"}, "velocity": {"field": "solid_body"}}),
        ("open_dual_hosted", {"mesh": {"dim": 2, "cells": 8, "boundary": "open", "mapping": "twisted_on_primal"},
                              "form": {"degree": 2}, "inflow": {"data": "zero"}}),
        ("smooth_switch", {"mesh": {"dim": 1, "cells": [8]},
                           "discretization": {"upwind_switch": "algebraic", "switch_width": 0.25}}),
        ("adjoint_fiber", {"mesh": {"dim": 2, "cells": 8},
                           "form": {"degree": 2, "orientation": "twisted", "bundle": "cotangent"},
                           "velocity": {"field": "vortex", "representation": "vector"},
                           "discretization": {"fiber_term": "adjoint", "upwind_switch": "tanh",
                                              "switch_width": 0.05}}),
        ("adjoint_open", {"mesh": {"dim": 2, "cells": 8, "boundary": "open"},
                          "form": {"degree": 2, "orientation": "twisted", "bundle": "cotangent"},
                          "velocity": {"field": "solid_body", "representation": "vector"},
                          "discretization": {"fiber_term": "adjoint"}}),
        ("density_fourth_order", {"mesh": {"dim": 2, "cells": 8},
                                  "velocity": {"density": {"profile": "sine", "params": {"offset": 2}}},
                                  "discretization": {"density_order": 4, "velocity_order": 4}}),
        ("advected_density", {"mesh": {"dim": 2, "cells": 8, "boundary": "open"},
                              "form": {"degree": 2, "orientation": "twisted"},
                              "initial_condition": {"params": {"offset": 2}},
                              "velocity": {"density": {"profile": "advected"}},
                              "discretization": {"density_order": 4}}),
        ("density_open", {"mesh": {"dim": 2, "cells": 8, "boundary": "open"},
                          "velocity": {"field": "solid_body",
                                       "density": {"profile": "sine", "params": {"offset": 2}}}}),
        ("open_skew_strong", {"mesh": {"dim": 2, "cells": 8, "boundary": "open"}, "inflow": {"skew": "strong"},
                              "velocity": {"field": "solid_body"},
                              "discretization": {"reconstruction": "centered", "lie_form": "skew"}}),
        ("open_one_axis", {"mesh": {"dim": 3, "cells": 6, "boundary": ["open", "periodic", "periodic"]},
                           "form": {"degree": 1}, "inflow": {"data": "zero"},
                           "velocity": {"field": "compressible", "params": {"axis": 1}}}),
        ("compressible_div_free", {"mesh": {"dim": 1, "cells": [8]}, "velocity": {"field": "compressible",
                                                                                  "params": {"epsilon": 0}},
                                   "discretization": {"reconstruction": "centered", "lie_form": "skew"}}),
    ]
    return out


def advect_check(advect, tmp_path, d):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(d))
    return subprocess.run([str(advect), "--check", str(path)], capture_output=True, text=True)


def test_python_and_cpp_resolve_configs_alike(advect, tmp_path):
    for name, d in configs_to_compare():
        r = advect_check(advect, tmp_path, d)
        assert r.returncode == 0, f"{name}: {r.stderr}"
        assert yaml.safe_load(r.stdout) == Config.from_dict(d).to_dict(), name


def test_python_and_cpp_reject_the_same_configs(advect, tmp_path):
    for text in INVALID:
        r = advect_check(advect, tmp_path, yaml.safe_load(text))
        assert r.returncode == 1, f"advect accepts what Python rejects:\n{text}"
        key = r.stderr.removeprefix("advect: ").split(":")[0]
        with pytest.raises(ConfigError) as e:
            parse(text)
        assert str(e.value).split(":")[0] == key, f"{text}\n  C++: {r.stderr}  Python: {e.value}"


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_configs_validate(path):
    load_config(path)
