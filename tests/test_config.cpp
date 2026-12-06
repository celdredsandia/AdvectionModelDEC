#include <map>
#include <string>

#include <gtest/gtest.h>

#include "advectiondec/config.hpp"

using namespace advectiondec;

namespace {
const char* minimal = R"(
mesh: {dim: 2, cells: [8, 16]}
)";
}

TEST(Config, FillsDefaults)
{
    const Config c = parse_config(minimal);
    EXPECT_EQ(c.mesh.dim, 2);
    EXPECT_EQ(c.mesh.cells, (std::vector<PetscInt>{8, 16}));
    EXPECT_EQ(c.mesh.lengths, (std::vector<Real>{1, 1}));
    EXPECT_EQ(c.mesh.origin, (std::vector<Real>{0, 0}));
    EXPECT_EQ(c.form.degree, 0);
    EXPECT_EQ(c.velocity.field, "constant");
    EXPECT_EQ(c.discretization.reconstruction, "weno5");
    EXPECT_EQ(c.time.method, "ssprk33");
}

TEST(Config, ScalarCellCountAppliesToEveryAxis)
{
    const Config c = parse_config("mesh: {dim: 3, cells: 8}");
    EXPECT_EQ(c.mesh.cells, (std::vector<PetscInt>{8, 8, 8}));
}

TEST(Config, RoundTripsThroughYaml)
{
    const Config c = parse_config(R"(
name: rot
mesh: {dim: 2, cells: [16, 16], lengths: [2, 1], mapping: twisted_on_primal}
form: {degree: 1, orientation: twisted}
velocity: {field: solid_body, representation: vector, params: {omega: 3.0}}
initial_condition: {profile: gaussian, params: {center: [0.5, 0.5], width: 0.1}, components: [1, 0]}
discretization: {reconstruction: weno3, weno_epsilon: 0.1, velocity_order: 4}
time: {method: ssprk22, cfl: 0.3, scale_cfl_by_ssp: false, final_time: 0.5}
output: {directory: out/rot, diagnostics_every: 5, snapshots_every: 10, write_exact: false}
run: {ranks: 4, petsc_options: {-time_ksp_type: gmres, time_snes_mf_operator: 0}}
)");
    const std::string y = to_yaml(c);
    EXPECT_EQ(to_yaml(parse_config(y)), y);
    const Config d = parse_config(y);
    EXPECT_EQ(d.velocity.params.at("omega"), (std::vector<Real>{3.0}));
    EXPECT_EQ(d.initial_condition.components, (std::vector<Real>{1, 0}));
    EXPECT_FALSE(d.output.write_exact);
    EXPECT_FALSE(d.time.scale_cfl_by_ssp);
    EXPECT_EQ(d.discretization.lie_form, "cartan");
    EXPECT_EQ(d.run.ranks, 4);
    EXPECT_EQ(d.run.petsc_options, (std::map<std::string, std::string>{{"time_ksp_type", "gmres"},
                                                                        {"time_snes_mf_operator", "0"}}));
}

TEST(Config, RunOptionsDefaultAndValidate)
{
    const Config c = parse_config(minimal);
    EXPECT_EQ(c.run.ranks, 1);
    EXPECT_TRUE(c.run.petsc_options.empty());
    EXPECT_THROW((void)parse_config(std::string(minimal) + "run: {ranks: 0}"), ConfigError);
    EXPECT_THROW((void)parse_config(std::string(minimal) + "run: {seed: 1}"), ConfigError);
    EXPECT_THROW((void)parse_config(std::string(minimal) + "run: {petsc_options: [a, b]}"), ConfigError);
    EXPECT_THROW((void)parse_config(std::string(minimal) + "run: {petsc_options: {a: [1, 2]}}"), ConfigError);
    EXPECT_THROW((void)parse_config(std::string(minimal) + "run: {petsc_options: {--a: 1}}"), ConfigError);
    EXPECT_THROW((void)parse_config(std::string(minimal) + "run: {petsc_options: {\"a b\": 1}}"), ConfigError);
}

TEST(Config, SkewFormNeedsCenteredAndASteadyDivergenceFreeField)
{
    const std::string mesh = "mesh: {dim: 2, cells: [8, 8]}\n";
    const Config c = parse_config(mesh + "discretization: {reconstruction: centered, lie_form: skew}\n"
                                         "velocity: {field: solid_body}\ntime: {method: implicit_midpoint}");
    EXPECT_EQ(c.discretization.lie_form, "skew");
    EXPECT_EQ(to_yaml(parse_config(to_yaml(c))), to_yaml(c));
    EXPECT_THROW((void)parse_config(mesh + "discretization: {reconstruction: weno5, lie_form: skew}"), ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "discretization: {reconstruction: centered, lie_form: skew}\n"
                                           "velocity: {field: deformation}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "discretization: {reconstruction: centered, lie_form: skew}\n"
                                           "velocity: {field: compressible}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "discretization: {lie_form: split}"), ConfigError);
}

TEST(Config, AcceptsEveryTimeMethod)
{
    for (const char* m : {"forward_euler", "ssprk22", "ssprk102", "ssprk33", "ssprk43", "ssprk253", "ssprk104",
                          "rk4", "implicit_midpoint", "crank_nicolson", "sdirk2", "sdirk3"})
        EXPECT_EQ(parse_config(std::string("mesh: {dim: 1, cells: [8]}\ntime: {method: ") + m + "}").time.method, m);
}

TEST(Config, RejectsUnknownKeys)
{
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nmesh_size: 3"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8], periodic: false}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\ntime: {steps: 4}"), ConfigError);
}

TEST(Config, RejectsUnknownParametersAndNames)
{
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nvelocity: {params: {speed: 2}}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nvelocity: {field: vortex}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\ninitial_condition: {profile: ramp}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\ntime: {method: rk45}"), ConfigError);
}

TEST(Config, RejectsInvalidValues)
{
    EXPECT_THROW((void)parse_config("mesh: {dim: 4, cells: [8, 8, 8, 8]}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: [8]}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [2]}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nform: {degree: 2}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nform: {orientation: inner}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nvelocity: {representation: circulation}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nvelocity: {field: solid_body}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: [8, 8]}\nform: {degree: 1}\n"
                                    "initial_condition: {components: [1, 1, 1]}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\ndiscretization: {velocity_order: 3}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\ntime: {final_time: 0}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8]}\nvelocity: {field: compressible, params: {epsilon: 1}}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("not: [valid"), ConfigError);
}

TEST(Config, BundlesAndFiberInitialConditions)
{
    const Config c = parse_config(R"(
mesh: {dim: 2, cells: 8}
form: {degree: 1, bundle: trivial, rank: 3}
initial_condition:
  profile: sine
  params: {wavenumbers: [1, 2]}
  components: [1, 0]
  fiber:
    - {}
    - {components: [0, 1]}
    - {profile: gaussian, params: {width: 0.2}}
)");
    EXPECT_EQ(c.form.rank, 3);
    ASSERT_EQ(c.initial_condition.fiber.size(), 3u);
    // Entries take what they leave out, but not the parameters of another profile.
    EXPECT_EQ(c.initial_condition.fiber[0].params.at("wavenumbers"), (std::vector<Real>{1, 2}));
    EXPECT_EQ(c.initial_condition.fiber[1].components, (std::vector<Real>{0, 1}));
    EXPECT_EQ(c.initial_condition.fiber[2].profile, "gaussian");
    EXPECT_EQ(c.initial_condition.fiber[2].params.count("wavenumbers"), 0u);
    EXPECT_EQ(c.initial_condition.fiber[2].components, (std::vector<Real>{1, 0}));
    const Config d = parse_config(to_yaml(c));
    EXPECT_EQ(to_yaml(d), to_yaml(c));
    // The rank of the tangent and cotangent bundles is filled in.
    EXPECT_EQ(parse_config("mesh: {dim: 3, cells: 8}\nform: {bundle: tangent}").form.rank, 3);
    EXPECT_EQ(parse_config("mesh: {dim: 3, cells: 8}").form.rank, 1);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8}\nform: {bundle: trivial}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8}\nform: {bundle: trivial, rank: 2}\n"
                                    "initial_condition: {fiber: [{}]}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8}\nform: {bundle: tangent}\nvelocity: {field: solid_body}"),
                 ConfigError);
}

TEST(Config, OpenBoundaries)
{
    Config c = parse_config(minimal);
    EXPECT_EQ(c.mesh.boundary, (std::vector<std::string>{"periodic", "periodic"}));
    EXPECT_FALSE(c.mesh.open());
    EXPECT_EQ(c.mesh.mapping, "straight_on_primal");
    EXPECT_EQ(c.inflow.data, "exact");
    // An open grid hosts the form on the primal complex by default, whatever its orientation.
    c = parse_config("mesh: {dim: 2, cells: 8, boundary: open}\nform: {orientation: twisted}");
    EXPECT_EQ(c.mesh.boundary, (std::vector<std::string>{"open", "open"}));
    EXPECT_TRUE(c.mesh.open());
    EXPECT_EQ(c.mesh.mapping, "twisted_on_primal");
    c = parse_config("mesh: {dim: 2, cells: 8, boundary: [periodic, open]}\nvelocity: {field: deformation}\n"
                     "inflow: {data: zero}");
    EXPECT_EQ(c.inflow.data, "zero");
    EXPECT_EQ(to_yaml(parse_config(to_yaml(c))), to_yaml(c));

    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: [open]}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8], boundary: closed}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8], boundary: open}\ninflow: {data: periodic}"),
                 ConfigError);
    // Dual-hosted forms are closed by boundary fluxes.
    EXPECT_NO_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open, mapping: twisted_on_primal}"));
    // The skew form on open grids: primal-hosted 0-forms, SAT or strong inflow.
    const Config sk = parse_config("mesh: {dim: 2, cells: 8, boundary: open}\n"
                                   "discretization: {reconstruction: centered, lie_form: skew}");
    EXPECT_EQ(sk.inflow.skew, "sat");
    EXPECT_EQ(parse_config("mesh: {dim: 2, cells: 8, boundary: open}\ninflow: {skew: strong}\n"
                           "discretization: {reconstruction: centered, lie_form: skew}")
                  .inflow.skew,
              "strong");
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open}\nform: {degree: 1}\n"
                                    "discretization: {reconstruction: centered, lie_form: skew}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open, mapping: twisted_on_primal}\n"
                                    "discretization: {reconstruction: centered, lie_form: skew}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 1, cells: [8], boundary: open}\ninflow: {skew: weak}"), ConfigError);
    // Tangent and cotangent bundles work on open grids, with solid_body too.
    EXPECT_NO_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open}\nform: {bundle: tangent}\n"
                                       "velocity: {field: solid_body}"));
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open}\nvelocity: {field: deformation}"),
                 ConfigError);
}

TEST(Config, SchemeOptions)
{
    const Config c = parse_config("mesh: {dim: 2, cells: 8}\nform: {degree: 2, orientation: twisted, bundle: cotangent}\n"
                                  "velocity: {field: vortex, representation: vector}\n"
                                  "discretization: {upwind_switch: tanh, switch_width: 0.05, fiber_term: adjoint}");
    EXPECT_EQ(c.discretization.upwind_switch, "tanh");
    EXPECT_EQ(c.discretization.switch_width, 0.05);
    EXPECT_EQ(c.discretization.fiber_term, "adjoint");
    EXPECT_EQ(to_yaml(parse_config(to_yaml(c))), to_yaml(c));
    const Config d = parse_config("mesh: {dim: 2, cells: 8, boundary: open}\n"
                                  "velocity: {field: solid_body, density: {profile: sine, params: {offset: 2}}}");
    EXPECT_EQ(d.velocity.density.profile, "sine");
    EXPECT_EQ(to_yaml(parse_config(to_yaml(d))), to_yaml(d));
    EXPECT_EQ(parse_config(minimal).velocity.density.profile, "none");
    EXPECT_EQ(parse_config(minimal).discretization.upwind_switch, "sign");
    EXPECT_EQ(parse_config(minimal).discretization.fiber_term, "gradient");

    const std::string mesh = "mesh: {dim: 2, cells: 8}\n";
    EXPECT_THROW((void)parse_config(mesh + "discretization: {upwind_switch: tanh}"), ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "discretization: {upwind_switch: smooth, switch_width: 1}"), ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "discretization: {switch_width: -1}"), ConfigError);
    // The adjoint fiber term: twisted covector-valued top-degree forms, vector velocities, periodic grids.
    EXPECT_THROW((void)parse_config(mesh + "form: {degree: 1, bundle: cotangent}\nvelocity: {representation: vector}\n"
                                           "discretization: {fiber_term: adjoint}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "form: {degree: 2, orientation: twisted, bundle: cotangent}\n"
                                           "discretization: {fiber_term: adjoint}"),
                 ConfigError);
    // On open grids: the form on the primal complex and second-order velocity interpolation.
    const std::string open_adjoint = "mesh: {dim: 2, cells: 8, boundary: open}\n"
                                     "form: {degree: 2, orientation: twisted, bundle: cotangent}\n"
                                     "velocity: {field: solid_body, representation: vector}\n";
    EXPECT_NO_THROW((void)parse_config(open_adjoint + "discretization: {fiber_term: adjoint}"));
    EXPECT_THROW((void)parse_config(open_adjoint + "discretization: {fiber_term: adjoint, velocity_order: 4}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open, mapping: straight_on_primal}\n"
                                    "form: {degree: 2, orientation: twisted, bundle: cotangent}\n"
                                    "velocity: {field: solid_body, representation: vector}\n"
                                    "discretization: {fiber_term: adjoint}"),
                 ConfigError);
    // Density weighting: flux velocities and the cartan form.
    EXPECT_THROW((void)parse_config(mesh + "velocity: {representation: vector, density: {profile: sine}}"), ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "velocity: {density: {profile: ramp}}"), ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "velocity: {density: {profile: sine, params: {offset: 2}}}\n"
                                           "discretization: {reconstruction: centered, lie_form: skew}"),
                 ConfigError);
    // The order of the face density.
    const Config o4 = parse_config(mesh + "velocity: {density: {profile: sine, params: {offset: 2}}}\n"
                                          "discretization: {density_order: 4}");
    EXPECT_EQ(o4.discretization.density_order, 4);
    EXPECT_EQ(to_yaml(parse_config(to_yaml(o4))), to_yaml(o4));
    EXPECT_EQ(parse_config(minimal).discretization.density_order, 2);
    EXPECT_THROW((void)parse_config(mesh + "discretization: {density_order: 3}"), ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open, mapping: straight_on_primal}\n"
                                    "velocity: {field: solid_body, density: {profile: sine, params: {offset: 2}}}\n"
                                    "discretization: {density_order: 4}"),
                 ConfigError);
    // The advected density: a scalar twisted top-degree form, no parameters, a flow map known at all times.
    const std::string adv = "form: {degree: 2, orientation: twisted}\nvelocity: {density: {profile: advected}}\n";
    const Config a = parse_config(mesh + adv);
    EXPECT_EQ(a.velocity.density.profile, "advected");
    EXPECT_EQ(to_yaml(parse_config(to_yaml(a))), to_yaml(a));
    EXPECT_NO_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open}\n" + adv));
    EXPECT_THROW((void)parse_config(mesh + "velocity: {density: {profile: advected}}"), ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "form: {degree: 2, orientation: straight}\n"
                                           "velocity: {density: {profile: advected}}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "form: {degree: 2, orientation: twisted}\n"
                                           "velocity: {density: {profile: advected, params: {offset: 2}}}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config(mesh + "form: {degree: 2, orientation: twisted}\n"
                                           "velocity: {field: deformation, density: {profile: advected}}"),
                 ConfigError);
    EXPECT_THROW((void)parse_config("mesh: {dim: 2, cells: 8, boundary: open, mapping: straight_on_primal}\n" + adv),
                 ConfigError);
}
