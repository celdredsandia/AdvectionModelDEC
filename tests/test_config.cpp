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
time: {method: ssprk22, cfl: 0.3, final_time: 0.5}
output: {directory: out/rot, diagnostics_every: 5, snapshots_every: 10, write_exact: false}
)");
    const std::string y = to_yaml(c);
    EXPECT_EQ(to_yaml(parse_config(y)), y);
    const Config d = parse_config(y);
    EXPECT_EQ(d.velocity.params.at("omega"), (std::vector<Real>{3.0}));
    EXPECT_EQ(d.initial_condition.components, (std::vector<Real>{1, 0}));
    EXPECT_FALSE(d.output.write_exact);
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
