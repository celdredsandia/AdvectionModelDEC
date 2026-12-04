#include <cmath>
#include <cstdio>
#include <string>

#include <gtest/gtest.h>
#include <petscsys.h>

#include "advectiondec/config.hpp"
#include "advectiondec/solver.hpp"

using namespace advectiondec;

namespace {

Config base(int dim, PetscInt N)
{
    Config c = parse_config("mesh: {dim: " + std::to_string(dim) + ", cells: " + std::to_string(N) + "}");
    c.velocity.field = "constant";
    if (dim >= 2) c.velocity.params["velocity"] = std::vector<Real>(dim, 0.5), c.velocity.params["velocity"][0] = 1;
    c.initial_condition.profile = "sine";
    c.time.method = "ssprk33";
    c.time.cfl = 0.4;
    c.time.final_time = 0.25;
    return c;
}

Real l2_error(Config c, PetscInt N)
{
    c.mesh.cells.assign(c.mesh.dim, N);
    const RunResult r = run(c, PETSC_COMM_WORLD, false);
    EXPECT_TRUE(r.last.l2_error.has_value());
    return r.last.l2_error.value_or(1);
}

Real rate(const Config& c, PetscInt N)
{
    const Real e1 = l2_error(c, N), e2 = l2_error(c, 2 * N);
    return std::log2(e1 / e2);
}

std::string describe(const Config& c)
{
    return std::to_string(c.mesh.dim) + "D " + std::to_string(c.form.degree) + "-form " + c.form.orientation + " " +
           c.velocity.representation + " " + c.discretization.reconstruction + " " + c.mesh.mapping;
}

void report(const Config& c, Real r)
{
    PetscPrintf(PETSC_COMM_WORLD, "  rate %-60s %.2f\n", describe(c).c_str(), r);
}

} // namespace

TEST(Solver, ConvergesIn1D)
{
    // Expected rates with dt ~ h and SSPRK3: upwind 1, centered 2, WENO5 3 (time-limited).
    const std::pair<const char*, Real> schemes[] = {{"upwind", 0.85}, {"centered", 1.85}, {"weno5", 2.7}};
    for (int k : {0, 1})
        for (const char* o : {"straight", "twisted"})
            for (const char* rep : {"flux", "vector"})
                for (const auto& [recon, want] : schemes) {
                    Config c = base(1, 32);
                    c.form.degree = k;
                    c.form.orientation = o;
                    c.velocity.representation = rep;
                    c.discretization.reconstruction = recon;
                    const Real r = rate(c, 32);
                    report(c, r);
                    EXPECT_GT(r, want) << describe(c);
                }
}

TEST(Solver, ConvergesIn2D)
{
    for (const char* mapping : {"straight_on_primal", "twisted_on_primal"})
        for (int k : {0, 1, 2})
            for (const char* o : {"straight", "twisted"})
                for (const char* rep : {"flux", "vector"}) {
                    Config c = base(2, 16);
                    c.mesh.mapping = mapping;
                    c.form.degree = k;
                    c.form.orientation = o;
                    c.velocity.representation = rep;
                    c.discretization.reconstruction = "centered";
                    const Real r = rate(c, 16);
                    report(c, r);
                    EXPECT_GT(r, 1.8) << describe(c);
                }
}

TEST(Solver, ConvergesIn3D)
{
    for (int k : {0, 1, 2, 3})
        for (const char* rep : {"flux", "vector"}) {
            Config c = base(3, 8);
            c.form.degree = k;
            c.form.orientation = k % 2 ? "twisted" : "straight";
            c.velocity.representation = rep;
            c.discretization.reconstruction = "centered";
            const Real r = rate(c, 8);
            report(c, r);
            EXPECT_GT(r, 1.7) << describe(c);
        }
}

TEST(Solver, WenoReachesHighOrderIn2D)
{
    for (int k : {0, 1, 2}) {
        Config c = base(2, 16);
        c.form.degree = k;
        c.discretization.reconstruction = "weno5";
        c.time.cfl = 0.2;
        const Real r = rate(c, 16);
        report(c, r);
        EXPECT_GT(r, 2.6) << describe(c);
    }
}

TEST(Solver, CompressibleFlowReturnsAfterOnePeriod)
{
    // Every point comes back after P = 1 / sqrt(1 - eps^2); scalars and densities both converge.
    for (int k : {0, 1}) {
        Config c = base(1, 32);
        c.velocity.field = "compressible";
        c.velocity.params = {{"epsilon", {0.5}}};
        c.form.degree = k;
        c.discretization.reconstruction = "weno5";
        c.time.final_time = 1 / std::sqrt(1 - 0.25);
        const Real r = rate(c, 32);
        report(c, r);
        EXPECT_GT(r, 2.5) << describe(c);
    }
}

TEST(Solver, DensitiesConserveMass)
{
    // d i_X alpha is exactly conservative for top-degree forms, in compressible
    // and time-dependent flows alike.
    struct Case {
        int dim;
        const char* field;
        const char* recon;
    };
    for (const Case& cs : {Case{1, "compressible", "weno5"}, Case{2, "deformation", "weno3"},
                           Case{2, "compressible", "upwind"}, Case{3, "deformation", "centered"}})
        for (const char* o : {"straight", "twisted"}) {
            Config c = base(cs.dim, cs.dim == 3 ? 8 : 16);
            c.velocity.field = cs.field;
            c.velocity.params.clear();
            c.form.degree = cs.dim;
            c.form.orientation = o;
            c.initial_condition.profile = "gaussian";
            c.discretization.reconstruction = cs.recon;
            c.time.final_time = 0.1;
            const RunResult r = run(c, PETSC_COMM_WORLD, false);
            ASSERT_TRUE(r.first.mass && r.last.mass);
            EXPECT_NEAR(*r.last.mass, *r.first.mass, 1e-12 * std::abs(*r.first.mass)) << describe(c) << " " << cs.field;
        }
}

TEST(Solver, UpwindIsMonotoneAndCenteredIsNot)
{
    for (int k : {0, 1}) {
        Config c = base(1, 64);
        c.form.degree = k;
        c.initial_condition.profile = "box";
        c.discretization.reconstruction = "upwind";
        const RunResult up = run(c, PETSC_COMM_WORLD, false);
        ASSERT_TRUE(up.last.undershoot && up.last.overshoot);
        EXPECT_LT(*up.last.undershoot, 1e-12);
        EXPECT_LT(*up.last.overshoot, 1e-12);
        c.discretization.reconstruction = "centered";
        const RunResult ce = run(c, PETSC_COMM_WORLD, false);
        EXPECT_GT(*ce.last.overshoot, 1e-2);
    }
}

TEST(Solver, IntermediateDegreesHaveNoBounds)
{
    Config c = base(2, 8);
    c.form.degree = 1;
    c.time.final_time = 0.05;
    const RunResult r = run(c, PETSC_COMM_WORLD, false);
    EXPECT_FALSE(r.last.min.has_value());
    EXPECT_FALSE(r.last.mass.has_value());
}

TEST(Solver, StepsLandOnTheFinalTime)
{
    Config c = base(1, 16);
    c.time.cfl = 0;
    c.time.dt = 0.03;
    c.time.final_time = 0.1;
    const RunResult r = run(c, PETSC_COMM_WORLD, false);
    EXPECT_EQ(r.steps, 4);
    EXPECT_DOUBLE_EQ(r.dt, 0.025);
    EXPECT_DOUBLE_EQ(r.last.time, 0.1);
}

TEST(Solver, SolidBodyRotationConverges)
{
    // One revolution of a Gaussian that stays well inside the box (the
    // rotation field is not periodic, so the solution must vanish near the
    // edges): a straight 0-form and a twisted 2-form, both velocity
    // representations, every reconstruction. The Gaussian spans only 2 to 4
    // cells on these grids, so the rates are pre-asymptotic; the test checks
    // that the errors fall at roughly the rates seen there.
    const std::pair<const char*, Real> schemes[] = {
        {"upwind", 0.1}, {"centered", 0.75}, {"weno3", 0.65}, {"weno5", 2.0}};
    for (const auto& [k, o] : {std::pair{0, "straight"}, std::pair{2, "twisted"}})
        for (const char* rep : {"flux", "vector"})
            for (const auto& [recon, want] : schemes) {
                Config c = base(2, 24);
                c.velocity.field = "solid_body";
                c.velocity.params.clear();
                c.form.degree = k;
                c.form.orientation = o;
                c.velocity.representation = rep;
                c.initial_condition.profile = "gaussian";
                c.initial_condition.params = {{"center", {0.5, 0.7}}, {"width", {0.08}}};
                c.discretization.reconstruction = recon;
                c.time.final_time = 1;
                const Real r = rate(c, 24);
                report(c, r);
                EXPECT_GT(r, want) << describe(c);
            }
}

TEST(Solver, TrivialBundleComponentsMatchScalarRuns)
{
    // Each component of a trivial bundle is advected on its own: its error
    // equals that of the scalar run with the same initial data.
    for (const char* recon : {"upwind", "weno5"}) {
        Config c = base(2, 16);
        c.form.degree = 1;
        c.discretization.reconstruction = recon;
        Config b = c;
        b.form.bundle = "trivial";
        b.form.rank = 2;
        b.initial_condition.fiber = {{"sine", {}, {1, 0.5}}, {"gaussian", {{"width", {0.2}}}, {-1, 2}}};
        const RunResult rb = run(b, PETSC_COMM_WORLD, false);
        ASSERT_EQ(rb.last.fiber_l2_error.size(), 2u);
        Real sum2 = 0;
        for (int i = 0; i < 2; ++i) {
            Config s = c;
            s.initial_condition.profile = b.initial_condition.fiber[i].profile;
            s.initial_condition.params = b.initial_condition.fiber[i].params;
            s.initial_condition.components = b.initial_condition.fiber[i].components;
            const RunResult rs = run(s, PETSC_COMM_WORLD, false);
            EXPECT_NEAR(rb.last.fiber_l2_error[i], *rs.last.l2_error, 1e-12 * (1 + *rs.last.l2_error)) << recon;
            sum2 += *rs.last.l2_error * *rs.last.l2_error;
        }
        EXPECT_NEAR(*rb.last.l2_error, std::sqrt(sum2), 1e-12);
    }
}

TEST(Solver, VectorAndCovectorFormsConvergeInAVortex)
{
    // A Gaussian in the smooth (non-affine) part of a vortex, so the
    // velocity-gradient term matters; second-order velocity interpolation
    // and the second-order fiber term give second order with WENO5.
    for (const char* bundle : {"tangent", "cotangent"})
        for (int k : {0, 1}) {
            Config c = base(2, 24);
            c.velocity.field = "vortex";
            c.velocity.params = {{"inner_radius", {0.1}}};
            c.form.degree = k;
            c.form.bundle = bundle;
            c.form.rank = 2;
            c.initial_condition.profile = "gaussian";
            c.initial_condition.params = {{"center", {0.5, 0.7}}, {"width", {0.12}}};
            c.initial_condition.fiber = {{"gaussian", c.initial_condition.params, {}},
                                         {"gaussian", {{"center", {0.52, 0.7}}, {"width", {0.11}}}, {}}};
            c.discretization.reconstruction = "weno5";
            c.time.method = "ssprk104";
            c.time.cfl = 0.2;
            c.time.final_time = 0.25;
            const Real r = rate(c, 24);
            report(c, r);
            EXPECT_GT(r, 1.8) << bundle << " k=" << k;
        }
}
