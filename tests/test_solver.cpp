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

namespace {

// base() on a grid with every axis open (resolved by the reader, which picks
// the primal-hosted mapping for the form's orientation).
Config open_box(int dim, PetscInt N, int degree, const std::string& orientation, const std::string& data = "exact")
{
    Config c = base(dim, N);
    std::string yaml = "mesh: {dim: " + std::to_string(dim) + ", cells: " + std::to_string(N) +
                       ", boundary: open}\nform: {degree: " + std::to_string(degree) +
                       ", orientation: " + orientation + "}\ninflow: {data: " + data + "}";
    const Config o = parse_config(yaml);
    c.mesh = o.mesh;
    c.form = o.form;
    c.inflow = o.inflow;
    return c;
}

} // namespace

TEST(Solver, TranslationConvergesOnAnOpenBox)
{
    // The sine profile enters through the inflow faces with the exact solution
    // as data and leaves through the outflow faces: the periodic rates hold.
    const std::pair<const char*, Real> schemes[] = {
        {"upwind", 0.85}, {"centered", 1.85}, {"weno3", 2.5}, {"weno5", 2.7}};
    for (int k : {0, 1})
        for (const char* o : {"straight", "twisted"})
            for (const auto& [recon, want] : schemes) {
                Config c = open_box(1, 32, k, o);
                c.discretization.reconstruction = recon;
                const Real r = rate(c, 32);
                report(c, r);
                EXPECT_GT(r, want) << describe(c);
            }
    for (int k : {0, 1, 2})
        for (const char* o : {"straight", "twisted"})
            for (const char* rep : {"flux", "vector"}) {
                Config c = open_box(2, 16, k, o);
                c.velocity.params["velocity"] = {1, -0.6};
                c.velocity.representation = rep;
                c.discretization.reconstruction = "centered";
                const Real r = rate(c, 16);
                report(c, r);
                EXPECT_GT(r, 1.85) << describe(c);
            }
}

TEST(Solver, ZeroInflowEmptiesAnOpenBox)
{
    // A density leaves through the outflow face and nothing comes in; upwind
    // stays monotone, so the box ends up empty to rounding.
    for (const char* o : {"straight", "twisted"})
        for (const char* recon : {"upwind", "weno5"}) {
            Config c = open_box(1, 64, 1, o, "zero");
            c.initial_condition.profile = recon == std::string("upwind") ? "box" : "gaussian";
            c.initial_condition.params.clear();
            c.discretization.reconstruction = recon;
            c.time.final_time = 1.5;
            const RunResult r = run(c, PETSC_COMM_WORLD, false);
            ASSERT_TRUE(r.first.mass && r.last.mass);
            EXPECT_GT(*r.first.mass, 0.05) << describe(c);
            EXPECT_LT(std::abs(*r.last.mass), 1e-6 * *r.first.mass) << describe(c);
            if (recon == std::string("upwind")) {
                ASSERT_TRUE(r.last.undershoot && r.last.overshoot);
                EXPECT_LT(*r.last.undershoot, 1e-12) << describe(c);
                EXPECT_LT(*r.last.overshoot, 1e-12) << describe(c);
            }
        }
}

TEST(Solver, SolidBodyRotationConvergesOnAnOpenBox)
{
    // One revolution of a Gaussian whose tails cross the box boundary. With
    // inflow data the jump of the rotation field's gradient across a periodic
    // boundary is gone, and WENO5 beats its periodic error.
    for (const char* rep : {"flux", "vector"}) {
        Config c = open_box(2, 24, 2, "twisted");
        c.velocity.field = "solid_body";
        c.velocity.params.clear();
        c.velocity.representation = rep;
        c.initial_condition.profile = "gaussian";
        c.initial_condition.params = {{"center", {0.5, 0.9}}, {"width", {0.08}}};
        c.time.final_time = 1;
        for (const auto& [recon, want] : {std::pair{"centered", 0.6}, std::pair{"weno5", 2.0}}) {
            c.discretization.reconstruction = recon;
            const Real r = rate(c, 24);
            report(c, r);
            EXPECT_GT(r, want) << describe(c);
        }
        Config p = c;
        p.mesh = parse_config("mesh: {dim: 2, cells: 48}").mesh;
        EXPECT_LT(l2_error(c, 48), l2_error(p, 48)) << describe(c);
    }
}

TEST(Solver, VectorAndCovectorFormsRotateOnAnOpenBox)
{
    // Solid-body rotation is refused for tangent and cotangent forms on a
    // periodic box (its gradient jumps at the wrap) but works on an open one:
    // the velocity gradient uses one-sided stencils at the boundary and the
    // fiber term is exact for the affine rotation field.
    for (const auto& [bundle, k] : {std::pair{"tangent", 0}, std::pair{"cotangent", 1}}) {
        Config c = open_box(2, 24, k, "straight");
        c.velocity.field = "solid_body";
        c.velocity.params.clear();
        c.form.bundle = bundle;
        c.form.rank = 2;
        c.initial_condition.profile = "gaussian";
        c.initial_condition.params = {{"center", {0.5, 0.75}}, {"width", {0.1}}};
        c.initial_condition.fiber = {{"gaussian", c.initial_condition.params, {}},
                                     {"gaussian", {{"center", {0.52, 0.75}}, {"width", {0.09}}}, {}}};
        c.discretization.reconstruction = "weno5";
        c.time.method = "ssprk104";
        c.time.cfl = 0.2;
        c.time.final_time = 0.25;
        const Real r = rate(c, 24);
        report(c, r);
        EXPECT_GT(r, 2.5) << bundle << " k=" << k;
    }
}

namespace {

// open_box() with the form hosted on the dual complex.
Config open_box_dual(int dim, PetscInt N, int degree, const std::string& orientation,
                     const std::string& data = "exact")
{
    Config c = open_box(dim, N, degree, orientation, data);
    c.mesh.mapping = orientation == "twisted" ? "straight_on_primal" : "twisted_on_primal";
    return c;
}

} // namespace

TEST(Solver, DualHostedFormsTranslateAcrossAnOpenBox)
{
    // Dual-hosted forms have cells cut in half by the boundary, closed by
    // boundary fluxes. The truncation error there is first order relative to
    // the values of k-forms, k >= 1, in one strip of cells: centered keeps
    // second order, WENO5 drops to about 2.5 for k >= 1 (measured 2.4 to 2.6
    // from 16 to 32 cells) and keeps its order on 0-forms, which have no cut
    // cells.
    for (int k : {0, 1, 2})
        for (const char* o : {"straight", "twisted"})
            for (const char* recon : {"centered", "weno5"}) {
                Config c = open_box_dual(2, 16, k, o);
                c.velocity.params["velocity"] = {1, -0.6};
                c.discretization.reconstruction = recon;
                const Real want = recon == std::string("centered") ? 1.8 : k == 0 ? 4.0 : 2.1;
                const Real r = rate(c, 16);
                report(c, r);
                EXPECT_GT(r, want) << describe(c);
            }
}

TEST(Solver, ZeroInflowEmptiesAnOpenBoxOfDualHostedDensities)
{
    // With zero inflow data a dual-hosted density only leaves, through the
    // boundary pieces of the cut cells on the outflow side.
    for (const char* o : {"straight", "twisted"})
        for (const char* recon : {"upwind", "weno5"}) {
            Config c = open_box_dual(1, 64, 1, o, "zero");
            c.initial_condition.profile = "gaussian";
            c.initial_condition.params.clear();
            c.discretization.reconstruction = recon;
            c.time.final_time = 1.5;
            const RunResult r = run(c, PETSC_COMM_WORLD, false);
            ASSERT_TRUE(r.first.mass && r.last.mass);
            EXPECT_GT(*r.first.mass, 0.05) << describe(c);
            EXPECT_LT(std::abs(*r.last.mass), 1e-6 * *r.first.mass) << describe(c);
        }
}


TEST(Solver, SmoothUpwindSwitchesKeepTheOrder)
{
    // A translation with a smooth switch: the blend of two fifth-order
    // reconstructions, so WENO5 keeps its order.
    for (const char* sw : {"sign", "tanh", "algebraic"}) {
        Config c = base(1, 32);
        c.discretization.reconstruction = "weno5";
        c.discretization.upwind_switch = sw;
        c.discretization.switch_width = std::string(sw) == "sign" ? 0 : 0.2;
        c.time.method = "ssprk104";
        c.time.cfl = 0.2;
        const Real r = rate(c, 32);
        PetscPrintf(PETSC_COMM_WORLD, "  rate weno5 upwind switch %-10s %.2f\n", sw, r);
        EXPECT_GT(r, 4.3) << sw;
    }
}

TEST(Solver, AdjointFiberTermConvergesInAVortex)
{
    // A covector-valued density in the smooth part of a vortex, with the
    // fiber term from the velocity gradient and from the adjoint of the
    // transport term: both converge at second order.
    for (const char* fiber : {"gradient", "adjoint"}) {
        Config c = base(2, 24);
        c.velocity.field = "vortex";
        c.velocity.params = {{"inner_radius", {0.1}}};
        c.velocity.representation = "vector";
        c.form.degree = 2;
        c.form.orientation = "twisted";
        c.form.bundle = "cotangent";
        c.form.rank = 2;
        c.initial_condition.profile = "gaussian";
        c.initial_condition.params = {{"center", {0.5, 0.7}}, {"width", {0.12}}};
        c.initial_condition.fiber = {{"gaussian", c.initial_condition.params, {}},
                                     {"gaussian", {{"center", {0.52, 0.7}}, {"width", {0.11}}}, {}}};
        c.discretization.reconstruction = "weno5";
        c.discretization.fiber_term = fiber;
        c.time.method = "ssprk104";
        c.time.cfl = 0.2;
        const Real r = rate(c, 24);
        PetscPrintf(PETSC_COMM_WORLD, "  rate covector density, %-8s fiber term %.2f\n", fiber, r);
        EXPECT_GT(r, 1.8) << fiber;
    }
}

TEST(Solver, DensityWeightedVelocitiesConverge)
{
    // X = F / rho_bar approximates u at second order, so every scheme
    // converges at second order with a varying density; also on an open box.
    for (const char* recon : {"centered", "weno5"})
        for (bool open : {false, true}) {
            Config c = open ? open_box(2, 24, 0, "straight") : base(2, 24);
            c.velocity.density.profile = "sine";
            c.velocity.density.params = {{"offset", {2}}};
            c.discretization.reconstruction = recon;
            const Real r = rate(c, 24);
            PetscPrintf(PETSC_COMM_WORLD, "  rate F/rho_bar %-8s %-8s %.2f\n", recon, open ? "open" : "periodic", r);
            EXPECT_GT(r, 1.8) << recon << (open ? " open" : " periodic");
        }
}

TEST(Solver, AdjointFiberTermConvergesOnAnOpenBox)
{
    // A covector-valued density rotating through an open box, with the
    // exact solution as inflow data: the adjoint fiber term reads it and the
    // velocity beyond the boundary, and converges at second order like the
    // velocity-gradient term.
    for (const char* fiber : {"gradient", "adjoint"}) {
        Config c = open_box(2, 24, 2, "twisted");
        c.velocity.field = "solid_body";
        c.velocity.params = {};
        c.velocity.representation = "vector";
        c.form.bundle = "cotangent";
        c.form.rank = 2;
        c.initial_condition.profile = "gaussian";
        c.initial_condition.params = {{"center", {0.5, 0.75}}, {"width", {0.12}}};
        c.initial_condition.fiber = {{"gaussian", c.initial_condition.params, {}},
                                     {"gaussian", {{"center", {0.52, 0.75}}, {"width", {0.11}}}, {}}};
        c.discretization.reconstruction = "weno5";
        c.discretization.fiber_term = fiber;
        c.time.method = "ssprk104";
        c.time.cfl = 0.2;
        const Real r = rate(c, 24);
        PetscPrintf(PETSC_COMM_WORLD, "  rate covector density on an open box, %-8s fiber term %.2f\n", fiber, r);
        EXPECT_GT(r, 1.8) << fiber;
    }
}

TEST(Solver, FourthOrderFaceDensitiesConverge)
{
    // With discretization.density_order: 4 and fourth-order velocity
    // interpolation, F / rho_bar no longer caps WENO5 at second order.
    for (bool open : {false, true}) {
        // On an open box the density must be on the primal complex, and so is
        // a twisted 0-form (a straight one, hosted on the dual complex, is
        // limited to about 2.5 at the boundary with the plain velocity too).
        Config c = open ? open_box(2, 16, 0, "twisted") : base(2, 16);
        c.mesh.mapping = "twisted_on_primal";
        c.velocity.density.profile = "sine";
        c.velocity.density.params = {{"offset", {2}}};
        c.discretization.reconstruction = "weno5";
        c.discretization.velocity_order = 4;
        c.discretization.density_order = 4;
        c.time.method = "ssprk104";
        c.time.cfl = 0.2;
        const Real r = rate(c, 16);
        PetscPrintf(PETSC_COMM_WORLD, "  rate fourth-order F/rho_bar %-8s %.2f\n", open ? "open" : "periodic", r);
        EXPECT_GT(r, 3.4) << (open ? "open" : "periodic");
    }
}

TEST(Solver, AdvectedDensitiesConverge)
{
    // velocity.density: advected transports the density by F / rho_bar(rho)
    // with F from the exact density, explicitly and with implicit midpoint
    // (Newton on a nonlinear stage), on a periodic and an open box.
    struct Case {
        const char* recon;
        int order;
        const char* method;
        bool open;
        Real min_rate;
    };
    const Case cases[] = {{"centered", 2, "ssprk104", false, 1.8}, {"weno5", 2, "ssprk104", true, 1.8},
                          {"weno5", 4, "ssprk104", false, 3.4},    {"weno5", 4, "ssprk104", true, 3.4},
                          {"centered", 2, "implicit_midpoint", false, 1.8}};
    for (const auto& k : cases) {
        Config c = k.open ? open_box(2, 16, 2, "twisted") : base(2, 16);
        c.form.degree = 2;
        c.form.orientation = "twisted";
        c.initial_condition.params = {{"offset", {2}}};
        c.velocity.density.profile = "advected";
        c.discretization.reconstruction = k.recon;
        c.discretization.density_order = k.order;
        if (k.order == 4) c.discretization.velocity_order = 4;
        c.time.method = k.method;
        c.time.cfl = 0.2;
        const Real r = rate(c, 16);
        PetscPrintf(PETSC_COMM_WORLD, "  rate advected density %-8s order %d %-17s %-8s %.2f\n", k.recon, k.order,
                    k.method, k.open ? "open" : "periodic", r);
        EXPECT_GT(r, k.min_rate) << k.recon << " " << k.order << " " << k.method << (k.open ? " open" : " periodic");
    }
}
