// The time integrators on the advection problem: orders in time, implicit
// solves with each reconstruction, and energy conservation of the skew form.
#include <algorithm>
#include <cmath>
#include <string>

#include <gtest/gtest.h>
#include <petscsys.h>

#include "advectiondec/config.hpp"
#include "advectiondec/problem.hpp"
#include "advectiondec/solver.hpp"
#include "advectiondec/stepper.hpp"

using namespace advectiondec;

namespace {

Config config(int dim, PetscInt N, const char* reconstruction)
{
    Config c = parse_config("mesh: {dim: " + std::to_string(dim) + ", cells: " + std::to_string(N) + "}");
    c.velocity.field = "constant";
    if (dim >= 2) c.velocity.params["velocity"] = std::vector<Real>(dim, 0.5), c.velocity.params["velocity"][0] = 1;
    c.initial_condition.profile = "sine";
    c.discretization.reconstruction = reconstruction;
    c.time.final_time = 0.5;
    return c;
}

/// u(T) from @p steps steps of @p method on the grid of @p p.
declib::Form advance(const Problem& p, const std::string& method, int steps)
{
    auto s = make_stepper(method);
    AdvectionRHS F(p, 0);
    declib::Form u = p.project(p.initial->initial());
    const Real T = p.config.time.final_time, dt = T / steps;
    for (int n = 0; n < steps; ++n) s->step(F, u, n * dt, dt);
    return u;
}

/// Observed order in time on a fixed grid, against an RK4 solution with a step 32 times smaller.
Real order_in_time(const Config& c, const std::string& method, int steps)
{
    const Problem p = make_problem(c, PETSC_COMM_WORLD);
    const declib::Form ref = advance(p, "rk4", 32 * steps);
    auto err = [&](int n) {
        declib::Form u = advance(p, method, n);
        u.axpy(-1, ref);
        return u.norm_max();
    };
    return std::log2(err(steps) / err(2 * steps));
}

} // namespace

TEST(Time, MethodsReachTheirOrderInTime)
{
    // 1D, 32 cells, CFL 0.5 and 0.25 (h = 1/32, dt = 1/64 and 1/128).
    const std::pair<const char*, int> methods[] = {
        {"ssprk22", 2}, {"ssprk52", 2}, {"ssprk33", 3}, {"ssprk43", 3}, {"ssprk93", 3}, {"ssprk104", 4},
        {"implicit_midpoint", 2}, {"crank_nicolson", 2}, {"sdirk2", 2}, {"sdirk3", 3}};
    for (const char* recon : {"centered", "weno5"})
        for (const auto& [method, order] : methods) {
            const Real r = order_in_time(config(1, 32, recon), method, 32);
            PetscPrintf(PETSC_COMM_WORLD, "  time order %-18s %-8s %.2f\n", method, recon, r);
            EXPECT_NEAR(r, order, 0.25) << method << " " << recon;
        }
}

TEST(Time, ImplicitMethodsFollowATimeDependentVelocity)
{
    // The deformation field changes with t, so every stage reassembles the Jacobian.
    Config c = config(2, 16, "upwind");
    c.velocity.field = "deformation";
    c.velocity.params.clear();
    c.initial_condition.profile = "gaussian";
    c.initial_condition.params = {{"center", {0.5, 0.5}}, {"width", {0.15}}};
    c.time.final_time = 0.25;
    for (const auto& [method, order] : {std::pair{"crank_nicolson", 2}, std::pair{"sdirk3", 3}}) {
        const Real r = order_in_time(c, method, 16);
        PetscPrintf(PETSC_COMM_WORLD, "  time order %-18s deformation %.2f\n", method, r);
        EXPECT_NEAR(r, order, 0.3) << method;
    }
}

TEST(Time, ImplicitStepsBeyondTheExplicitLimit)
{
    // CFL 4 with WENO5: explicit SSPRK(3,3) blows up, SDIRK3 stays bounded and accurate.
    Config c = config(1, 64, "weno5");
    c.time.cfl = 4;
    c.time.final_time = 1;
    c.time.method = "sdirk3";
    const RunResult r = run(c, PETSC_COMM_WORLD, false);
    EXPECT_EQ(r.steps, 16);
    EXPECT_LT(r.last.l2_error.value(), 0.1);
    c.time.method = "ssprk33";
    c.time.scale_cfl_by_ssp = false;
    const RunResult e = run(c, PETSC_COMM_WORLD, false);
    EXPECT_FALSE(e.last.l2_error.value() < 1); // NaN or large
}

TEST(Time, CflStepScalesWithTheSspCoefficient)
{
    Config c = config(1, 32, "upwind");
    c.time.cfl = 0.5;
    c.time.final_time = 1;
    c.time.method = "ssprk33"; // C = 1: dt = 0.5 / 32
    EXPECT_EQ(run(c, PETSC_COMM_WORLD, false).steps, 64);
    c.time.method = "ssprk104"; // C = 6
    EXPECT_EQ(run(c, PETSC_COMM_WORLD, false).steps, 11);
    c.time.scale_cfl_by_ssp = false;
    EXPECT_EQ(run(c, PETSC_COMM_WORLD, false).steps, 64);
    c.time.method = "implicit_midpoint"; // not SSP: never scaled
    c.time.scale_cfl_by_ssp = true;
    EXPECT_EQ(run(c, PETSC_COMM_WORLD, false).steps, 64);
}

TEST(Time, SkewFormWithMidpointConservesEnergy)
{
    // A solid-body rotation (a Killing field, so the skew form is consistent for every
    // degree) at CFL 2, for each degree and orientation and both representations.
    Real worst = 0;
    for (int k = 0; k <= 2; ++k)
        for (const char* o : {"straight", "twisted"})
            for (const char* rep : {"flux", "vector"}) {
                Config c = config(2, 16, "centered");
                c.form.degree = k;
                c.form.orientation = o;
                c.velocity.field = "solid_body";
                c.velocity.representation = rep;
                c.velocity.params.clear();
                c.initial_condition.profile = "gaussian";
                c.initial_condition.params = {{"center", {0.5, 0.7}}, {"width", {0.1}}};
                c.discretization.lie_form = "skew";
                c.time.method = "implicit_midpoint";
                c.time.cfl = 2;
                c.time.final_time = 0.25;
                const RunResult r = run(c, PETSC_COMM_WORLD, false);
                const Real drift = std::abs(r.last.l2_norm - r.first.l2_norm) / r.first.l2_norm;
                EXPECT_LT(drift, 1e-12) << k << " " << o << " " << rep;
                worst = std::max(worst, drift);
                // The Cartan form with SDIRK2 (L-stable) loses energy.
                c.discretization.lie_form = "cartan";
                c.time.method = "sdirk2";
                const RunResult d = run(c, PETSC_COMM_WORLD, false);
                EXPECT_LT(d.last.l2_norm, r.last.l2_norm * (1 - 1e-6)) << k << " " << o << " " << rep;
            }
    PetscPrintf(PETSC_COMM_WORLD, "  largest relative energy change, skew + midpoint: %.1e\n", worst);
}

TEST(Time, SkewFormConverges)
{
    // The skew form is a consistent discretization: second order in space with midpoint at fixed CFL.
    Config c = config(2, 16, "centered");
    c.form.degree = 1;
    c.discretization.lie_form = "skew";
    c.time.method = "implicit_midpoint";
    c.time.cfl = 0.5;
    auto err = [&](PetscInt N) {
        c.mesh.cells.assign(2, N);
        return run(c, PETSC_COMM_WORLD, false).last.l2_error.value();
    };
    const Real r = std::log2(err(16) / err(32));
    PetscPrintf(PETSC_COMM_WORLD, "  rate skew 1-form midpoint %.2f\n", r);
    EXPECT_GT(r, 1.8);
}

TEST(Time, ImplicitWenoConvergesOnNonsmoothData)
{
    // A cosine bell at CFL 3 with WENO5: Jacobian-free Newton-Krylov (the default) and
    // the Picard iteration with the frozen-reconstruction Jacobian reach the same solution.
    Config c = config(2, 24, "weno5");
    c.form.degree = 2;
    c.form.orientation = "twisted";
    c.velocity.field = "solid_body";
    c.velocity.params.clear();
    c.initial_condition.profile = "cosine_bell";
    c.initial_condition.params = {{"center", {0.5, 0.7}}, {"radius", {0.15}}};
    c.time.method = "sdirk3";
    c.time.cfl = 3;
    c.time.final_time = 0.1;
    const RunResult jfnk = run(c, PETSC_COMM_WORLD, false);
    // The PETSc options of the config hold for the run only.
    c.run.petsc_options["time_snes_mf_operator"] = "0";
    const RunResult picard = run(c, PETSC_COMM_WORLD, false);
    PetscBool set = PETSC_TRUE;
    PetscCallAbort(PETSC_COMM_WORLD, PetscOptionsHasName(nullptr, nullptr, "-time_snes_mf_operator", &set));
    EXPECT_FALSE(set);
    EXPECT_NEAR(jfnk.last.l2_error.value(), picard.last.l2_error.value(), 1e-8);
    // The Picard iteration takes more nonlinear iterations, so the option did reach the solver.
    EXPECT_GT(picard.nonlinear_iterations, jfnk.nonlinear_iterations);
    EXPECT_NEAR(jfnk.last.mass.value(), jfnk.first.mass.value(), 1e-10 * std::abs(jfnk.first.mass.value()));
}
