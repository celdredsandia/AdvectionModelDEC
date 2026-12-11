#include <cmath>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <petscvec.h>

#include <declib/declib.hpp>

#include "advectiondec/stepper.hpp"

using namespace advectiondec;

namespace {

// du/dt = -u + cos(t), a linear non-autonomous ODE in every entry.
class Decay final : public RightHandSide {
public:
    void evaluate(const declib::Form& u, Real t, declib::Form& f) override
    {
        PetscCallAbort(PETSC_COMM_WORLD, VecCopy(u.global_vec(), f.global_vec()));
        PetscCallAbort(PETSC_COMM_WORLD, VecScale(f.global_vec(), -1));
        PetscCallAbort(PETSC_COMM_WORLD, VecShift(f.global_vec(), std::cos(t)));
    }
    declib::OpPtr jacobian(const declib::Form& u, Real) override { return -1.0 * declib::identity(u.space_ptr()); }
    bool linear() const override { return true; }
};

// du/dt = -u^2 (entrywise), u(0) = 1: u(t) = 1 / (1 + t). Nonlinear, autonomous.
class Riccati final : public RightHandSide {
public:
    void evaluate(const declib::Form& u, Real, declib::Form& f) override
    {
        PetscCallAbort(PETSC_COMM_WORLD, VecPointwiseMult(f.global_vec(), u.global_vec(), u.global_vec()));
        PetscCallAbort(PETSC_COMM_WORLD, VecScale(f.global_vec(), -1));
    }
    // A diagonal operator -2u, approximated here by -2 u_max (all entries are equal).
    declib::OpPtr jacobian(const declib::Form& u, Real) override
    {
        return (-2 * u.norm_max()) * declib::identity(u.space_ptr());
    }
    bool autonomous() const override { return true; }
};

// u(0) = 1: u(t) = (cos t + sin t) / 2 + exp(-t) / 2.
Real exact(Real t) { return 0.5 * (std::cos(t) + std::sin(t)) + 0.5 * std::exp(-t); }

declib::SpacePtr space()
{
    declib::stag::Topology<1>::Options o;
    o.cells = {8};
    auto topo = declib::stag::Topology<1>::create(PETSC_COMM_WORLD, o);
    auto geom = declib::stag::RectilinearGeometry<1>::create(topo);
    auto M = declib::DiscreteManifold::create(topo, geom); // spaces keep their manifold alive
    return M->space(0, declib::Orientation::Straight);
}

template <class Rhs>
Real error(TimeStepper& s, int steps)
{
    const auto V = space();
    declib::Form u = V->zeros();
    u.fill(1);
    Rhs F;
    const Real T = 1, dt = T / steps;
    for (int n = 0; n < steps; ++n) s.step(F, u, n * dt, dt);
    return std::abs(u.norm_max() - (std::is_same_v<Rhs, Decay> ? exact(T) : 0.5));
}

const char* const all_methods[] = {"forward_euler", "ssprk22", "ssprk32", "ssprk52", "ssprk33", "ssprk43",
                                   "ssprk93", "ssprk163", "ssprk104", "rk4", "implicit_midpoint",
                                   "crank_nicolson", "sdirk2", "sdirk3"};

} // namespace

TEST(Stepper, ReachesItsOrder)
{
    for (const char* name : all_methods) {
        auto s = make_stepper(name);
        const Real rate = std::log2(error<Decay>(*s, 10) / error<Decay>(*s, 20));
        EXPECT_NEAR(rate, s->order(), 0.2) << name;
    }
}

TEST(Stepper, ImplicitMethodsReachTheirOrderOnANonlinearProblem)
{
    for (const char* name : {"implicit_midpoint", "crank_nicolson", "sdirk2", "sdirk3"}) {
        auto s = make_stepper(name);
        ASSERT_TRUE(s->implicit());
        const Real rate = std::log2(error<Riccati>(*s, 10) / error<Riccati>(*s, 20));
        EXPECT_NEAR(rate, s->order(), 0.2) << name;
    }
}

TEST(Stepper, StageTimesAndSspCoefficients)
{
    const auto s = make_stepper("ssprk33");
    const auto* rk = dynamic_cast<const ShuOsherRK*>(s.get());
    ASSERT_NE(rk, nullptr);
    ASSERT_EQ(rk->stages(), 3);
    EXPECT_DOUBLE_EQ(rk->stage_times()[0], 0);
    EXPECT_DOUBLE_EQ(rk->stage_times()[1], 1);
    EXPECT_DOUBLE_EQ(rk->stage_times()[2], 0.5);
    for (const char* name : {"forward_euler", "ssprk22", "ssprk33"}) EXPECT_DOUBLE_EQ(make_stepper(name)->ssp_coefficient(), 1) << name;
    const std::pair<const char*, Real> ssp[] = {{"ssprk32", 2}, {"ssprk52", 4}, {"ssprk43", 2}, {"ssprk93", 6},
                                                {"ssprk163", 12}, {"ssprk104", 6}, {"rk4", 0}};
    for (const auto& [name, C] : ssp) EXPECT_NEAR(make_stepper(name)->ssp_coefficient(), C, 1e-14) << name;
    // Every method is consistent: its last stage time is at most 1, and RK4's are 0, 1/2, 1/2, 1.
    const auto rk4 = make_stepper("rk4");
    const auto& c4 = dynamic_cast<const ShuOsherRK&>(*rk4).stage_times();
    EXPECT_EQ(c4, (std::vector<Real>{0, 0.5, 0.5, 1}));
    for (const char* name : {"rk45", "ssprk12", "ssprk53", "ssprk94", "ssprk", "ssprk033"})
        EXPECT_THROW((void)make_stepper(name), std::invalid_argument) << name;
}
