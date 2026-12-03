#include <cmath>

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
};

// u(0) = 1: u(t) = (cos t + sin t) / 2 + exp(-t) / 2.
Real exact(Real t) { return 0.5 * (std::cos(t) + std::sin(t)) + 0.5 * std::exp(-t); }

declib::SpacePtr space()
{
    declib::stag::Topology<1>::Options o;
    o.cells = {8};
    auto topo = declib::stag::Topology<1>::create(PETSC_COMM_WORLD, o);
    auto geom = declib::stag::UniformGeometry<1>::create(topo);
    auto M = declib::DiscreteManifold::create(topo, geom); // spaces keep their manifold alive
    return M->space(0, declib::Orientation::Straight);
}

Real error(TimeStepper& s, int steps)
{
    const auto V = space();
    declib::Form u = V->zeros();
    u.fill(1);
    Decay F;
    const Real T = 1, dt = T / steps;
    for (int n = 0; n < steps; ++n) s.step(F, u, n * dt, dt);
    return std::abs(u.norm_max() - exact(T));
}

} // namespace

TEST(Stepper, ReachesItsOrder)
{
    for (const char* name : {"forward_euler", "ssprk22", "ssprk33"}) {
        auto s = make_stepper(name);
        const Real e1 = error(*s, 20), e2 = error(*s, 40);
        const Real rate = std::log2(e1 / e2);
        EXPECT_NEAR(rate, s->order(), 0.15) << name;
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
    EXPECT_THROW((void)make_stepper("rk45"), std::invalid_argument);
}
