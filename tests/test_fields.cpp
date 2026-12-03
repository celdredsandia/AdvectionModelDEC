#include <cmath>
#include <numbers>

#include <gtest/gtest.h>

#include "advectiondec/fields.hpp"

using namespace advectiondec;

namespace {

constexpr Real pi = std::numbers::pi_v<Real>;

std::unique_ptr<VelocityField> velocity(const std::string& field, int n, Params params = {})
{
    VelocityConfig c;
    c.field = field;
    c.params = std::move(params);
    const std::vector<Real> L(n, 1.0), o(n, 0.0);
    return make_velocity(c, n, L, o);
}

std::unique_ptr<InitialCondition> initial(const std::string& profile, int n, int k, std::vector<Real> comps = {})
{
    InitialConditionConfig c;
    c.profile = profile;
    c.components = std::move(comps);
    const std::vector<Real> L(n, 1.0), o(n, 0.0);
    return make_initial_condition(c, n, k, L, o);
}

// Divergence of X at x by centred differences.
Real divergence(const VelocityField& X, std::vector<Real> x, Real t)
{
    const int n = static_cast<int>(x.size());
    const Real h = 1e-5;
    Real div = 0;
    std::vector<Real> up(n), um(n);
    for (int a = 0; a < n; ++a) {
        auto xp = x, xm = x;
        xp[a] += h;
        xm[a] -= h;
        X.velocity(xp, t, up);
        X.velocity(xm, t, um);
        div += (up[a] - um[a]) / (2 * h);
    }
    return div;
}

} // namespace

TEST(Fields, IndexSetsAreLexicographic)
{
    EXPECT_EQ(index_sets(3, 0), (std::vector<std::vector<int>>{{}}));
    EXPECT_EQ(index_sets(3, 2), (std::vector<std::vector<int>>{{0, 1}, {0, 2}, {1, 2}}));
    EXPECT_EQ(index_sets(2, 1), (std::vector<std::vector<int>>{{0}, {1}}));
}

TEST(Fields, ExactSolutionStartsAtTheInitialCondition)
{
    for (int n = 1; n <= 3; ++n)
        for (const char* field : {"constant", "solid_body", "deformation", "compressible"}) {
            if (n == 1 && std::string(field) != "constant" && std::string(field) != "compressible") continue;
            const auto X = velocity(field, n);
            for (int k = 0; k <= n; ++k) {
                const auto ic = initial("gaussian", n, k);
                const auto ex = ic->exact(*X, 0);
                ASSERT_TRUE(ex.has_value()) << field;
                std::vector<Real> x(n, 0.37), a(index_sets(n, k).size()), b(a.size());
                ic->initial()(x, a);
                (*ex)(x, b);
                for (std::size_t I = 0; I < a.size(); ++I) EXPECT_NEAR(a[I], b[I], 1e-14) << field << " k=" << k;
            }
        }
}

TEST(Fields, ConstantVelocityTranslates)
{
    const auto X = velocity("constant", 2, {{"velocity", {1.0, 0.5}}});
    const auto ic = initial("sine", 2, 1, {2.0, -1.0});
    const auto ex = ic->exact(*X, 0.3);
    ASSERT_TRUE(ex.has_value());
    const std::vector<Real> x{0.2, 0.7}, y{0.2 - 0.3, 0.7 - 0.15};
    std::vector<Real> a(2), b(2);
    (*ex)(x, a);
    ic->initial()(y, b);
    EXPECT_NEAR(a[0], b[0], 1e-14);
    EXPECT_NEAR(a[1], b[1], 1e-14);
}

TEST(Fields, RotationPullsBackOneForms)
{
    // A quarter turn about the centre: y = c + R(-pi/2)(x - c), so
    // y0 - c0 = x1 - c1, y1 - c1 = -(x0 - c0), and dy^0 = dx^1, dy^1 = -dx^0.
    const auto X = velocity("solid_body", 2);
    const auto ic = initial("gaussian", 2, 1, {1.0, 0.0}); // f dx^0
    const auto ex = ic->exact(*X, 0.25);                 // omega = 2 pi
    ASSERT_TRUE(ex.has_value());
    const std::vector<Real> x{0.6, 0.45};
    const std::vector<Real> y{0.5 + (0.45 - 0.5), 0.5 - (0.6 - 0.5)};
    std::vector<Real> a(2), f(2);
    (*ex)(x, a);
    ic->initial()(y, f);
    EXPECT_NEAR(a[0], 0, 1e-14);
    EXPECT_NEAR(a[1], f[0], 1e-14);
}

TEST(Fields, TwoFormsKeepTheirDensityUnderRotation)
{
    // det of a rotation is 1, so the n-form transports like a scalar.
    for (int n : {2, 3}) {
        const auto X = velocity("solid_body", n);
        const auto ic2 = initial("cosine_bell", n, n);
        const auto ic0 = initial("cosine_bell", n, 0);
        const auto a = ic2->exact(*X, 0.1), b = ic0->exact(*X, 0.1);
        std::vector<Real> x(n, 0.41), va(1), vb(1);
        (*a)(x, va);
        (*b)(x, vb);
        EXPECT_NEAR(va[0], vb[0], 1e-14);
    }
}

TEST(Fields, PeriodicFlowsReturnToTheStart)
{
    const auto D = velocity("deformation", 2, {{"period", {2.0}}});
    const auto C = velocity("compressible", 1, {{"epsilon", {0.6}}});
    const auto ic = initial("sine", 2, 0);
    EXPECT_TRUE(ic->exact(*D, 2.0).has_value());
    EXPECT_TRUE(ic->exact(*D, 4.0).has_value());
    EXPECT_FALSE(ic->exact(*D, 1.0).has_value());
    const auto ic1 = initial("sine", 1, 1);
    EXPECT_TRUE(ic1->exact(*C, 1.0 / 0.8).has_value());
    EXPECT_FALSE(ic1->exact(*C, 0.5).has_value());
}

TEST(Fields, DivergenceFreeFieldsAreDivergenceFree)
{
    for (int n : {2, 3})
        for (const char* field : {"solid_body", "deformation"}) {
            const auto X = velocity(field, n);
            EXPECT_TRUE(X->divergence_free());
            for (Real s : {0.13, 0.42, 0.77}) EXPECT_NEAR(divergence(*X, std::vector<Real>(n, s), 0.1), 0, 1e-8) << field;
        }
    const auto C = velocity("compressible", 2);
    EXPECT_FALSE(C->divergence_free());
    EXPECT_GT(std::abs(divergence(*C, {0.1, 0.3}, 0)), 1e-3);
}

TEST(Fields, MaxSpeedBoundsTheVelocity)
{
    for (int n : {2, 3})
        for (const char* field : {"constant", "solid_body", "deformation", "compressible"}) {
            const auto X = velocity(field, n);
            std::vector<Real> u(n);
            for (Real s : {0.0, 0.1, 0.25, 0.6, 0.99}) {
                std::vector<Real> x(n, s);
                x[0] = 1 - s;
                X->velocity(x, 0.2, u);
                for (Real v : u) EXPECT_LE(std::abs(v), X->max_speed(0.2) * (1 + 1e-12)) << field;
            }
        }
}

TEST(Fields, ProfilesArePeriodic)
{
    const std::vector<Real> L{1, 2}, o{0, 0};
    for (const char* name : {"sine", "gaussian", "cosine_bell", "box"}) {
        const auto f = make_profile(name, {}, 2, L, o);
        const std::vector<Real> x{0.3, 0.4}, xs{1.3, -1.6};
        EXPECT_NEAR((*f)(x), (*f)(xs), 1e-12) << name;
    }
}
