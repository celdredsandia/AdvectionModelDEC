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
        for (const char* field : {"constant", "solid_body", "vortex", "deformation", "compressible"}) {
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
        for (const char* field : {"solid_body", "vortex", "deformation"}) {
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
        for (const char* field : {"constant", "solid_body", "vortex", "deformation", "compressible"}) {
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

namespace {

std::unique_ptr<InitialCondition> bundle_initial(const std::string& bundle, int n, int k)
{
    FormConfig f;
    f.degree = k;
    f.bundle = bundle;
    f.rank = bundle == "trivial" ? 2 : n;
    InitialConditionConfig c;
    c.profile = "gaussian";
    c.params = {{"center", std::vector<Real>(n, 0.45)}, {"width", {0.15}}};
    for (int i = 0; i < f.rank; ++i) {
        FiberComponentConfig e{"gaussian", c.params, {}};
        e.params["center"][0] += 0.05 * i;
        e.params["width"][0] += 0.02 * i;
        c.fiber.push_back(e);
    }
    const std::vector<Real> L(n, 1.0), o(n, 0.0);
    return make_initial_condition(c, f, n, L, o);
}

} // namespace

TEST(Fields, VortexIsRigidInsideAndPeriodic)
{
    for (int n : {2, 3}) {
        const auto V = velocity("vortex", n, {{"inner_radius", {0.2}}, {"outer_radius", {0.4}}});
        const auto S = velocity("solid_body", n);
        std::vector<Real> u(n), w(n);
        // Rigid inside the inner radius.
        std::vector<Real> x(n, 0.55);
        V->velocity(x, 0, u);
        S->velocity(x, 0, w);
        for (int a = 0; a < n; ++a) EXPECT_NEAR(u[a], w[a], 1e-14);
        // Zero outside the outer radius, and periodic.
        std::vector<Real> corner(n, 0.02);
        V->velocity(corner, 0, u);
        for (int a = 0; a < n; ++a) EXPECT_EQ(u[a], 0);
        std::vector<Real> p(n, 0.31), q = p;
        q[0] += 1;
        V->velocity(p, 0, u);
        V->velocity(q, 0, w);
        for (int a = 0; a < n; ++a) EXPECT_NEAR(u[a], w[a], 1e-14);
    }
}

TEST(Fields, VortexInverseFlowAndJacobian)
{
    // y(x) keeps the distance to the centre, J is its derivative, and
    // d/dt y(x, t) at t = 0 is -X(x).
    for (int n : {2, 3}) {
        Params params;
        if (n == 3) params["axis"] = {1.0, 2.0, 2.0};
        const auto V = velocity("vortex", n, params);
        const Real t = 0.3, h = 1e-6;
        for (Real s : {0.33, 0.41, 0.6}) {
            std::vector<Real> x(n, s), y(n), J(n * n), yp(n), ym(n), Jd(n * n);
            x[0] = 0.5 + 0.7 * (s - 0.5) + 0.12;
            ASSERT_TRUE(V->inverse_flow(x, t, y, J));
            Real r0 = 0, r1 = 0;
            for (int a = 0; a < n; ++a) r0 += (x[a] - 0.5) * (x[a] - 0.5), r1 += (y[a] - 0.5) * (y[a] - 0.5);
            EXPECT_NEAR(r0, r1, 1e-12);
            for (int b = 0; b < n; ++b) {
                auto xp = x, xm = x;
                xp[b] += h;
                xm[b] -= h;
                (void)V->inverse_flow(xp, t, yp, Jd);
                (void)V->inverse_flow(xm, t, ym, Jd);
                for (int a = 0; a < n; ++a) EXPECT_NEAR(J[a * n + b], (yp[a] - ym[a]) / (2 * h), 1e-7) << n << "D";
            }
            std::vector<Real> u(n);
            V->velocity(x, 0, u);
            (void)V->inverse_flow(x, h, yp, Jd);
            for (int a = 0; a < n; ++a) EXPECT_NEAR((yp[a] - x[a]) / h, -u[a], 1e-5);
        }
    }
}

TEST(Fields, BundleExactSolutionsSolveTheAdvectionEquation)
{
    // For 0-forms: d_t T^a + X . grad T^a - T^b d_b X^a = 0 (vectors) and
    // d_t w_a + X . grad w_a + w_b d_a X^b = 0 (covectors); trivial bundles
    // have no fiber term. Checked by finite differences of the exact
    // solution in the (non-affine) vortex.
    for (int n : {2, 3})
        for (const char* bundle : {"trivial", "tangent", "cotangent"}) {
            const auto X = velocity("vortex", n, {{"inner_radius", {0.05}}, {"outer_radius", {0.45}}});
            const auto ic = bundle_initial(bundle, n, 0);
            const int r = ic->rank();
            const Real t = 0.2, h = 1e-5;
            std::vector<Real> x(n, 0.38);
            x[0] = 0.57;
            auto T = [&](std::vector<Real> y, Real s) {
                std::vector<Real> v(r);
                (*ic->exact(*X, s))(y, v);
                return v;
            };
            const auto Tp = T(x, t + h), Tm = T(x, t - h), T0 = T(x, t);
            std::vector<Real> u(n), G(n * n), up(n), um(n);
            X->velocity(x, t, u);
            std::vector<std::vector<Real>> dT(n);
            for (int b = 0; b < n; ++b) {
                auto xp = x, xm = x;
                xp[b] += h;
                xm[b] -= h;
                const auto a = T(xp, t), c = T(xm, t);
                dT[b].resize(r);
                for (int i = 0; i < r; ++i) dT[b][i] = (a[i] - c[i]) / (2 * h);
                X->velocity(xp, t, up);
                X->velocity(xm, t, um);
                for (int a2 = 0; a2 < n; ++a2) G[a2 * n + b] = (up[a2] - um[a2]) / (2 * h);
            }
            for (int a = 0; a < r; ++a) {
                Real res = (Tp[a] - Tm[a]) / (2 * h);
                for (int b = 0; b < n; ++b) res += u[b] * dT[b][a];
                for (int b = 0; b < n && std::string(bundle) != "trivial"; ++b)
                    res += std::string(bundle) == "tangent" ? -G[a * n + b] * T0[b] : G[b * n + a] * T0[b];
                EXPECT_NEAR(res, 0, 1e-5) << n << "D " << bundle << " component " << a;
            }
        }
}

TEST(Fields, BundleInitialConditionsStartAtTheirComponents)
{
    for (int n : {2, 3})
        for (const char* bundle : {"trivial", "tangent", "cotangent"})
            for (int k = 0; k <= n; ++k) {
                const auto ic = bundle_initial(bundle, n, k);
                const auto X = velocity("vortex", n);
                const int r = ic->rank();
                const std::size_t m = index_sets(n, k).size();
                std::vector<Real> x(n, 0.47), a(m * r), b(m * r);
                ic->initial()(x, a);
                (*ic->exact(*X, 0))(x, b);
                for (std::size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i], b[i], 1e-14);
                // Component c of basis form I sits at I r + c and differs between components.
                if (r > 1) EXPECT_NE(a[0], a[1]);
            }
}
