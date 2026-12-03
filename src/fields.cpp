#include "advectiondec/fields.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numbers>
#include <set>

namespace advectiondec {

namespace {

constexpr Real pi = std::numbers::pi_v<Real>;

// Reads named parameters, fills defaults, and rejects names it was not asked for.
class ParamReader {
public:
    ParamReader(const Params& p, std::string where) : p_(p), where_(std::move(where)) {}

    std::vector<Real> vector(const std::string& key, std::vector<Real> fallback)
    {
        used_.insert(key);
        const auto it = p_.find(key);
        if (it == p_.end()) return fallback;
        if (it->second.size() != fallback.size())
            throw ConfigError(where_ + "." + key + ": needs " + std::to_string(fallback.size()) + " value(s)");
        return it->second;
    }

    Real scalar(const std::string& key, Real fallback)
    {
        used_.insert(key);
        const auto it = p_.find(key);
        if (it == p_.end()) return fallback;
        if (it->second.size() != 1) throw ConfigError(where_ + "." + key + ": needs 1 value");
        return it->second.front();
    }

    void finish() const
    {
        for (const auto& [k, v] : p_)
            if (!used_.count(k)) {
                std::string list;
                for (const auto& u : used_) list += (list.empty() ? "" : ", ") + u;
                throw ConfigError(where_ + ": unknown parameter '" + k + "' (allowed: " + list + ")");
            }
    }

private:
    const Params& p_;
    std::string where_;
    std::set<std::string> used_;
};

struct Box {
    int n;
    std::vector<Real> L, o;

    Real xi(std::span<const Real> x, int a) const { return (x[a] - o[a]) / L[a]; }
    std::vector<Real> center() const
    {
        std::vector<Real> c(n);
        for (int a = 0; a < n; ++a) c[a] = o[a] + 0.5 * L[a];
        return c;
    }
    Real min_length() const { return *std::min_element(L.begin(), L.end()); }
    // Displacement x - c to the nearest periodic image.
    Real wrap(Real d, int a) const { return d - L[a] * std::round(d / L[a]); }
};

void identity(int n, std::span<Real> J)
{
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) J[a * n + b] = a == b ? 1 : 0;
}

// True if t is a whole multiple of period, up to round-off.
bool at_multiple(Real t, Real period)
{
    const Real m = t / period;
    return std::abs(m - std::round(m)) <= 1e-10 * std::max<Real>(1, std::abs(m));
}

class Constant final : public VelocityField {
public:
    Constant(Box box, std::vector<Real> u) : box_(std::move(box)), u_(std::move(u)) {}
    std::string name() const override { return "constant"; }
    void velocity(std::span<const Real>, Real, std::span<Real> u) const override
    {
        std::copy(u_.begin(), u_.end(), u.begin());
    }
    bool steady() const override { return true; }
    bool divergence_free() const override { return true; }
    Real max_speed(Real) const override
    {
        Real m = 0;
        for (Real v : u_) m = std::max(m, std::abs(v));
        return m;
    }
    bool inverse_flow(std::span<const Real> x, Real t, std::span<Real> y, std::span<Real> J) const override
    {
        for (int a = 0; a < box_.n; ++a) y[a] = x[a] - u_[a] * t;
        identity(box_.n, J);
        return true;
    }

private:
    Box box_;
    std::vector<Real> u_;
};

class SolidBody final : public VelocityField {
public:
    SolidBody(Box box, Real omega, std::vector<Real> c, std::array<Real, 3> axis)
        : box_(std::move(box)), omega_(omega), c_(std::move(c)), a_(axis)
    {
        const Real norm = std::sqrt(a_[0] * a_[0] + a_[1] * a_[1] + a_[2] * a_[2]);
        if (!(norm > 0)) throw ConfigError("velocity.params.axis: must be non-zero");
        for (auto& v : a_) v /= norm;
    }
    std::string name() const override { return "solid_body"; }
    void velocity(std::span<const Real> x, Real, std::span<Real> u) const override
    {
        if (box_.n == 2) {
            u[0] = -omega_ * (x[1] - c_[1]);
            u[1] = omega_ * (x[0] - c_[0]);
            return;
        }
        const Real r[3] = {x[0] - c_[0], x[1] - c_[1], x[2] - c_[2]};
        u[0] = omega_ * (a_[1] * r[2] - a_[2] * r[1]);
        u[1] = omega_ * (a_[2] * r[0] - a_[0] * r[2]);
        u[2] = omega_ * (a_[0] * r[1] - a_[1] * r[0]);
    }
    bool steady() const override { return true; }
    bool divergence_free() const override { return true; }
    Real max_speed(Real) const override
    {
        // |omega| times the largest distance from the centre to a corner bounds every component.
        Real r2max = 0;
        for (int corner = 0; corner < (1 << box_.n); ++corner) {
            Real r2 = 0;
            for (int a = 0; a < box_.n; ++a) {
                const Real xa = box_.o[a] + ((corner >> a) & 1 ? box_.L[a] : 0);
                r2 += (xa - c_[a]) * (xa - c_[a]);
            }
            r2max = std::max(r2max, r2);
        }
        return std::abs(omega_) * std::sqrt(r2max);
    }
    bool inverse_flow(std::span<const Real> x, Real t, std::span<Real> y, std::span<Real> J) const override
    {
        const Real th = -omega_ * t; // rotate back
        const Real c = std::cos(th), s = std::sin(th);
        const int n = box_.n;
        if (n == 2) {
            J[0] = c, J[1] = -s, J[2] = s, J[3] = c;
        } else {
            // Rodrigues: R = c I + s [a]_x + (1 - c) a a^T.
            const auto& a = a_;
            const Real K[3][3] = {{0, -a[2], a[1]}, {a[2], 0, -a[0]}, {-a[1], a[0], 0}};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) J[i * 3 + j] = (i == j ? c : 0) + s * K[i][j] + (1 - c) * a[i] * a[j];
        }
        for (int i = 0; i < n; ++i) {
            y[i] = c_[i];
            for (int j = 0; j < n; ++j) y[i] += J[i * n + j] * (x[j] - c_[j]);
        }
        return true;
    }

private:
    Box box_;
    Real omega_;
    std::vector<Real> c_;
    std::array<Real, 3> a_;
};

class Deformation final : public VelocityField {
public:
    Deformation(Box box, Real period) : box_(std::move(box)), T_(period)
    {
        if (!(T_ > 0)) throw ConfigError("velocity.params.period: must be positive");
    }
    std::string name() const override { return "deformation"; }
    void velocity(std::span<const Real> x, Real t, std::span<Real> u) const override
    {
        const Real g = std::cos(pi * t / T_);
        auto s = [&](int a) { return std::sin(pi * box_.xi(x, a)); };
        auto s2 = [&](int a) { return std::sin(2 * pi * box_.xi(x, a)); };
        const auto& L = box_.L;
        if (box_.n == 2) {
            u[0] = L[0] * s(0) * s(0) * s2(1) * g;
            u[1] = -L[1] * s(1) * s(1) * s2(0) * g;
        } else {
            u[0] = 2 * L[0] * s(0) * s(0) * s2(1) * s2(2) * g;
            u[1] = -L[1] * s2(0) * s(1) * s(1) * s2(2) * g;
            u[2] = -L[2] * s2(0) * s2(1) * s(2) * s(2) * g;
        }
    }
    bool steady() const override { return false; }
    bool divergence_free() const override { return true; }
    Real max_speed(Real t) const override
    {
        const Real g = std::abs(std::cos(pi * t / T_));
        const auto& L = box_.L;
        return g * (box_.n == 2 ? std::max(L[0], L[1]) : std::max({2 * L[0], L[1], L[2]}));
    }
    bool inverse_flow(std::span<const Real> x, Real t, std::span<Real> y, std::span<Real> J) const override
    {
        if (!at_multiple(t, T_)) return false;
        std::copy(x.begin(), x.end(), y.begin());
        identity(box_.n, J);
        return true;
    }

private:
    Box box_;
    Real T_;
};

class Compressible final : public VelocityField {
public:
    Compressible(Box box, Real eps, Real speed, int axis) : box_(std::move(box)), eps_(eps), U_(speed), axis_(axis)
    {
        if (!(std::abs(eps_) < 1)) throw ConfigError("velocity.params.epsilon: must satisfy |epsilon| < 1");
        if (!(U_ != 0)) throw ConfigError("velocity.params.speed: must be non-zero");
        if (axis_ < 0 || axis_ >= box_.n) throw ConfigError("velocity.params.axis: must be an axis of the mesh");
    }
    std::string name() const override { return "compressible"; }
    void velocity(std::span<const Real> x, Real, std::span<Real> u) const override
    {
        std::fill(u.begin(), u.end(), Real(0));
        u[axis_] = U_ * (1 + eps_ * std::sin(2 * pi * box_.xi(x, axis_)));
    }
    bool steady() const override { return true; }
    bool divergence_free() const override { return eps_ == 0; }
    Real max_speed(Real) const override { return std::abs(U_) * (1 + std::abs(eps_)); }
    /// @brief Time for every point to come back to where it started.
    Real period() const { return box_.L[axis_] / (std::abs(U_) * std::sqrt(1 - eps_ * eps_)); }
    bool inverse_flow(std::span<const Real> x, Real t, std::span<Real> y, std::span<Real> J) const override
    {
        if (!at_multiple(t, period())) return false;
        std::copy(x.begin(), x.end(), y.begin());
        identity(box_.n, J);
        return true;
    }

private:
    Box box_;
    Real eps_, U_;
    int axis_;
};

class Sine final : public Profile {
public:
    Sine(Box box, std::vector<Real> m, Real offset) : box_(std::move(box)), m_(std::move(m)), offset_(offset) {}
    std::string name() const override { return "sine"; }
    Real operator()(std::span<const Real> x) const override
    {
        Real phase = 0;
        for (int a = 0; a < box_.n; ++a) phase += m_[a] * box_.xi(x, a);
        return offset_ + std::sin(2 * pi * phase);
    }

private:
    Box box_;
    std::vector<Real> m_;
    Real offset_;
};

class Radial final : public Profile {
public:
    enum class Kind { Gaussian, CosineBell };
    Radial(Box box, Kind kind, std::vector<Real> c, Real scale) : box_(std::move(box)), kind_(kind), c_(std::move(c)), s_(scale)
    {
        if (!(s_ > 0)) throw ConfigError("initial_condition.params: width or radius must be positive");
    }
    std::string name() const override { return kind_ == Kind::Gaussian ? "gaussian" : "cosine_bell"; }
    Real operator()(std::span<const Real> x) const override
    {
        Real r2 = 0;
        for (int a = 0; a < box_.n; ++a) {
            const Real d = box_.wrap(x[a] - c_[a], a);
            r2 += d * d;
        }
        if (kind_ == Kind::Gaussian) return std::exp(-r2 / (s_ * s_));
        const Real r = std::sqrt(r2);
        return r < s_ ? 0.5 * (1 + std::cos(pi * r / s_)) : 0;
    }

private:
    Box box_;
    Kind kind_;
    std::vector<Real> c_;
    Real s_;
};

class BoxProfile final : public Profile {
public:
    BoxProfile(Box box, std::vector<Real> c, std::vector<Real> h) : box_(std::move(box)), c_(std::move(c)), h_(std::move(h)) {}
    std::string name() const override { return "box"; }
    Real operator()(std::span<const Real> x) const override
    {
        for (int a = 0; a < box_.n; ++a)
            if (std::abs(box_.wrap(x[a] - c_[a], a)) > h_[a]) return 0;
        return 1;
    }

private:
    Box box_;
    std::vector<Real> c_, h_;
};

Box make_box(int dim, std::span<const Real> lengths, std::span<const Real> origin)
{
    return Box{dim, {lengths.begin(), lengths.end()}, {origin.begin(), origin.end()}};
}

// Determinant of the k x k minor of the n x n row-major matrix J with rows R and columns C.
Real minor_det(std::span<const Real> J, int n, const std::vector<int>& R, const std::vector<int>& C)
{
    const int k = static_cast<int>(R.size());
    auto m = [&](int i, int j) { return J[R[i] * n + C[j]]; };
    switch (k) {
    case 0: return 1;
    case 1: return m(0, 0);
    case 2: return m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
    default:
        return m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1)) - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0)) +
               m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
    }
}

} // namespace

std::unique_ptr<VelocityField> make_velocity(const VelocityConfig& config, int dim, std::span<const Real> lengths,
                                             std::span<const Real> origin)
{
    const Box box = make_box(dim, lengths, origin);
    ParamReader p(config.params, "velocity.params");
    std::unique_ptr<VelocityField> v;
    const std::string& f = config.field;
    if (f == "constant") {
        v = std::make_unique<Constant>(box, p.vector("velocity", std::vector<Real>(dim, 1.0)));
    } else if (f == "solid_body") {
        if (dim < 2) throw ConfigError("velocity.field: solid_body needs dim 2 or 3");
        const Real omega = p.scalar("omega", 2 * pi);
        const auto c = p.vector("center", box.center());
        std::array<Real, 3> axis{0, 0, 1};
        if (dim == 3) {
            const auto a = p.vector("axis", {0, 0, 1});
            std::copy(a.begin(), a.end(), axis.begin());
        }
        v = std::make_unique<SolidBody>(box, omega, c, axis);
    } else if (f == "deformation") {
        if (dim < 2) throw ConfigError("velocity.field: deformation needs dim 2 or 3");
        v = std::make_unique<Deformation>(box, p.scalar("period", 1));
    } else if (f == "compressible") {
        const Real eps = p.scalar("epsilon", 0.5);
        const Real U = p.scalar("speed", 1);
        const Real axis = p.scalar("axis", 0);
        if (axis != std::round(axis)) throw ConfigError("velocity.params.axis: must be an integer");
        v = std::make_unique<Compressible>(box, eps, U, static_cast<int>(axis));
    } else {
        throw ConfigError("velocity.field: unknown field '" + f +
                          "' (known: constant, solid_body, deformation, compressible)");
    }
    p.finish();
    return v;
}

std::unique_ptr<Profile> make_profile(const std::string& name, const Params& params, int dim,
                                      std::span<const Real> lengths, std::span<const Real> origin)
{
    const Box box = make_box(dim, lengths, origin);
    ParamReader p(params, "initial_condition.params");
    std::unique_ptr<Profile> f;
    if (name == "sine") {
        const auto m = p.vector("wavenumbers", std::vector<Real>(dim, 1.0));
        f = std::make_unique<Sine>(box, m, p.scalar("offset", 0));
    } else if (name == "gaussian") {
        const auto c = p.vector("center", box.center());
        f = std::make_unique<Radial>(box, Radial::Kind::Gaussian, c, p.scalar("width", 0.1 * box.min_length()));
    } else if (name == "cosine_bell") {
        const auto c = p.vector("center", box.center());
        f = std::make_unique<Radial>(box, Radial::Kind::CosineBell, c, p.scalar("radius", 0.25 * box.min_length()));
    } else if (name == "box") {
        const auto c = p.vector("center", box.center());
        std::vector<Real> h(dim);
        for (int a = 0; a < dim; ++a) h[a] = 0.25 * lengths[a];
        f = std::make_unique<BoxProfile>(box, c, p.vector("half_widths", h));
    } else {
        throw ConfigError("initial_condition.profile: unknown profile '" + name +
                          "' (known: sine, gaussian, cosine_bell, box)");
    }
    p.finish();
    return f;
}

std::vector<std::vector<int>> index_sets(int n, int k)
{
    std::vector<std::vector<int>> out;
    for (unsigned mask = 0; mask < (1u << n); ++mask) {
        if (std::popcount(mask) != k) continue;
        std::vector<int> I;
        for (int a = 0; a < n; ++a)
            if (mask >> a & 1u) I.push_back(a);
        out.push_back(I);
    }
    // For n <= 3, increasing masks give the index sets in lexicographic order.
    return out;
}

InitialCondition::InitialCondition(std::unique_ptr<Profile> profile, std::vector<Real> components, int dim, int degree)
    : profile_(std::move(profile)), components_(std::move(components)), dim_(dim), degree_(degree)
{
    const std::size_t count = index_sets(dim, degree).size();
    if (components_.empty()) components_.assign(count, 1.0);
    if (components_.size() != count)
        throw ConfigError("initial_condition.components: a " + std::to_string(degree) + "-form in " +
                          std::to_string(dim) + "D has " + std::to_string(count) + " component(s)");
}

declib::FormFunction InitialCondition::initial() const
{
    auto f = profile_;
    auto c = components_;
    return [f, c](std::span<const Real> x, std::span<declib::Scalar> v) {
        const Real fx = (*f)(x);
        for (std::size_t I = 0; I < c.size(); ++I) v[I] = c[I] * fx;
    };
}

std::optional<declib::FormFunction> InitialCondition::exact(const VelocityField& X, Real t) const
{
    // Check that the flow map is known at t (it does not depend on x).
    const int n = dim_;
    {
        std::vector<Real> x(n, 0), y(n), J(n * n);
        if (!X.inverse_flow(x, t, y, J)) return std::nullopt;
    }
    auto f = profile_;
    auto c = components_;
    const auto sets = index_sets(n, degree_);
    const VelocityField* Xp = &X;
    return [f, c, sets, n, t, Xp](std::span<const Real> x, std::span<declib::Scalar> v) {
        std::array<Real, 3> y{};
        std::array<Real, 9> J{};
        (void)Xp->inverse_flow(x, t, std::span<Real>(y.data(), n), std::span<Real>(J.data(), n * n));
        const Real fy = (*f)(std::span<const Real>(y.data(), n));
        for (std::size_t I = 0; I < sets.size(); ++I) {
            Real s = 0;
            for (std::size_t K = 0; K < sets.size(); ++K)
                if (c[K] != 0) s += c[K] * minor_det(std::span<const Real>(J.data(), n * n), n, sets[K], sets[I]);
            v[I] = fy * s;
        }
    };
}

std::unique_ptr<InitialCondition> make_initial_condition(const InitialConditionConfig& config, int dim, int degree,
                                                         std::span<const Real> lengths, std::span<const Real> origin)
{
    return std::make_unique<InitialCondition>(make_profile(config.profile, config.params, dim, lengths, origin),
                                              config.components, dim, degree);
}

} // namespace advectiondec
