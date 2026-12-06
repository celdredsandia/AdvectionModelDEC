#include "advectiondec/stepper.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <declib/forms/form_space.hpp>
#include <declib/operators/nonlinear_operator.hpp>
#include <declib/solvers/nonlinear_solver.hpp>
#include <petscsnes.h>
#include <petscvec.h>

namespace advectiondec {

declib::OpPtr RightHandSide::jacobian(const declib::Form&, Real)
{
    throw std::logic_error("this right-hand side has no Jacobian, which implicit methods need");
}

ShuOsherRK::ShuOsherRK(std::string name, int order, std::vector<std::vector<Real>> alpha,
                       std::vector<std::vector<Real>> beta)
    : name_(std::move(name)), order_(order), alpha_(std::move(alpha)), beta_(std::move(beta))
{
    const std::size_t s = alpha_.size();
    if (s == 0 || beta_.size() != s) throw std::invalid_argument(name_ + ": alpha and beta need the same stages");
    for (std::size_t i = 0; i < s; ++i)
        if (alpha_[i].size() != i + 1 || beta_[i].size() != i + 1)
            throw std::invalid_argument(name_ + ": stage " + std::to_string(i + 1) + " needs " + std::to_string(i + 1) +
                                        " coefficients");
    c_.assign(s, 0);
    for (std::size_t i = 1; i < s; ++i)
        for (std::size_t j = 0; j <= i - 1; ++j) c_[i] += alpha_[i - 1][j] * c_[j] + beta_[i - 1][j];
    // SSP coefficient, if every coefficient is non-negative.
    Real C = std::numeric_limits<Real>::infinity();
    bool ssp = true;
    for (std::size_t i = 0; i < s; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            const Real a = alpha_[i][j], b = beta_[i][j];
            if (a < 0 || b < 0) ssp = false;
            if (b > 0) C = std::min(C, a / b);
        }
    ssp_ = ssp ? C : 0;
}

void ShuOsherRK::step(RightHandSide& F, declib::Form& u, Real t, Real dt)
{
    const int s = stages();
    const auto& V = u.space();
    std::vector<declib::Form> U, K;
    U.reserve(s + 1);
    K.reserve(s);
    U.push_back(u.copy());
    F.constrain(U[0], t);
    for (int i = 1; i <= s; ++i) {
        K.push_back(V.zeros());
        F.evaluate(U[i - 1], t + c_[i - 1] * dt, K[i - 1]);
        declib::Form next = V.zeros();
        for (int j = 0; j < i; ++j) {
            const Real a = alpha_[i - 1][j], b = beta_[i - 1][j];
            if (a != 0) next.axpy(a, U[j]);
            if (b != 0) next.axpy(dt * b, K[j]);
        }
        F.constrain(next, t + (i < s ? c_[i] : 1) * dt);
        U.push_back(std::move(next));
    }
    u = std::move(U[s]);
}

// ---------------------------------------------------------------------------
// Diagonally implicit Runge–Kutta

namespace {

// y = F(x, t) at the current stage time, as a DecLib NonlinearOperator, so that
// a declib::NonlinearProblem holds the stage residual Y - h F(Y, t) - rhs.
class StageOperator final : public declib::NonlinearOperator {
public:
    explicit StageOperator(declib::SpacePtr space) : space_(std::move(space)) {}

    void set(RightHandSide& F, Real t)
    {
        F_ = &F;
        t_ = t;
    }

    [[nodiscard]] const declib::SpacePtr& domain() const noexcept override { return space_; }
    [[nodiscard]] const declib::SpacePtr& range() const noexcept override { return space_; }
    void apply(const declib::Form& x, declib::Form& y) const override { F_->evaluate(x, t_, y); }
    [[nodiscard]] declib::OpPtr jacobian(const declib::Form& x) const override { return F_->jacobian(x, t_); }
    [[nodiscard]] bool has_exact_jacobian() const noexcept override { return F_->has_exact_jacobian(); }
    [[nodiscard]] std::string name() const override { return "StageOperator"; }

private:
    declib::SpacePtr space_;
    RightHandSide* F_ = nullptr;
    Real t_ = 0;
};

void check(PetscErrorCode ierr, const char* what)
{
    if (ierr) throw std::runtime_error(std::string("PETSc error in ") + what);
}

} // namespace

struct DiagonallyImplicitRK::Solver {
    std::shared_ptr<StageOperator> op;
    declib::NonlinearProblemPtr problem;
    std::unique_ptr<declib::NonlinearSolver> solver;
    Real assembled_h = -1; // h of the matrix, when the Jacobian is constant
};

DiagonallyImplicitRK::DiagonallyImplicitRK(std::string name, int order, std::vector<std::vector<Real>> a,
                                           std::vector<Real> b, std::vector<Real> c)
    : name_(std::move(name)), order_(order), a_(std::move(a)), b_(std::move(b)), c_(std::move(c))
{
    const std::size_t s = b_.size();
    if (s == 0 || a_.size() != s || c_.size() != s)
        throw std::invalid_argument(name_ + ": a, b and c need the same stages");
    for (std::size_t i = 0; i < s; ++i)
        if (a_[i].size() != i + 1)
            throw std::invalid_argument(name_ + ": row " + std::to_string(i) + " of a needs " + std::to_string(i + 1) +
                                        " coefficients");
}

DiagonallyImplicitRK::~DiagonallyImplicitRK() = default;

void DiagonallyImplicitRK::solve(RightHandSide& F, declib::Form& Y, const declib::Form& rhs, Real t, Real h)
{
    if (!solver_ || solver_->op->domain().get() != Y.space_ptr().get()) {
        solver_ = std::make_unique<Solver>();
        Solver& s = *solver_;
        MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(Y.global_vec()));
        s.op = std::make_shared<StageOperator>(Y.space_ptr());
        s.op->set(F, t);
        s.problem = declib::NonlinearProblem::create(std::static_pointer_cast<const declib::NonlinearOperator>(s.op),
                                                     rhs);
        s.problem->set_coefficients(1, -h);
        // Linear right-hand sides take one Krylov solve with the assembled Jacobian, and
        // nonlinear ones with an exact Jacobian (an advected density, centered) Newton with it.
        // Otherwise Jacobian-free Newton–Krylov, preconditioned with the assembled
        // linearization, unless -time_snes_mf_operator 0 (Picard with that linearization).
        PetscBool mf = PETSC_TRUE;
        check(PetscOptionsGetBool(nullptr, "time_", "-snes_mf_operator", &mf, nullptr), "PetscOptionsGetBool");
        s.problem->set_jacobian(F.has_exact_jacobian() ? declib::JacobianMode::Exact
                                : mf                   ? declib::JacobianMode::FiniteDifference
                                                       : declib::JacobianMode::Approximate);
        declib::NonlinearSolverOptions o;
        o.prefix = "time_";
        o.atol = 1e-12;
        o.rtol = 1e-10;
        o.stol = 0;
        o.max_it = 100;
        o.throw_on_divergence = false;
        o.essential_conditions = false; // the right-hand side constrains the form itself
        s.solver = std::make_unique<declib::NonlinearSolver>(comm, o);
        s.solver->set_problem(s.problem);
        SNES snes = s.solver->snes();
        if (F.linear()) check(SNESSetType(snes, SNESKSPONLY), "SNESSetType");
        KSP ksp;
        check(SNESGetKSP(snes, &ksp), "SNESGetKSP");
        check(KSPSetType(ksp, KSPGMRES), "KSPSetType");
        check(KSPSetTolerances(ksp, 1e-12, 1e-14, PETSC_CURRENT, 1000), "KSPSetTolerances");
        PC pc;
        check(KSPGetPC(ksp, &pc), "KSPGetPC");
        int size = 1;
        MPI_Comm_size(comm, &size);
        check(PCSetType(pc, size == 1 ? PCILU : PCBJACOBI), "PCSetType");
        // The options database still overrides these defaults.
        check(SNESSetFromOptions(snes), "SNESSetFromOptions");
    }
    Solver& s = *solver_;
    // The stage equation Y - h F(Y, t) = rhs.
    s.op->set(F, t);
    s.problem->set_coefficients(1, -h);
    check(VecCopy(rhs.global_vec(), s.problem->rhs().global_vec()), "VecCopy");
    SNES snes = s.solver->snes();
    // A constant Jacobian is assembled once per value of h.
    if (F.linear() && F.autonomous() && h != s.assembled_h) {
        check(SNESSetLagJacobian(snes, -2), "SNESSetLagJacobian");
        s.assembled_h = h;
    }
    const declib::NonlinearSolveResult res = s.solver->solve(Y);
    KSP ksp;
    check(SNESGetKSP(snes, &ksp), "SNESGetKSP");
    KSPConvergedReason kreason;
    check(KSPGetConvergedReason(ksp, &kreason), "KSPGetConvergedReason");
    if (!res.converged || kreason < 0)
        throw std::runtime_error(name_ + ": the stage solve did not converge (SNES reason " +
                                 std::to_string(res.reason) + ", KSP reason " +
                                 std::to_string(static_cast<int>(kreason)) + "); see -time_snes_monitor");
    nonlinear_its_ += res.iterations;
    linear_its_ += res.linear_iterations;
}

void DiagonallyImplicitRK::step(RightHandSide& F, declib::Form& u, Real t, Real dt)
{
    const int s = stages();
    const auto& V = u.space();
    std::vector<declib::Form> K;
    K.reserve(s);
    for (int i = 0; i < s; ++i) {
        declib::Form rhs = u.copy();
        for (int j = 0; j < i; ++j)
            if (a_[i][j] != 0) rhs.axpy(dt * a_[i][j], K[j]);
        const Real ti = t + c_[i] * dt, h = dt * a_[i][i];
        // Constrained unknowns have zero rows in F, so the stage keeps them at rhs.
        F.constrain(rhs, ti);
        K.push_back(V.zeros());
        if (h == 0) {
            F.evaluate(rhs, ti, K[i]);
            continue;
        }
        declib::Form Y = rhs.copy();
        solve(F, Y, rhs, ti, h);
        // K_i = (Y_i - rhs_i) / h, which equals F(Y_i, t_i) at the solution.
        K[i].axpy(1 / h, Y);
        K[i].axpy(-1 / h, rhs);
    }
    for (int i = 0; i < s; ++i)
        if (b_[i] != 0) u.axpy(dt * b_[i], K[i]);
    F.constrain(u, t + dt);
}

// ---------------------------------------------------------------------------
// Registry

namespace {

using Table = std::vector<std::vector<Real>>;

// Optimal s-stage second-order SSP method, C = s - 1.
std::unique_ptr<TimeStepper> ssprk_s2(const std::string& name, int s)
{
    Table alpha(s), beta(s);
    for (int i = 0; i < s; ++i) alpha[i].assign(i + 1, 0), beta[i].assign(i + 1, 0);
    for (int i = 0; i < s - 1; ++i) alpha[i][i] = 1, beta[i][i] = 1.0 / (s - 1);
    alpha[s - 1][0] = 1.0 / s;
    alpha[s - 1][s - 1] = (s - 1.0) / s;
    beta[s - 1][s - 1] = 1.0 / s;
    return std::make_unique<ShuOsherRK>(name, 2, std::move(alpha), std::move(beta));
}

// Ketcheson's optimal third-order SSP method with s = m^2 stages, C = s - m
// (D. I. Ketcheson, SIAM J. Sci. Comput. 30 (2008) 2113-2136).
std::unique_ptr<TimeStepper> ssprk_m2_3(const std::string& name, int m)
{
    const int s = m * m;
    const Real r = s - m;
    Table alpha(s), beta(s);
    for (int i = 0; i < s; ++i) alpha[i].assign(i + 1, 0), beta[i].assign(i + 1, 0);
    // Stage i (1-based) computes u^(i) from u^(i-1) by an Euler step of size dt / r,
    // except stage k = m(m+1)/2, which blends in u^(k1), k1 = (m-1)(m-2)/2.
    const int k = m * (m + 1) / 2, k1 = (m - 1) * (m - 2) / 2;
    for (int i = 1; i <= s; ++i) {
        if (i == k) {
            alpha[i - 1][k1] = m / (2.0 * m - 1);
            alpha[i - 1][i - 1] = (m - 1) / (2.0 * m - 1);
            beta[i - 1][i - 1] = (m - 1) / ((2.0 * m - 1) * r);
        } else {
            alpha[i - 1][i - 1] = 1;
            beta[i - 1][i - 1] = 1 / r;
        }
    }
    return std::make_unique<ShuOsherRK>(name, 3, std::move(alpha), std::move(beta));
}

// Ketcheson's SSPRK(10,4), C = 6, in Shu–Osher form.
std::unique_ptr<TimeStepper> ssprk104()
{
    Table alpha(10), beta(10);
    for (int i = 0; i < 10; ++i) alpha[i].assign(i + 1, 0), beta[i].assign(i + 1, 0);
    for (int i = 0; i < 10; ++i) alpha[i][i] = 1, beta[i][i] = 1.0 / 6;
    // u^(5) = 3/5 u^(0) + 2/5 (u^(4) + dt/6 F(u^(4)))
    alpha[4][4] = 0.4, beta[4][4] = 1.0 / 15, alpha[4][0] = 0.6;
    // u^(10) = 1/25 u^(0) + 9/25 (u^(4) + dt/6 F(u^(4))) + 3/5 (u^(9) + dt/6 F(u^(9)))
    alpha[9][0] = 1.0 / 25, alpha[9][4] = 9.0 / 25, beta[9][4] = 3.0 / 50;
    alpha[9][9] = 0.6, beta[9][9] = 0.1;
    return std::make_unique<ShuOsherRK>("ssprk104", 4, std::move(alpha), std::move(beta));
}

std::unique_ptr<TimeStepper> rk4()
{
    Table alpha{{1}, {1, 0}, {1, 0, 0}, {1, 0, 0, 0}};
    Table beta{{0.5}, {0, 0.5}, {0, 0, 1}, {1.0 / 6, 1.0 / 3, 1.0 / 3, 1.0 / 6}};
    return std::make_unique<ShuOsherRK>("rk4", 4, std::move(alpha), std::move(beta));
}

std::unique_ptr<TimeStepper> implicit_method(const std::string& name)
{
    if (name == "implicit_midpoint")
        return std::make_unique<DiagonallyImplicitRK>(name, 2, Table{{0.5}}, std::vector<Real>{1},
                                                      std::vector<Real>{0.5});
    if (name == "crank_nicolson")
        return std::make_unique<DiagonallyImplicitRK>(name, 2, Table{{0}, {0.5, 0.5}}, std::vector<Real>{0.5, 0.5},
                                                      std::vector<Real>{0, 1});
    if (name == "sdirk2") {
        const Real g = 1 - 1 / std::sqrt(2.0);
        return std::make_unique<DiagonallyImplicitRK>(name, 2, Table{{g}, {1 - g, g}}, std::vector<Real>{1 - g, g},
                                                      std::vector<Real>{g, 1});
    }
    if (name == "sdirk3") {
        const Real g = 0.5 + std::sqrt(3.0) / 6;
        return std::make_unique<DiagonallyImplicitRK>(name, 3, Table{{g}, {1 - 2 * g, g}},
                                                      std::vector<Real>{0.5, 0.5}, std::vector<Real>{g, 1 - g});
    }
    return nullptr;
}

// Parse "ssprk<s><p>": the last digit is the order, the digits before it the stages.
bool parse_ssprk(const std::string& name, int& s, int& p)
{
    const std::string prefix = "ssprk";
    if (name.rfind(prefix, 0) != 0 || name.size() < prefix.size() + 2) return false;
    const std::string digits = name.substr(prefix.size());
    for (char ch : digits)
        if (ch < '0' || ch > '9') return false;
    if (digits[0] == '0' || digits.size() > 4) return false;
    s = std::stoi(digits.substr(0, digits.size() - 1));
    p = digits.back() - '0';
    return true;
}

} // namespace

std::unique_ptr<TimeStepper> make_stepper(const std::string& name)
{
    if (name == "forward_euler")
        return std::make_unique<ShuOsherRK>(name, 1, Table{{1}}, Table{{1}});
    if (name == "ssprk33")
        return std::make_unique<ShuOsherRK>(name, 3, Table{{1}, {0.75, 0.25}, {1.0 / 3, 0, 2.0 / 3}},
                                            Table{{1}, {0, 0.25}, {0, 0, 2.0 / 3}});
    if (name == "ssprk104") return ssprk104();
    if (name == "rk4") return rk4();
    if (auto m = implicit_method(name)) return m;
    int s = 0, p = 0;
    if (parse_ssprk(name, s, p)) {
        if (p == 2 && s >= 2) return ssprk_s2(name, s);
        if (p == 3) {
            const int m = static_cast<int>(std::lround(std::sqrt(static_cast<double>(s))));
            if (m >= 2 && m * m == s) return ssprk_m2_3(name, m);
        }
    }
    throw std::invalid_argument("unknown time method '" + name +
                                "' (known: forward_euler, ssprk<s>2 for s >= 2, ssprk33, ssprk<m*m>3 for m >= 2, "
                                "ssprk104, rk4, implicit_midpoint, crank_nicolson, sdirk2, sdirk3)");
}

} // namespace advectiondec
