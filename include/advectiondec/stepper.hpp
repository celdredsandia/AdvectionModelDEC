/**
 * @file stepper.hpp
 * @brief Time integrators for \f$\partial_t u = F(u, t)\f$ on DecLib forms.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <declib/forms/form.hpp>
#include <declib/operators/linear_operator.hpp>

#include "advectiondec/config.hpp"

namespace advectiondec {

/// @brief A right-hand side \f$F(u, t)\f$.
class RightHandSide {
public:
    virtual ~RightHandSide() = default;

    /// @brief Write \f$F(u, t)\f$ into @p f (same space as @p u).
    virtual void evaluate(const declib::Form& u, Real t, declib::Form& f) = 0;

    /**
     * @brief The Jacobian \f$\partial F / \partial u\f$ at (@p u, @p t), or an
     *        approximation of it good enough for Newton's method.
     *
     * Needed by implicit methods. The operator may hold @p u by reference.
     * The default throws std::logic_error.
     */
    [[nodiscard]] virtual declib::OpPtr jacobian(const declib::Form& u, Real t);

    /// @brief True if F is linear in u, so jacobian() is exact and does not depend on u.
    [[nodiscard]] virtual bool linear() const { return false; }

    /// @brief True if jacobian() is the exact derivative (not an approximation).
    [[nodiscard]] virtual bool has_exact_jacobian() const { return linear(); }

    /// @brief True if F does not depend on t.
    [[nodiscard]] virtual bool autonomous() const { return false; }

    /**
     * @brief Impose constraints on a stage value @p u at time @p t: unknowns
     *        set to data (strong boundary conditions), whose rows of F are zero.
     *
     * The steppers call it on every stage value and on the new solution. The
     * default does nothing.
     */
    virtual void constrain(declib::Form& u, Real t)
    {
        (void)u;
        (void)t;
    }
};

/// @brief A one-step time integrator.
class TimeStepper {
public:
    virtual ~TimeStepper() = default;

    /// @brief Registry name.
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief Order of accuracy.
    [[nodiscard]] virtual int order() const = 0;

    /// @brief SSP coefficient C: the method is strong-stability preserving for dt up to C times the Euler limit (0 if not SSP).
    [[nodiscard]] virtual Real ssp_coefficient() const = 0;

    /// @brief True if a step solves equations (and needs RightHandSide::jacobian()).
    [[nodiscard]] virtual bool implicit() const { return false; }

    /// @brief Advance @p u from @p t to @p t + @p dt in place.
    virtual void step(RightHandSide& F, declib::Form& u, Real t, Real dt) = 0;
};

/**
 * @brief An explicit Runge–Kutta method in Shu–Osher form.
 *
 * With \f$u^{(0)} = u^n\f$, the stages are
 * \f$u^{(i)} = \sum_{j<i} \big(\alpha_{ij} u^{(j)} + \Delta t\, \beta_{ij} F(u^{(j)}, t + c_j \Delta t)\big)\f$
 * for \f$i = 1, \dots, s\f$, and \f$u^{n+1} = u^{(s)}\f$. The stage times
 * follow from \f$c_0 = 0\f$, \f$c_i = \sum_{j<i} (\alpha_{ij} c_j + \beta_{ij})\f$.
 * With non-negative coefficients the method is SSP with coefficient
 * \f$\min_{ij} \alpha_{ij} / \beta_{ij}\f$.
 */
class ShuOsherRK final : public TimeStepper {
public:
    /**
     * @param name  Registry name.
     * @param order Order of accuracy.
     * @param alpha Row i (i = 1..s) holds \f$\alpha_{ij}\f$ for j = 0..i-1.
     * @param beta  Same shape as @p alpha.
     */
    ShuOsherRK(std::string name, int order, std::vector<std::vector<Real>> alpha, std::vector<std::vector<Real>> beta);

    [[nodiscard]] std::string name() const override { return name_; }
    [[nodiscard]] int order() const override { return order_; }
    [[nodiscard]] Real ssp_coefficient() const override { return ssp_; }
    void step(RightHandSide& F, declib::Form& u, Real t, Real dt) override;

    /// @brief Number of stages.
    [[nodiscard]] int stages() const noexcept { return static_cast<int>(alpha_.size()); }

    /// @brief Stage times \f$c_j\f$, j = 0..s-1.
    [[nodiscard]] const std::vector<Real>& stage_times() const noexcept { return c_; }

private:
    std::string name_;
    int order_;
    std::vector<std::vector<Real>> alpha_, beta_;
    std::vector<Real> c_;
    Real ssp_ = 0;
};

/**
 * @brief A diagonally implicit Runge–Kutta method.
 *
 * With the Butcher tableau \f$(a_{ij})_{j \le i}\f$, \f$b\f$, \f$c\f$, each
 * stage solves
 * \f$Y_i - \Delta t\, a_{ii} F(Y_i, t + c_i \Delta t) = u^n + \Delta t \sum_{j<i} a_{ij} K_j\f$
 * (or evaluates it, when \f$a_{ii} = 0\f$), sets \f$K_i = F(Y_i, t + c_i \Delta t)\f$,
 * and \f$u^{n+1} = u^n + \Delta t \sum_i b_i K_i\f$.
 *
 * The stage equations are solved with one PETSc `SNES` whose options carry
 * the prefix `time_` (e.g. `-time_snes_rtol`, `-time_ksp_type`,
 * `-time_pc_type`, `-time_snes_monitor`). The right-hand side is wrapped as
 * a declib::NonlinearOperator in a declib::NonlinearProblem solved by a
 * declib::NonlinearSolver; each stage sets the problem's coefficients
 * (1, \f$-\Delta t\, a_{ii}\f$), which keeps the assembled matrices, its
 * right-hand side and the stage time.
 * - For a linear right-hand side the solve is a single Krylov solve
 *   (`SNESKSPONLY`) with the assembled matrix \f$I - \Delta t\, a_{ii} J\f$,
 *   to a relative tolerance of \f$10^{-12}\f$; for a linear, autonomous one
 *   the matrix is assembled once per step size.
 * - For a nonlinear one with an exact Jacobian
 *   (RightHandSide::has_exact_jacobian(): an advected density with the
 *   centered scheme) it is Newton's method with the assembled Jacobian.
 * - Otherwise it is Jacobian-free Newton–Krylov: the Krylov solver applies
 *   the exact Jacobian by finite differences of the residual and is
 *   preconditioned with the assembled RightHandSide::jacobian() (for WENO,
 *   the frozen-reconstruction linearization). Newton stops at a relative
 *   residual of \f$10^{-10}\f$ or an absolute one of \f$10^{-12}\f$.
 *   `-time_snes_mf_operator 0` runs a Picard iteration with the assembled
 *   linearization instead.
 *
 * The Krylov solver is GMRES with ILU (block Jacobi with ILU in parallel).
 */
class DiagonallyImplicitRK final : public TimeStepper {
public:
    /**
     * @param name  Registry name.
     * @param order Order of accuracy.
     * @param a     Row i holds \f$a_{ij}\f$ for j = 0..i (lower triangular).
     * @param b     Weights.
     * @param c     Stage times.
     */
    DiagonallyImplicitRK(std::string name, int order, std::vector<std::vector<Real>> a, std::vector<Real> b,
                         std::vector<Real> c);
    ~DiagonallyImplicitRK() override;
    DiagonallyImplicitRK(const DiagonallyImplicitRK&) = delete;
    DiagonallyImplicitRK& operator=(const DiagonallyImplicitRK&) = delete;

    [[nodiscard]] std::string name() const override { return name_; }
    [[nodiscard]] int order() const override { return order_; }
    [[nodiscard]] Real ssp_coefficient() const override { return 0; }
    [[nodiscard]] bool implicit() const override { return true; }
    void step(RightHandSide& F, declib::Form& u, Real t, Real dt) override;

    /// @brief Number of stages.
    [[nodiscard]] int stages() const noexcept { return static_cast<int>(b_.size()); }

    /// @brief Total nonlinear (Newton) iterations so far.
    [[nodiscard]] long nonlinear_iterations() const noexcept { return nonlinear_its_; }

    /// @brief Total linear (Krylov) iterations so far.
    [[nodiscard]] long linear_iterations() const noexcept { return linear_its_; }

    /// @cond INTERNAL
    struct Solver;
    /// @endcond

private:
    void solve(RightHandSide& F, declib::Form& Y, const declib::Form& rhs, Real t, Real h);

    std::string name_;
    int order_;
    std::vector<std::vector<Real>> a_;
    std::vector<Real> b_, c_;
    std::unique_ptr<Solver> solver_;
    long nonlinear_its_ = 0, linear_its_ = 0;
};

/**
 * @brief Build a time integrator by name.
 *
 * Explicit, in Shu–Osher form:
 * - `forward_euler`;
 * - `ssprk<s>2`, the optimal s-stage second-order SSP method, s >= 2
 *   (`ssprk22` is Heun's method), with C = s - 1;
 * - `ssprk33`, Shu and Osher's method, C = 1;
 * - `ssprk<s>3` with s = m^2, m >= 2 (`ssprk43`, `ssprk93`, `ssprk163`, ...),
 *   Ketcheson's optimal methods, C = s - m;
 * - `ssprk104`, Ketcheson's ten-stage fourth-order method, C = 6;
 * - `rk4`, the classical fourth-order method (not SSP).
 *
 * Implicit (DiagonallyImplicitRK):
 * - `implicit_midpoint` (order 2, symplectic: conserves quadratic invariants);
 * - `crank_nicolson`, the trapezoidal rule (order 2);
 * - `sdirk2`, Alexander's L-stable two-stage method (order 2);
 * - `sdirk3`, Crouzeix's A-stable two-stage method (order 3).
 *
 * @throws std::invalid_argument for an unknown name.
 */
[[nodiscard]] std::unique_ptr<TimeStepper> make_stepper(const std::string& name);

} // namespace advectiondec
