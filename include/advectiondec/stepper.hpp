/**
 * @file stepper.hpp
 * @brief Time integrators for \f$\partial_t u = F(u, t)\f$ on DecLib forms.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <declib/forms/form.hpp>

#include "advectiondec/config.hpp"

namespace advectiondec {

/// @brief A right-hand side \f$F(u, t)\f$.
class RightHandSide {
public:
    virtual ~RightHandSide() = default;
    /// @brief Write \f$F(u, t)\f$ into @p f (same space as @p u).
    virtual void evaluate(const declib::Form& u, Real t, declib::Form& f) = 0;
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
 * @brief Build a time integrator by name.
 *
 * Known: `forward_euler`, `ssprk22` (Heun), `ssprk33` (Shu–Osher).
 * @throws std::invalid_argument for an unknown name.
 */
[[nodiscard]] std::unique_ptr<TimeStepper> make_stepper(const std::string& name);

} // namespace advectiondec
