/**
 * @file diagnostics.hpp
 * @brief Errors, invariants and bounds of a discrete solution.
 *
 * A k-cochain value \f$\alpha_\sigma\f$ is an integral over the cell
 * \f$\sigma\f$; its density is \f$\alpha_\sigma / |\sigma|\f$ (with the
 * cell's orientation sign, so a scalar's density is its point value).
 * Norms give each density the volume \f$|\sigma|\,|\sigma^*|\f$ of the cell
 * and its dual (as the diagonal Hodge star does), so they approximate the
 * continuous \f$L^p\f$ norms of the form's components for every degree:
 * \f$\|e\|_1 = \sum |e_\sigma|\, |\sigma^*|\f$,
 * \f$\|e\|_2^2 = \sum e_\sigma^2\, |\sigma^*| / |\sigma|\f$ and
 * \f$\|e\|_\infty = \max |e_\sigma| / |\sigma|\f$.
 */
#pragma once

#include <optional>
#include <string>

#include <declib/forms/form.hpp>

#include "advectiondec/problem.hpp"

namespace advectiondec {

/// @brief One row of the diagnostics time series.
struct DiagnosticsRow {
    int step = 0;                     ///< Time step number.
    Real time = 0;                    ///< Simulation time.
    Real dt = 0;                      ///< Step size used to reach this time (0 at the start).
    std::optional<Real> l1_error;     ///< \f$\|\alpha - \alpha_{exact}\|_1\f$, when the exact solution is known.
    std::optional<Real> l2_error;     ///< \f$\|\alpha - \alpha_{exact}\|_2\f$.
    std::optional<Real> linf_error;   ///< \f$\|\alpha - \alpha_{exact}\|_\infty\f$.
    Real l2_norm = 0;                 ///< \f$\|\alpha\|_2\f$; its square is twice the discrete energy.
    std::optional<Real> mass;         ///< \f$\int \alpha\f$, for top-degree forms (densities).
    std::optional<Real> min;          ///< Minimum density, for scalars (0-forms) and densities (n-forms).
    std::optional<Real> max;          ///< Maximum density.
    std::optional<Real> undershoot;   ///< How far min falls below the reference minimum (0 if not).
    std::optional<Real> overshoot;    ///< How far max rises above the reference maximum (0 if not).
};

/**
 * @brief Computes DiagnosticsRow values for a problem.
 *
 * The reference bounds for undershoot and overshoot are those of the initial
 * data for scalars, and for densities advected by a divergence-free field.
 * For densities in a compressible flow the initial bounds do not hold, so the
 * reference is the exact solution's bounds at that time, and the undershoot
 * and overshoot are left empty when the exact solution is unknown.
 */
class Diagnostics {
public:
    /// @brief Diagnostics of @p problem, with reference bounds from @p initial.
    Diagnostics(const Problem& problem, const declib::Form& initial);

    /// @brief The diagnostics of @p u at step @p step, time @p t, reached with step size @p dt.
    [[nodiscard]] DiagnosticsRow compute(const declib::Form& u, int step, Real t, Real dt) const;

    /// @brief The exact solution at @p t projected into the space, if it is known.
    [[nodiscard]] std::optional<declib::Form> exact(Real t) const;

    /// @brief CSV header line (without newline).
    [[nodiscard]] static std::string csv_header();

    /// @brief CSV line (without newline); unknown values are empty fields.
    [[nodiscard]] static std::string csv_row(const DiagnosticsRow& row);

private:
    [[nodiscard]] declib::Form density(const declib::Form& u) const;

    const Problem& problem_;
    declib::Form measure_; // signed cell measures
    declib::Form abs_measure_;
    declib::Form sign_;
    declib::Form dual_measure_; // |sigma*|
    declib::Form weight_;       // |sigma*| / |sigma|
    bool bounded_;     // scalars and densities
    bool top_degree_;
    Real min0_ = 0, max0_ = 0;
};

} // namespace advectiondec
