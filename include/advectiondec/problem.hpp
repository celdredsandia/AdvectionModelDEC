/**
 * @file problem.hpp
 * @brief Everything a run needs, built from a Config: the grid, the spaces, the
 *        velocity, the initial condition and the Lie derivative.
 */
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <declib/declib.hpp>

#include "advectiondec/config.hpp"
#include "advectiondec/fields.hpp"
#include "advectiondec/stepper.hpp"

namespace advectiondec {

/// @brief One stratum of the form's storage cells on the DMStag grid.
struct StratumInfo {
    DMStagStencilLocation location; ///< DMStag location of the stratum.
    unsigned axes;                  ///< Bit a set when the primal cell of the stratum extends along axis a.
    std::string label;              ///< `pt` for vertices, otherwise the axes it spans, e.g. `x`, `xy`.
};

/// @brief A configured advection problem.
struct Problem {
    Config config;                                            ///< The validated config.
    int dim = 0;                                              ///< Grid dimension.
    std::shared_ptr<const declib::DiscreteManifold> manifold; ///< Grid, mapping and geometry.
    declib::SpacePtr space;                                   ///< Space of the advected k-forms.
    declib::SpacePtr velocity_space;                          ///< Space holding X.
    declib::FieldKind velocity_kind;                          ///< How X is read into velocity_space.
    std::shared_ptr<const declib::ExtrusionScheme> scheme;    ///< Interior product scheme.
    std::vector<StratumInfo> strata;                          ///< Strata of the space's storage cells.
    std::vector<Real> spacing;                                ///< Cell size per axis.
    std::unique_ptr<VelocityField> velocity;                  ///< The analytic velocity.
    std::unique_ptr<InitialCondition> initial;                ///< The initial condition and exact solution.

    /// @brief The de Rham map of the components @p omega into space.
    [[nodiscard]] declib::Form project(const declib::FormFunction& omega) const;

    /// @brief The velocity form at time @p t.
    [[nodiscard]] declib::Form velocity_form(Real t) const;

    /// @brief The time step from the CFL number at time @p t: cfl * min(h) / max|X|.
    [[nodiscard]] Real cfl_dt(Real t) const;
};

/// @brief Build the problem for @p config on @p comm.
[[nodiscard]] Problem make_problem(const Config& config, MPI_Comm comm);

/**
 * @brief The right-hand side \f$F(\alpha, t) = -L_{X(t)} \alpha\f$.
 *
 * Uses DecLib's composed Cartan form, `declib::LieDerivative`, for every
 * reconstruction. For a time-dependent velocity the velocity form is
 * refreshed at each evaluation time.
 */
class AdvectionRHS final : public RightHandSide {
public:
    /// @brief The right-hand side of @p problem, with the velocity at time @p t0.
    explicit AdvectionRHS(const Problem& problem, Real t0 = 0);
    AdvectionRHS(const AdvectionRHS&) = delete;            ///< The Lie derivative holds X by reference.
    AdvectionRHS& operator=(const AdvectionRHS&) = delete; ///< Not assignable.

    void evaluate(const declib::Form& u, Real t, declib::Form& f) override;

    /// @brief The Lie derivative operator.
    [[nodiscard]] const declib::LieDerivative& lie_derivative() const noexcept { return *L_; }

private:
    const Problem& problem_;
    declib::Form X_;
    Real t_X_;
    std::shared_ptr<const declib::LieDerivative> L_;
};

} // namespace advectiondec
