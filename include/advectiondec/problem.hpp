/**
 * @file problem.hpp
 * @brief Everything a run needs, built from a Config: the grid, the spaces, the
 *        velocity, the initial condition and the Lie derivative.
 */
#pragma once

#include <memory>
#include <optional>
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
    int rank = 1;                                             ///< Fiber rank of the advected form (1 for scalars).
    std::shared_ptr<const declib::DiscreteManifold> manifold; ///< Grid, mapping and geometry.
    declib::SpacePtr space;                                   ///< Space of the advected k-forms (bundle-valued if configured).
    declib::SpacePtr velocity_space;                          ///< Space holding X.
    declib::FieldKind velocity_kind;                          ///< How X is read into velocity_space.
    std::shared_ptr<const declib::ExtrusionScheme> scheme;    ///< Interior product scheme.
    std::vector<StratumInfo> strata;                          ///< Strata of the space's storage cells.
    std::vector<Real> spacing;                                ///< Cell size per axis.
    std::unique_ptr<VelocityField> velocity;                  ///< The analytic velocity.
    std::unique_ptr<InitialCondition> initial;                ///< The initial condition and exact solution.
    std::unique_ptr<Profile> density;                         ///< The prescribed density of `velocity.density`, or null.
    declib::SpacePtr density_space;                           ///< Twisted n-forms, for the density; null without one.

    /// @brief The de Rham map of the components @p omega into space.
    [[nodiscard]] declib::Form project(const declib::FormFunction& omega) const;

    /// @brief The velocity form at time @p t, with its values outside an open grid. With a density it is the
    ///        mass flux, the de Rham map of \f$\rho u\f$.
    [[nodiscard]] declib::Form velocity_form(Real t) const;

    /// @brief The density \f$\rho\f$ as a twisted n-form, with its values outside an open grid (needs a density).
    [[nodiscard]] declib::Form density_form() const;

    /// @brief True if the density of `velocity.density` is the advected form itself.
    [[nodiscard]] bool advected_density() const { return config.velocity.density.profile == "advected"; }

    /// @brief True if the velocity form does not change with time (with an advected density the mass flux
    ///        follows the exact density).
    [[nodiscard]] bool velocity_steady() const { return velocity->steady() && !advected_density(); }

    /// @brief True if some axis is open (the form enters with inflow data).
    [[nodiscard]] bool open() const { return config.mesh.open(); }

    /// @brief Set the inflow data of @p u at time @p t: the exterior values from `inflow.data`.
    void set_inflow(declib::Form& u, Real t) const;

    /// @brief The time step from the CFL number at time @p t: cfl * min(h) / max|X|.
    [[nodiscard]] Real cfl_dt(Real t) const;
};

/// @brief Build the problem for @p config on @p comm.
[[nodiscard]] Problem make_problem(const Config& config, MPI_Comm comm);

/**
 * @brief The right-hand side \f$F(\alpha, t) = -L_{X(t)} \alpha\f$.
 *
 * With `discretization.lie_form: cartan`, \f$L_X\f$ is DecLib's
 * declib::LieDerivative for any reconstruction. With `skew`, it is the
 * split form \f$\tfrac12 (L_X - M^{-1} L_X^\dagger M)\f$ of the centered
 * \f$L_X\f$, with \f$M\f$ the mass matrix (diagonal Hodge star) and
 * \f$L_X^\dagger\f$ the pairing adjoint: it is skew-adjoint in the energy
 * inner product \f$\langle \alpha, M \alpha \rangle\f$, so implicit midpoint
 * conserves the energy to round-off. It equals \f$L_X\f$ in the continuum
 * when \f$L_X\f$ is skew-adjoint in \f$L^2\f$: for divergence-free \f$X\f$
 * on 0-forms and n-forms, and for Killing fields (translations, rotations)
 * on every degree. It is DecLib's declib::SkewLieDerivative, which on open
 * grids (0-forms) adds the summation-by-parts boundary terms with the inflow
 * data taken as `inflow.skew` says: a SAT penalty, or strongly, by setting
 * the inflow vertices to the data in constrain().
 *
 * Options of the cartan form: `discretization.fiber_term: adjoint` builds
 * the fiber term of covector-valued volume forms as the adjoint of the
 * transport term (declib::LieFiber::Adjoint), and `velocity.density` makes X
 * the mass flux \f$F\f$ of \f$\rho u\f$ and advects by \f$F / \bar\rho\f$
 * (declib::LieOptions::density).
 *
 * On open grids the form enters with the inflow data of `inflow.data`, set
 * as the exterior values of a copy of \f$\alpha\f$ at the time of each
 * evaluation, so \f$F\f$ is affine in \f$\alpha\f$ and depends on time
 * whenever the data do; the Jacobian is its linear part.
 */
class AdvectionRHS final : public RightHandSide {
public:
    /// @brief The right-hand side of @p problem, with the velocity at time @p t0.
    explicit AdvectionRHS(const Problem& problem, Real t0 = 0);
    AdvectionRHS(const AdvectionRHS&) = delete;            ///< The Lie derivative holds X by reference.
    AdvectionRHS& operator=(const AdvectionRHS&) = delete; ///< Not assignable.

    void evaluate(const declib::Form& u, Real t, declib::Form& f) override;

    /// @brief \f$-\partial (L_X \alpha) / \partial \alpha\f$: exact for centered, upwind and the skew form; for WENO the frozen-reconstruction (Picard) linearization.
    [[nodiscard]] declib::OpPtr jacobian(const declib::Form& u, Real t) override;

    [[nodiscard]] bool linear() const override;
    /// @brief True unless the scheme's Lie derivative has only an approximate Jacobian (WENO, smooth switches with an advected density).
    [[nodiscard]] bool has_exact_jacobian() const override;
    [[nodiscard]] bool autonomous() const override;

    /// @brief Set the inflow vertices of @p u to the data at @p t (skew form, strong inflow; otherwise nothing).
    void constrain(declib::Form& u, Real t) override;

    /**
     * @brief The boundary terms of the energy rate \f$\tfrac{d}{dt} \tfrac12 \|\alpha\|_2^2\f$ at
     *        (@p u, @p t), for the skew form on open grids (see
     *        declib::SkewLieDerivative::boundary_energy_rate()); empty otherwise.
     */
    [[nodiscard]] std::optional<Real> boundary_flux(const declib::Form& u, Real t);

private:
    void set_time(Real t);

    // A copy of the argument carrying the inflow data at time t (open grids).
    const declib::Form& with_inflow(const declib::Form& u, Real t, declib::Form& w, Real& tw);

    const Problem& problem_;
    declib::Form X_;
    Real t_X_;
    std::optional<declib::Form> rho_; // the density of velocity.density, held by L_
    declib::Form w_, wj_;  // copies of the argument with inflow data, for evaluate() and jacobian()
    Real t_w_ = -1, t_wj_ = -1;
    std::shared_ptr<const declib::LieDerivative> L_;     // cartan
    std::shared_ptr<const declib::SkewLieDerivative> S_; // skew
};

} // namespace advectiondec
