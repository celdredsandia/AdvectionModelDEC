/**
 * @file fields.hpp
 * @brief Analytic velocity fields, initial conditions and exact solutions.
 *
 * The exact solution of \f$\partial_t \alpha + L_X \alpha = 0\f$ is the
 * pushforward of the initial form by the flow \f$\phi_t\f$ of \f$X\f$:
 * \f$\alpha(t) = \psi_t^* \alpha_0\f$ with \f$\psi_t = \phi_t^{-1}\f$. In
 * components, with \f$y = \psi_t(x)\f$,
 * \f[
 *   \alpha(t)_I(x) = \sum_J \alpha_{0,J}(y)\, \det\Big(\frac{\partial y_J}{\partial x_I}\Big),
 * \f]
 * the sum over increasing index sets \f$J\f$ of size \f$k\f$ and the
 * determinant that of the \f$k \times k\f$ minor of the Jacobian of
 * \f$\psi_t\f$ with rows \f$J\f$ and columns \f$I\f$.
 */
#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <declib/geometry/geometry.hpp>

#include "advectiondec/config.hpp"

namespace advectiondec {

/// @brief A velocity field \f$X(x, t)\f$ on the periodic box, with its inverse flow map where it is known.
class VelocityField {
public:
    virtual ~VelocityField() = default;

    /// @brief Registry name.
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief Write \f$X(x, t)\f$ into @p u (length n).
    virtual void velocity(std::span<const Real> x, Real t, std::span<Real> u) const = 0;

    /// @brief True if \f$X\f$ does not depend on time.
    [[nodiscard]] virtual bool steady() const = 0;

    /// @brief An upper bound of \f$|X^b|\f$ over the domain and all axes b at time @p t, for the CFL condition.
    [[nodiscard]] virtual Real max_speed(Real t) const = 0;

    /// @brief True if the incompressible case: \f$\nabla \cdot X = 0\f$.
    [[nodiscard]] virtual bool divergence_free() const = 0;

    /**
     * @brief The inverse flow map \f$y = \psi_t(x)\f$ and its Jacobian, if known at time @p t.
     *
     * @p J is row-major, \f$J_{ab} = \partial y_a / \partial x_b\f$. Points
     * may land outside the box; profiles are periodic.
     * @return false if the flow map is not known at @p t (the exact solution is then unknown).
     */
    virtual bool inverse_flow(std::span<const Real> x, Real t, std::span<Real> y, std::span<Real> J) const = 0;
};

/**
 * @brief Build a velocity field from its config.
 *
 * Fields and their parameters (defaults in brackets; c is the box centre):
 * - `constant`: `velocity` [1 per axis]. \f$X = u\f$.
 * - `solid_body` (2D, 3D): `omega` [\f$2\pi\f$], `center` [c], `axis` (3D) [0, 0, 1].
 *   Rotation at angular velocity \f$\omega\f$ about the centre (and axis).
 *   Not periodic: keep the solution inside the inscribed ball.
 * - `deformation` (2D, 3D): `period` [1]. The divergence-free swirling flows
 *   of LeVeque, scaled to the box, modulated by \f$\cos(\pi t / T)\f$; the
 *   flow returns to the identity at multiples of T.
 * - `compressible`: `epsilon` [0.5], `speed` [1], `axis` [0].
 *   \f$X = U (1 + \epsilon \sin(2\pi \xi_a))\, e_a\f$ with \f$\xi_a\f$ the
 *   normalized coordinate; every point returns after
 *   \f$P = L_a / (U \sqrt{1 - \epsilon^2})\f$.
 *
 * @throws ConfigError for an unknown field, unknown parameters, or values that do not fit.
 */
[[nodiscard]] std::unique_ptr<VelocityField> make_velocity(const VelocityConfig& config, int dim,
                                                           std::span<const Real> lengths,
                                                           std::span<const Real> origin);

/// @brief A periodic scalar profile \f$f(x)\f$.
class Profile {
public:
    virtual ~Profile() = default;

    /// @brief Registry name.
    [[nodiscard]] virtual std::string name() const = 0;

    /// @brief \f$f(x)\f$; @p x may lie outside the box (the profile is periodic).
    [[nodiscard]] virtual Real operator()(std::span<const Real> x) const = 0;
};

/**
 * @brief Build a profile.
 *
 * Profiles and their parameters (defaults in brackets; distances use the
 * nearest periodic image; L is the shortest box side, c the centre):
 * - `sine`: `wavenumbers` [1 per axis], `offset` [0]. \f$f = \text{offset} + \sin(2\pi \sum_a m_a \xi_a)\f$.
 * - `gaussian`: `center` [c], `width` [0.1 L]. \f$f = \exp(-r^2 / w^2)\f$.
 * - `cosine_bell`: `center` [c], `radius` [0.25 L]. \f$f = \tfrac12 (1 + \cos(\pi r / R))\f$ for \f$r < R\f$, else 0.
 * - `box`: `center` [c], `half_widths` [L/4 per axis]. 1 inside, 0 outside.
 *
 * @throws ConfigError for an unknown profile or unknown parameters.
 */
[[nodiscard]] std::unique_ptr<Profile> make_profile(const std::string& name, const Params& params, int dim,
                                                    std::span<const Real> lengths, std::span<const Real> origin);

/// @brief The increasing index sets of size @p k in \f$\{0, \dots, n-1\}\f$, in lexicographic order.
[[nodiscard]] std::vector<std::vector<int>> index_sets(int n, int k);

/// @brief The initial k-form \f$f(x) \sum_I c_I dx^I\f$ and its exact evolution.
class InitialCondition {
public:
    /// @brief The form with profile @p profile and coefficients @p components (one per index set).
    InitialCondition(std::unique_ptr<Profile> profile, std::vector<Real> components, int dim, int degree);

    /// @brief The components of \f$\alpha_0\f$ in the basis \f$dx^I\f$.
    [[nodiscard]] declib::FormFunction initial() const;

    /// @brief The components of the exact \f$\alpha(t)\f$, or nothing if the flow map of @p X is not known at @p t.
    [[nodiscard]] std::optional<declib::FormFunction> exact(const VelocityField& X, Real t) const;

    /// @brief The scalar profile.
    [[nodiscard]] const Profile& profile() const noexcept { return *profile_; }

private:
    std::shared_ptr<Profile> profile_;
    std::vector<Real> components_;
    int dim_;
    int degree_;
};

/// @brief Build an initial condition from its config.
/// @throws ConfigError for an unknown profile, unknown parameters or a wrong number of components.
[[nodiscard]] std::unique_ptr<InitialCondition> make_initial_condition(const InitialConditionConfig& config, int dim,
                                                                       int degree, std::span<const Real> lengths,
                                                                       std::span<const Real> origin);

} // namespace advectiondec
