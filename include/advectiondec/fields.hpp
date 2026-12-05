/**
 * @file fields.hpp
 * @brief Analytic velocity fields, initial conditions and exact solutions.
 *
 * The exact solution of \f$\partial_t \alpha + L_X \alpha = 0\f$ is the
 * pushforward of the initial form by the flow \f$\phi_t\f$ of \f$X\f$:
 * \f$\alpha(t) = \psi_t^* \alpha_0\f$ with \f$\psi_t = \phi_t^{-1}\f$. In
 * components, with \f$y = \psi_t(x)\f$,
 * \f$\alpha(t)_I(x) = \sum_J \alpha_{0,J}(y)\, \det(\partial y_J / \partial x_I)\f$,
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

/// @brief A velocity field \f$X(x, t)\f$ on the box, with its inverse flow map where it is known.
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

    /// @brief True if inverse_flow() succeeds at every time, so the exact solution can serve as inflow data.
    [[nodiscard]] virtual bool flow_known_at_all_times() const { return true; }
};

/**
 * @brief Build a velocity field from its config.
 *
 * Fields and their parameters (defaults in brackets; c is the box centre):
 * - `constant`: `velocity` [1 per axis]. \f$X = u\f$.
 * - `solid_body` (2D, 3D): `omega` [\f$2\pi\f$], `center` [c], `axis` (3D) [0, 0, 1].
 *   Rotation at angular velocity \f$\omega\f$ about the centre (and axis).
 *   Not periodic: keep the solution inside the inscribed ball.
 * - `vortex` (2D, 3D): `omega` [\f$2\pi\f$], `center` [c], `axis` (3D) [0, 0, 1],
 *   `inner_radius` [0.2 L], `outer_radius` [0.45 L] (L the shortest side; at most L/2).
 *   Rotation about the centre (and axis) at the angular velocity
 *   \f$\omega S(r)\f$, with r the distance to the centre and S a smooth
 *   (\f$C^\infty\f$) step from 1 inside the inner radius to 0 outside the
 *   outer one: rigid (affine) inside, compactly supported, so periodic and
 *   smooth everywhere. Points keep their distance to the centre, so the flow
 *   map is a rotation by a local angle.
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
                                                    std::span<const Real> lengths, std::span<const Real> origin,
                                                    const std::string& where = "initial_condition");

/// @brief The increasing index sets of size @p k in \f$\{0, \dots, n-1\}\f$, in lexicographic order.
[[nodiscard]] std::vector<std::vector<int>> index_sets(int n, int k);

/// @brief How the flow acts on fiber values.
enum class FiberTransform {
    Identity,  ///< Scalar and trivial bundles: each component is advected on its own.
    Tangent,   ///< Vectors are pushed forward: \f$v \mapsto D\phi_t\, v\f$.
    Cotangent, ///< Covectors are pushed forward: \f$\omega \mapsto \omega \circ D\psi_t\f$.
};

/// @brief One fiber component of an InitialCondition: a profile and its coefficients.
struct FiberPart {
    std::shared_ptr<Profile> profile; ///< Scalar profile \f$f_c\f$.
    std::vector<Real> components;     ///< Coefficients, one per index set; empty means all 1.
};

/**
 * @brief The initial k-form and its exact evolution, scalar or bundle-valued.
 *
 * Fiber component c is \f$f_c(x) \sum_I c_{c,I}\, dx^I\f$. The exact
 * solution pulls each component back by \f$\psi_t\f$ as a scalar form, then
 * applies the fiber transform at \f$x\f$: the identity for scalar and
 * trivial bundles, \f$J^{-1}\f$ for the tangent bundle and \f$J^T\f$ for the
 * cotangent bundle, with \f$J = D\psi_t(x)\f$ (times \f$\operatorname{sign}\det J\f$
 * for twisted fibers). Values are ordered as in declib::FormFunction:
 * basis k-form I, fiber component c at index \f$I r + c\f$.
 */
class InitialCondition {
public:
    /// @brief One fiber component (see FiberPart).
    using Part = FiberPart;

    /// @brief A scalar form with profile @p profile and coefficients @p components (one per index set).
    InitialCondition(std::unique_ptr<Profile> profile, std::vector<Real> components, int dim, int degree);

    /// @brief A form with one fiber component per entry of @p parts.
    InitialCondition(std::vector<Part> parts, FiberTransform transform, bool twisted_fiber, int dim, int degree);

    /// @brief The components of \f$\alpha_0\f$ in the basis \f$dx^I\f$.
    [[nodiscard]] declib::FormFunction initial() const;

    /// @brief The components of the exact \f$\alpha(t)\f$, or nothing if the flow map of @p X is not known at @p t.
    [[nodiscard]] std::optional<declib::FormFunction> exact(const VelocityField& X, Real t) const;

    /// @brief The scalar profile of the first fiber component.
    [[nodiscard]] const Profile& profile() const noexcept { return *parts_.front().profile; }

    /// @brief Number of fiber components.
    [[nodiscard]] int rank() const noexcept { return static_cast<int>(parts_.size()); }

private:
    std::vector<Part> parts_;
    FiberTransform transform_ = FiberTransform::Identity;
    bool twisted_fiber_ = false;
    int dim_;
    int degree_;
};

/// @brief Build a scalar initial condition from its config (its `fiber` entries are ignored).
/// @throws ConfigError for an unknown profile, unknown parameters or a wrong number of components.
[[nodiscard]] std::unique_ptr<InitialCondition> make_initial_condition(const InitialConditionConfig& config, int dim,
                                                                       int degree, std::span<const Real> lengths,
                                                                       std::span<const Real> origin);

/// @brief Build the initial condition of a form of type @p form (scalar or bundle-valued) from its config.
/// @throws ConfigError for an unknown profile, unknown parameters or a wrong number of components.
[[nodiscard]] std::unique_ptr<InitialCondition> make_initial_condition(const InitialConditionConfig& config,
                                                                       const FormConfig& form, int dim,
                                                                       std::span<const Real> lengths,
                                                                       std::span<const Real> origin);

} // namespace advectiondec
