/**
 * @file config.hpp
 * @brief The run configuration and its YAML reader.
 *
 * One Config describes one simulation. The Python workflow tools own the
 * schema and validate configs before a run; this reader mirrors that schema
 * and rejects unknown keys, so the two cannot drift silently.
 */
#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <petscsys.h>

#include <declib/core/types.hpp>

namespace advectiondec {

using declib::Real;

/// @brief Named numeric parameters of a velocity field or initial condition; scalars are lists of length 1.
using Params = std::map<std::string, std::vector<Real>>;

/// @brief A config that cannot be read or does not validate.
class ConfigError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// @brief The grid: a box \f$[o, o + L]\f$ with uniform cells, periodic or open per axis.
struct MeshConfig {
    int dim = 1;                                  ///< Dimension, 1 to 3.
    std::vector<PetscInt> cells;                  ///< Cells per axis (one entry per axis).
    std::vector<Real> lengths;                    ///< Domain extent per axis; default 1.
    std::vector<Real> origin;                     ///< Low corner; default 0.
    /// `periodic` or `open` per axis (default periodic). On an open axis the form enters
    /// with the inflow data (see InflowConfig) and leaves freely.
    std::vector<std::string> boundary;
    /// `straight_on_primal` or `twisted_on_primal`. Defaults to straight_on_primal, except
    /// twisted forms on open grids, which need twisted_on_primal (open grids need the form
    /// hosted on the primal complex).
    std::string mapping;

    /// True if some axis is open.
    [[nodiscard]] bool open() const;
};

/// @brief Data entering an open grid where the flow comes in.
struct InflowConfig {
    /// `exact` (the exact solution outside the box, at the time of each stage; needs a
    /// velocity field whose flow map is known at all times) or `zero`.
    std::string data = "exact";
    /// How the skew form (`discretization.lie_form: skew`) takes the data: `sat` (a penalty
    /// toward the data, energy-stable) or `strong` (the inflow unknowns are set to the data).
    std::string skew = "sat";
};

/// @brief The advected form: a k-form, scalar or valued in a vector bundle.
struct FormConfig {
    int degree = 0;                       ///< k, from 0 to dim.
    std::string orientation = "straight"; ///< `straight` or `twisted`.
    /// `scalar`, `trivial` (R^rank-valued, advected componentwise), `tangent` (vector-valued) or
    /// `cotangent` (covector-valued). Fibers use the global Cartesian frame.
    std::string bundle = "scalar";
    /// Fiber rank: required for `trivial`; 1 for `scalar` and dim for `tangent` and `cotangent`,
    /// which is what the validated config holds.
    int rank = 0;
    /// Orientation of the fiber elements: `twisted` only for `cotangent`.
    std::string fiber_orientation = "straight";
};

/**
 * @brief A density \f$\rho\f$ that weights the velocity: the run advects by \f$F / \bar\rho\f$, with
 *        \f$F\f$ the de Rham flux of \f$\rho u\f$ and \f$\bar\rho\f$ the face average of \f$\rho\f$
 *        (declib::DensityWeightedVelocity, of order `discretization.density_order`).
 *
 * \f$\rho\f$ is a prescribed profile, or with `advected` the advected form itself (a twisted scalar
 * n-form; declib::LieOptions::advected_density), with \f$F = \rho_{exact}(t)\, u\f$ from the exact
 * solution, so that the exact solution still solves the self-consistent equation.
 */
struct DensityConfig {
    /// `none` (no weighting), a profile name (see make_profile()), or `advected`.
    std::string profile = "none";
    Params params; ///< Profile parameters (none for `advected`).
};

/// @brief The advecting velocity field.
struct VelocityConfig {
    std::string field = "constant";      ///< Name in the velocity registry, see make_velocity().
    std::string representation = "flux"; ///< `flux` (twisted (n-1)-form) or `vector` (straight tangent 0-form).
    Params params;                       ///< Field parameters.
    /// Density weighting; needs the `flux` representation and `discretization.lie_form: cartan`.
    DensityConfig density;
};

/// @brief One fiber component of a bundle-valued initial condition: \f$f(x) \sum_I c_I\, dx^I\f$.
struct FiberComponentConfig {
    std::string profile;          ///< Name of the scalar profile f, see make_profile().
    Params params;                ///< Profile parameters.
    std::vector<Real> components; ///< Coefficients \f$c_I\f$, one per basis k-form; empty means all 1.
};

/**
 * @brief The initial k-form \f$\alpha_0 = f(x) \sum_I c_I\, dx^I\f$.
 *
 * For a bundle of rank r, every fiber component is this form unless `fiber`
 * lists r entries; each entry takes the keys it leaves out from here (but not
 * `params` when it names a different profile), and the validated config holds
 * every entry in full.
 */
struct InitialConditionConfig {
    std::string profile = "sine";            ///< Name of the scalar profile f, see make_profile().
    Params params;                           ///< Profile parameters.
    std::vector<Real> components;            ///< Coefficients \f$c_I\f$, one per basis k-form; default all 1.
    std::vector<FiberComponentConfig> fiber; ///< Per fiber component, for bundles; empty means all the same.
};

/// @brief The interior product scheme.
struct DiscretizationConfig {
    std::string reconstruction = "weno5"; ///< `centered`, `upwind`, `weno3` or `weno5`.
    Real weno_epsilon = 1;                ///< WENO epsilon coefficient.
    int velocity_order = 2;               ///< Velocity interpolation order: 2, 4 or 6.
    /// `cartan` (L_X = d i_X + i_X d, any reconstruction) or `skew` (the energy-conserving split form
    /// of the centered L_X, see AdvectionRHS; needs a steady, divergence-free velocity).
    std::string lie_form = "cartan";
    /// How upwind and WENO reconstructions pick the side: `sign` (the upwind side), or a smooth blend of
    /// both sides, `tanh` or `algebraic` (declib::UpwindSwitch). Ignored by `centered`.
    std::string upwind_switch = "sign";
    /// Velocity scale \f$\delta\f$ of a smooth switch, in the units of the velocity; must be positive for
    /// `tanh` and `algebraic`.
    Real switch_width = 0;
    /// Fiber term of tangent and cotangent bundles: `gradient` (the velocity gradient at cell centers) or
    /// `adjoint` (the adjoint of the transport term, declib::LieFiber::Adjoint: L_u does no work on u). `adjoint`
    /// needs covector-valued twisted top-degree forms with straight fibers, the `vector` representation and a
    /// grid that is periodic or, open, hosts the form on the primal complex (`twisted_on_primal`), with
    /// `velocity_order: 2`.
    std::string fiber_term = "gradient";
    /// Order of the face density of `velocity.density`, 2 (the centered average of the two cells, for which
    /// centered transport of \f$\rho\f$ gives \f$dF\f$ exactly) or 4 (fourth-order face averages of \f$\rho\f$
    /// and \f$u\f$; on open grids it needs the density on the primal complex).
    int density_order = 2;
};

/// @brief Time integration.
struct TimeConfig {
    std::string method = "ssprk33"; ///< Name in the stepper registry, see make_stepper().
    Real cfl = 0.5;                 ///< CFL number; used when dt is not set.
    /// Multiply the CFL step by the method's SSP coefficient C when C > 0, so that `cfl` is the
    /// CFL number per unit of C (the forward Euler limit is the same for every SSP method).
    bool scale_cfl_by_ssp = true;
    Real dt = 0;                    ///< Fixed step; 0 means derive it from cfl.
    Real final_time = 1;            ///< End time; rounded to a whole number of steps.
};

/// @brief What a run writes.
struct OutputConfig {
    std::string directory = "output"; ///< Run directory.
    int diagnostics_every = 1;        ///< Steps between diagnostics rows (the last step is always written).
    int snapshots_every = 0;          ///< Steps between snapshots; 0 writes only the first and last.
    bool write_exact = true;          ///< Also write the exact solution in snapshots, when it is known.
};

/// @brief How a run is launched; recorded with the run.
struct RunOptions {
    /// MPI ranks the batch runner (`advect-runs run`) launches the run on. The `advect` executable
    /// itself runs on however many ranks it is started with.
    int ranks = 1;
    /// PETSc options for this run, without the leading `-` (for example `time_snes_mf_operator: "0"`
    /// or `time_ksp_type: gmres`). run() sets each one that the command line did not set, and clears
    /// it again when the run ends; values are kept as written.
    std::map<std::string, std::string> petsc_options;
};

/// @brief A complete run configuration.
struct Config {
    std::string name = "run"; ///< Run name.
    MeshConfig mesh;
    InflowConfig inflow;
    FormConfig form;
    VelocityConfig velocity;
    InitialConditionConfig initial_condition;
    DiscretizationConfig discretization;
    TimeConfig time;
    OutputConfig output;
    RunOptions run;
};

/// @brief Read and validate a config from a YAML file.
/// @throws ConfigError on unknown keys, missing or invalid values.
[[nodiscard]] Config load_config(const std::string& path);

/// @brief Read and validate a config from YAML text.
/// @throws ConfigError on unknown keys, missing or invalid values.
[[nodiscard]] Config parse_config(const std::string& yaml);

/// @brief The config with every default filled in, as YAML; parse_config() reads it back unchanged.
[[nodiscard]] std::string to_yaml(const Config& config);

} // namespace advectiondec
