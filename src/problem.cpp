#include "advectiondec/problem.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace advectiondec {

namespace {

declib::Reconstruction reconstruction_of(const std::string& name)
{
    if (name == "centered") return declib::Reconstruction::Centered;
    if (name == "upwind") return declib::Reconstruction::Upwind;
    if (name == "weno3") return declib::Reconstruction::WENO3;
    return declib::Reconstruction::WENO5;
}

std::string label_of(unsigned axes)
{
    if (axes == 0) return "pt";
    std::string s;
    for (int a = 0; a < 3; ++a)
        if (axes >> a & 1u) s += "xyz"[a];
    return s;
}

declib::Bundle bundle_of(const FormConfig& f, int dim)
{
    if (f.bundle == "trivial") return f.rank == 1 ? declib::Bundle::scalar() : declib::Bundle::trivial(f.rank);
    if (f.bundle == "tangent") return declib::Bundle::tangent(dim);
    if (f.bundle == "cotangent")
        return declib::Bundle::cotangent(dim, f.fiber_orientation == "twisted" ? declib::Orientation::Twisted
                                                                               : declib::Orientation::Straight);
    return declib::Bundle::scalar();
}

template <int Dim>
void build_grid(Problem& p, MPI_Comm comm)
{
    const auto& m = p.config.mesh;
    typename declib::stag::Topology<Dim>::Options to;
    for (int a = 0; a < Dim; ++a) {
        to.cells[a] = m.cells[a];
        to.boundary[a] = m.boundary[a] == "open" ? declib::stag::Boundary::Ghosted : declib::stag::Boundary::Periodic;
    }
    // On open grids the exterior values of d alpha need one ghost layer more than the scheme reads, and
    // dual-hosted forms three (their boundary closure extrapolates from three cells beyond the boundary).
    to.stencil_width = std::max(1, p.scheme->stencil_width()) + (m.open() ? 1 : 0);
    // The fourth-order face density reads two cells on either side of a face.
    if (p.config.velocity.density.profile != "none" && p.config.discretization.density_order == 4)
        to.stencil_width = std::max(to.stencil_width, 2);
    const bool dual_hosted = (p.config.form.orientation == "twisted") != (m.mapping == "twisted_on_primal");
    if (m.open() && dual_hosted) to.stencil_width = std::max(to.stencil_width, 3);
    auto topo = declib::stag::Topology<Dim>::create(comm, to);
    typename declib::stag::RectilinearGeometry<Dim>::Options go;
    for (int a = 0; a < Dim; ++a) {
        go.lengths[a] = m.lengths[a];
        go.origin[a] = m.origin[a];
    }
    auto geom = declib::stag::RectilinearGeometry<Dim>::create(topo, go);
    const auto mapping = m.mapping == "twisted_on_primal" ? declib::GridMapping::twisted_on_primal()
                                                          : declib::GridMapping::straight_on_primal();
    p.manifold = declib::DiscreteManifold::create(topo, geom, mapping);
    const auto o = p.config.form.orientation == "twisted" ? declib::Orientation::Twisted : declib::Orientation::Straight;
    p.space = p.manifold->space(declib::FormType{p.config.form.degree, o, bundle_of(p.config.form, Dim)});
    for (const auto& s : topo->strata(p.space->cells())) p.strata.push_back({s.location, s.axes, label_of(s.axes)});
    for (int a = 0; a < Dim; ++a) p.spacing.push_back(geom->spacing(a));
}

// Components are read as dx-coefficients, except 1-forms in 2D, which need a reading.
declib::FieldKind components_kind(int degree, int dim)
{
    return degree == 1 && dim == 2 ? declib::FieldKind::OneForm : declib::FieldKind::Components;
}

} // namespace

Problem make_problem(const Config& config, MPI_Comm comm)
{
    Problem p;
    p.config = config;
    p.dim = config.mesh.dim;
    declib::ExtrusionScheme::Options so;
    so.reconstruction = reconstruction_of(config.discretization.reconstruction);
    so.weno_epsilon = config.discretization.weno_epsilon;
    so.velocity_order = config.discretization.velocity_order;
    so.upwind_switch = config.discretization.upwind_switch == "tanh"        ? declib::UpwindSwitch::Tanh
                       : config.discretization.upwind_switch == "algebraic" ? declib::UpwindSwitch::Algebraic
                                                                            : declib::UpwindSwitch::Sign;
    so.switch_width = config.discretization.switch_width;
    p.scheme = declib::ExtrusionScheme::create(so);
    switch (p.dim) {
    case 1: build_grid<1>(p, comm); break;
    case 2: build_grid<2>(p, comm); break;
    default: build_grid<3>(p, comm); break;
    }
    const int n = p.dim;
    if (config.velocity.representation == "flux") {
        p.velocity_space = p.manifold->space(n - 1, declib::Orientation::Twisted);
        p.velocity_kind = declib::FieldKind::NMinusOneForm;
    } else {
        p.velocity_space = p.manifold->space(declib::FormType{0, declib::Orientation::Straight, declib::Bundle::tangent(n)});
        p.velocity_kind = declib::FieldKind::Components;
    }
    p.velocity = make_velocity(config.velocity, n, config.mesh.lengths, config.mesh.origin);
    p.initial = make_initial_condition(config.initial_condition, config.form, n, config.mesh.lengths,
                                       config.mesh.origin);
    p.rank = p.space->type().bundle.rank();
    if (config.velocity.density.profile == "advected") {
        p.density_space = p.space;
    } else if (config.velocity.density.profile != "none") {
        p.density = make_profile(config.velocity.density.profile, config.velocity.density.params, n,
                                 config.mesh.lengths, config.mesh.origin, "velocity.density");
        p.density_space = p.manifold->space(n, declib::Orientation::Twisted);
    }
    return p;
}

declib::Form Problem::project(const declib::FormFunction& omega) const
{
    return space->from_function(omega, components_kind(config.form.degree, dim), declib::Quadrature{6});
}

declib::Form Problem::velocity_form(Real t) const
{
    const VelocityField* X = velocity.get();
    const Profile* rho = density.get();
    const int n = dim;
    // With an advected density the mass flux carries the exact density at t.
    std::optional<declib::FormFunction> rho_t;
    if (advected_density()) {
        rho_t = initial->exact(*velocity, t);
        if (!rho_t) throw std::runtime_error("velocity.density: the exact solution is not known at t = " + std::to_string(t));
    }
    const declib::FormFunction* re = rho_t ? &*rho_t : nullptr;
    // u, or rho u with a density (the mass flux).
    auto u = [X, rho, re, t, n](std::span<const Real> x, std::span<declib::Scalar> v) {
        Real w[3];
        X->velocity(x, t, std::span<Real>(w, n));
        Real r = rho ? (*rho)(x) : Real(1);
        if (re) {
            declib::Scalar d = 0;
            (*re)(x, std::span<declib::Scalar>(&d, 1));
            r = d;
        }
        for (int a = 0; a < n; ++a) v[a] = r * w[a];
    };
    declib::Form f = velocity_space->from_vector_field(u, velocity_kind, declib::Quadrature{6});
    if (open()) f.set_exterior_values(u, velocity_kind, declib::Quadrature{6});
    return f;
}

declib::Form Problem::density_form() const
{
    if (!density) throw std::logic_error("Problem::density_form: no velocity.density configured");
    const Profile* rho = density.get();
    auto f = [rho](std::span<const Real> x, std::span<declib::Scalar> v) { v[0] = (*rho)(x); };
    declib::Form r = density_space->from_function(f, declib::Quadrature{6});
    if (open()) r.set_exterior_values(f, declib::Quadrature{6});
    return r;
}

void Problem::set_inflow(declib::Form& u, Real t) const
{
    if (config.inflow.data == "zero") {
        // Dual-hosted forms close their cut boundary cells with the inflow
        // data, so they need zero data rather than none.
        if (space->cells().complex == declib::Complex::Dual)
            u.set_exterior_values([](std::span<const Real>, std::span<declib::Scalar> v) {
                for (auto& x : v) x = 0;
            });
        else
            u.clear_exterior_values();
        return;
    }
    const auto omega = initial->exact(*velocity, t);
    if (!omega) throw std::runtime_error("inflow data: the exact solution is not known at t = " + std::to_string(t));
    u.set_exterior_values(*omega, components_kind(config.form.degree, dim), declib::Quadrature{6});
}

Real Problem::cfl_dt(Real t) const
{
    const Real h = *std::min_element(spacing.begin(), spacing.end());
    const Real s = velocity->max_speed(t);
    if (!(s > 0)) return std::numeric_limits<Real>::infinity();
    return config.time.cfl * h / s;
}

AdvectionRHS::AdvectionRHS(const Problem& problem, Real t0)
    : problem_(problem), X_(problem.velocity_form(t0)), t_X_(t0), w_(problem.space), wj_(problem.space)
{
    if (problem.config.discretization.lie_form == "skew") {
        S_ = declib::SkewLieDerivative::create(X_, problem.space, problem.scheme,
                                               problem.config.inflow.skew == "strong" ? declib::SkewInflow::Strong
                                                                                       : declib::SkewInflow::Sat);
    } else {
        declib::LieOptions o;
        if (problem.config.discretization.fiber_term == "adjoint") o.fiber = declib::LieFiber::Adjoint;
        if (problem.density) {
            rho_.emplace(problem.density_form());
            o.density = &*rho_;
        }
        o.advected_density = problem.advected_density();
        o.density_order = problem.config.discretization.density_order;
        L_ = declib::LieDerivative::create(X_, problem.space, problem.scheme, o);
    }
}

void AdvectionRHS::set_time(Real t)
{
    if (problem_.velocity_steady() || t == t_X_) return;
    const declib::Form Xt = problem_.velocity_form(t);
    PetscCallAbort(PETSC_COMM_WORLD, VecCopy(Xt.global_vec(), X_.global_vec()));
    X_.set_exterior_values(Xt);
    t_X_ = t;
}

const declib::Form& AdvectionRHS::with_inflow(const declib::Form& u, Real t, declib::Form& w, Real& tw)
{
    if (!problem_.open()) return u;
    PetscCallAbort(PETSC_COMM_WORLD, VecCopy(u.global_vec(), w.global_vec()));
    if (tw != t || !w.has_exterior_values()) {
        problem_.set_inflow(w, t);
        tw = t;
    }
    return w;
}

void AdvectionRHS::evaluate(const declib::Form& u, Real t, declib::Form& f)
{
    set_time(t);
    if (S_)
        S_->apply(with_inflow(u, t, w_, t_w_), f);
    else
        L_->apply(with_inflow(u, t, w_, t_w_), f);
    f.scale(-1);
}

declib::OpPtr AdvectionRHS::jacobian(const declib::Form& u, Real t)
{
    set_time(t);
    return -1.0 * (S_ ? S_->linear() : L_->jacobian(with_inflow(u, t, wj_, t_wj_)));
}

bool AdvectionRHS::linear() const
{
    // An advected density makes L nonlinear in the form for every scheme.
    if (problem_.advected_density()) return false;
    return S_ != nullptr || problem_.scheme->is_linear_in_form();
}

bool AdvectionRHS::has_exact_jacobian() const
{
    return linear() || L_->has_exact_jacobian();
}

void AdvectionRHS::constrain(declib::Form& u, Real t)
{
    if (!S_ || !S_->bounded() || S_->inflow() != declib::SkewInflow::Strong) return;
    problem_.set_inflow(u, t);
    S_->impose_inflow(u);
}

std::optional<Real> AdvectionRHS::boundary_flux(const declib::Form& u, Real t)
{
    if (!S_ || !S_->bounded()) return std::nullopt;
    return S_->boundary_energy_rate(with_inflow(u, t, w_, t_w_));
}

bool AdvectionRHS::autonomous() const
{
    // Inflow data from the exact solution change with time.
    return problem_.velocity_steady() && !(problem_.open() && problem_.config.inflow.data == "exact");
}

} // namespace advectiondec
