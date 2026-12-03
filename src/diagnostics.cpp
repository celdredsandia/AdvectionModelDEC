#include "advectiondec/diagnostics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <declib/forms/form_space.hpp>
#include <petscvec.h>

#define ADV_PETSC(call) PetscCallAbort(PETSC_COMM_WORLD, (call))

namespace advectiondec {

namespace {

// R(sum_I dx^I) in @p space: every cell spans exactly one index set, so this
// is the cell's measure with the sign of its orientation.
declib::Form unit_cochain(const declib::FormSpace& space, int dim)
{
    const int k = space.type().degree;
    const std::size_t count = index_sets(dim, k).size();
    const auto kind = k == 1 && dim == 2 ? declib::FieldKind::OneForm : declib::FieldKind::Components;
    return space.from_function(
        [count](std::span<const Real>, std::span<declib::Scalar> v) {
            for (std::size_t I = 0; I < count; ++I) v[I] = 1;
        },
        kind);
}

// |sigma*| per cell. A dual cell is stored on the stratum of the primal cell
// it crosses, so the dual space has the same layout as the space.
declib::Form dual_measures(const Problem& p)
{
    const auto dual = p.space->dual_space();
    if (dual->global_size() != p.space->global_size() || dual->local_size() != p.space->local_size())
        throw std::logic_error("diagnostics: dual space layout differs from the space");
    declib::Form w = unit_cochain(*dual, p.dim);
    PetscCallAbort(PETSC_COMM_WORLD, VecAbs(w.global_vec()));
    return w; // in the dual space; same layout
}

declib::Form abs_of(const declib::Form& f)
{
    declib::Form g = f.copy();
    ADV_PETSC(VecAbs(g.global_vec()));
    return g;
}

declib::Form sign_of(const declib::Form& m, const declib::Form& absm)
{
    declib::Form s = m.copy();
    ADV_PETSC(VecPointwiseDivide(s.global_vec(), m.global_vec(), absm.global_vec()));
    return s;
}

Real dot(const declib::Form& a, const declib::Form& b)
{
    PetscScalar d;
    ADV_PETSC(VecDot(a.global_vec(), b.global_vec(), &d));
    return PetscRealPart(d);
}

} // namespace

Diagnostics::Diagnostics(const Problem& problem, const declib::Form& initial)
    : problem_(problem), measure_(unit_cochain(*problem.space, problem.dim)), abs_measure_(abs_of(measure_)),
      sign_(sign_of(measure_, abs_measure_)), dual_measure_(problem.space->zeros()), weight_(problem.space->zeros())
{
    {
        const declib::Form w = dual_measures(problem);
        ADV_PETSC(VecCopy(w.global_vec(), dual_measure_.global_vec()));
        ADV_PETSC(VecPointwiseDivide(weight_.global_vec(), dual_measure_.global_vec(), abs_measure_.global_vec()));
    }
    const int k = problem.config.form.degree;
    top_degree_ = k == problem.dim;
    bounded_ = k == 0 || top_degree_;
    if (bounded_) {
        const declib::Form d = density(initial);
        ADV_PETSC(VecMin(d.global_vec(), nullptr, &min0_));
        ADV_PETSC(VecMax(d.global_vec(), nullptr, &max0_));
    }
}

declib::Form Diagnostics::density(const declib::Form& u) const
{
    declib::Form d = u.copy();
    ADV_PETSC(VecPointwiseDivide(d.global_vec(), u.global_vec(), measure_.global_vec()));
    return d;
}

std::optional<declib::Form> Diagnostics::exact(Real t) const
{
    const auto omega = problem_.initial->exact(*problem_.velocity, t);
    if (!omega) return std::nullopt;
    return problem_.project(*omega);
}

DiagnosticsRow Diagnostics::compute(const declib::Form& u, int step, Real t, Real dt) const
{
    DiagnosticsRow r;
    r.step = step;
    r.time = t;
    r.dt = dt;
    const declib::Form du = density(u);
    {
        declib::Form wu = u.copy();
        ADV_PETSC(VecPointwiseMult(wu.global_vec(), u.global_vec(), weight_.global_vec()));
        r.l2_norm = std::sqrt(std::max<Real>(0, dot(u, wu)));
    }
    if (top_degree_) r.mass = dot(u, sign_);

    const auto ex = exact(t);
    if (ex) {
        declib::Form e = u.copy();
        e.axpy(-1, *ex);
        Real n1, ninf;
        declib::Form we = e.copy();
        ADV_PETSC(VecPointwiseMult(we.global_vec(), e.global_vec(), dual_measure_.global_vec()));
        ADV_PETSC(VecNorm(we.global_vec(), NORM_1, &n1));
        ADV_PETSC(VecPointwiseMult(we.global_vec(), e.global_vec(), weight_.global_vec()));
        declib::Form de = e.copy();
        ADV_PETSC(VecPointwiseDivide(de.global_vec(), e.global_vec(), abs_measure_.global_vec()));
        ADV_PETSC(VecNorm(de.global_vec(), NORM_INFINITY, &ninf));
        r.l1_error = n1;
        r.l2_error = std::sqrt(std::max<Real>(0, dot(e, we)));
        r.linf_error = ninf;
    }

    if (bounded_) {
        Real lo, hi;
        ADV_PETSC(VecMin(du.global_vec(), nullptr, &lo));
        ADV_PETSC(VecMax(du.global_vec(), nullptr, &hi));
        r.min = lo;
        r.max = hi;
        std::optional<std::pair<Real, Real>> ref;
        if (!top_degree_ || problem_.velocity->divergence_free()) {
            ref = std::pair{min0_, max0_};
        } else if (ex) {
            const declib::Form dex = density(*ex);
            Real a, b;
            ADV_PETSC(VecMin(dex.global_vec(), nullptr, &a));
            ADV_PETSC(VecMax(dex.global_vec(), nullptr, &b));
            ref = std::pair{a, b};
        }
        if (ref) {
            r.undershoot = std::max<Real>(0, ref->first - lo);
            r.overshoot = std::max<Real>(0, hi - ref->second);
        }
    }
    return r;
}

std::string Diagnostics::csv_header()
{
    return "step,time,dt,l1_error,l2_error,linf_error,l2_norm,mass,min,max,undershoot,overshoot";
}

std::string Diagnostics::csv_row(const DiagnosticsRow& r)
{
    std::ostringstream s;
    s << std::setprecision(16);
    auto opt = [&](const std::optional<Real>& v) {
        s << ',';
        if (v) s << *v;
    };
    s << r.step << ',' << r.time << ',' << r.dt;
    opt(r.l1_error);
    opt(r.l2_error);
    opt(r.linf_error);
    s << ',' << r.l2_norm;
    opt(r.mass);
    opt(r.min);
    opt(r.max);
    opt(r.undershoot);
    opt(r.overshoot);
    return s.str();
}

} // namespace advectiondec
