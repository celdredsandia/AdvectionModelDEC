#include "advectiondec/diagnostics.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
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
    const std::size_t count = index_sets(dim, k).size() * space.type().bundle.rank();
    const auto kind = k == 1 && dim == 2 ? declib::FieldKind::OneForm : declib::FieldKind::Components;
    return space.from_function(
        [count](std::span<const Real>, std::span<declib::Scalar> v) {
            for (std::size_t I = 0; I < count; ++I) v[I] = 1;
        },
        kind);
}

// Per fiber component c: sum (op = 0), or max (op = 1) over the owned entries i = c mod r.
std::vector<Real> by_component(const declib::Form& f, int r, int op)
{
    std::vector<Real> out(r, op == 1 ? -std::numeric_limits<Real>::infinity() : Real(0));
    const PetscScalar* a;
    PetscInt n;
    ADV_PETSC(VecGetLocalSize(f.global_vec(), &n));
    ADV_PETSC(VecGetArrayRead(f.global_vec(), &a));
    for (PetscInt i = 0; i < n; ++i) {
        const Real v = PetscRealPart(a[i]);
        Real& o = out[i % r];
        o = op == 1 ? std::max(o, v) : o + v;
    }
    ADV_PETSC(VecRestoreArrayRead(f.global_vec(), &a));
    MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(f.global_vec()));
    MPI_Allreduce(MPI_IN_PLACE, out.data(), r, MPIU_REAL, op == 1 ? MPI_MAX : MPI_SUM, comm);
    return out;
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
    // Each component of a trivial bundle is advected like a scalar, so it keeps its own bounds;
    // the fiber transform of the tangent and cotangent bundles mixes components.
    const auto kind = problem.space->type().bundle.kind();
    bounded_ = (k == 0 || top_degree_) && (kind == declib::BundleKind::Scalar || kind == declib::BundleKind::Trivial);
    if (bounded_) {
        const declib::Form d = density(initial);
        min0_ = component_min(d);
        max0_ = component_max(d);
    }
}

std::vector<Real> Diagnostics::component_max(const declib::Form& f) const { return by_component(f, problem_.rank, 1); }

std::vector<Real> Diagnostics::component_min(const declib::Form& f) const
{
    declib::Form g = f.copy();
    g.scale(-1);
    auto m = by_component(g, problem_.rank, 1);
    for (auto& v : m) v = -v;
    return m;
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
        if (problem_.rank > 1) {
            declib::Form t = e.copy();
            ADV_PETSC(VecPointwiseMult(t.global_vec(), e.global_vec(), dual_measure_.global_vec()));
            ADV_PETSC(VecAbs(t.global_vec()));
            r.fiber_l1_error = by_component(t, problem_.rank, 0);
            ADV_PETSC(VecPointwiseMult(t.global_vec(), e.global_vec(), we.global_vec()));
            r.fiber_l2_error = by_component(t, problem_.rank, 0);
            for (auto& v : r.fiber_l2_error) v = std::sqrt(std::max<Real>(0, v));
            ADV_PETSC(VecAbs(de.global_vec()));
            r.fiber_linf_error = by_component(de, problem_.rank, 1);
        }
    }

    if (bounded_) {
        // Per fiber component; the row holds the extremes and the worst violation over components.
        const auto lo = component_min(du), hi = component_max(du);
        r.min = *std::min_element(lo.begin(), lo.end());
        r.max = *std::max_element(hi.begin(), hi.end());
        std::optional<std::pair<std::vector<Real>, std::vector<Real>>> ref;
        if (!top_degree_ || problem_.velocity->divergence_free()) {
            ref = std::pair{min0_, max0_};
        } else if (ex) {
            const declib::Form dex = density(*ex);
            ref = std::pair{component_min(dex), component_max(dex)};
        }
        if (ref) {
            Real under = 0, over = 0;
            for (int c = 0; c < problem_.rank; ++c) {
                under = std::max(under, ref->first[c] - lo[c]);
                over = std::max(over, hi[c] - ref->second[c]);
            }
            r.undershoot = under;
            r.overshoot = over;
        }
    }
    return r;
}

} // namespace advectiondec
