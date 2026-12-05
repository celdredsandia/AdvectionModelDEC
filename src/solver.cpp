#include "advectiondec/solver.hpp"

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "advectiondec/output.hpp"
#include "advectiondec/problem.hpp"
#include "advectiondec/stepper.hpp"

namespace advectiondec {

namespace {

/// Sets the config's PETSc options that are not already set (the command line wins) and clears them again.
class ScopedPetscOptions {
public:
    explicit ScopedPetscOptions(const std::map<std::string, std::string>& options)
    {
        for (const auto& [key, value] : options) {
            const std::string name = "-" + key;
            PetscBool set = PETSC_FALSE;
            PetscCallAbort(PETSC_COMM_SELF, PetscOptionsHasName(nullptr, nullptr, name.c_str(), &set));
            if (set) continue;
            PetscCallAbort(PETSC_COMM_SELF, PetscOptionsSetValue(nullptr, name.c_str(), value.c_str()));
            names_.push_back(name);
        }
    }
    ~ScopedPetscOptions()
    {
        for (const auto& name : names_) PetscOptionsClearValue(nullptr, name.c_str());
    }
    ScopedPetscOptions(const ScopedPetscOptions&) = delete;
    ScopedPetscOptions& operator=(const ScopedPetscOptions&) = delete;

private:
    std::vector<std::string> names_;
};

} // namespace

RunResult run(const Config& config, MPI_Comm comm, bool write_output)
{
    const ScopedPetscOptions options(config.run.petsc_options);
    const double start = MPI_Wtime();
    const Problem problem = make_problem(config, comm);
    const auto& tc = config.time;
    const Real T = tc.final_time;
    auto stepper = make_stepper(tc.method);
    const Real C = stepper->ssp_coefficient();
    const Real dt_target = tc.dt > 0 ? tc.dt : problem.cfl_dt(0) * (tc.scale_cfl_by_ssp && C > 0 ? C : 1);
    const int steps = std::max(1, static_cast<int>(std::ceil(T / dt_target - 1e-12)));
    const Real dt = T / steps;

    AdvectionRHS rhs(problem, 0);
    declib::Form u = problem.project(problem.initial->initial());
    const Diagnostics diag(problem, u);

    std::unique_ptr<RunWriter> out;
    if (write_output) out = std::make_unique<RunWriter>(problem);
    const auto& oc = config.output;
    auto write_snapshot = [&](Real t) {
        if (!out) return;
        std::optional<declib::Form> ex;
        if (oc.write_exact) ex = diag.exact(t);
        out->snapshot(t, u, ex ? &*ex : nullptr);
    };

    RunResult result;
    result.steps = steps;
    result.dt = dt;
    result.first = diag.compute(u, 0, 0, 0);
    result.first.boundary_flux = rhs.boundary_flux(u, 0);
    if (out) out->diagnostics(result.first);
    write_snapshot(0);
    for (int n = 1; n <= steps; ++n) {
        const Real t0 = (n - 1) * dt;
        stepper->step(rhs, u, t0, dt);
        const Real t = n == steps ? T : n * dt;
        const bool last = n == steps;
        if (last || n % oc.diagnostics_every == 0) {
            DiagnosticsRow row = diag.compute(u, n, t, dt);
            row.boundary_flux = rhs.boundary_flux(u, t);
            if (out) out->diagnostics(row);
            if (last) result.last = row;
        }
        if (last || (oc.snapshots_every > 0 && n % oc.snapshots_every == 0)) write_snapshot(t);
    }
    if (const auto* dirk = dynamic_cast<const DiagonallyImplicitRK*>(stepper.get())) {
        result.nonlinear_iterations = dirk->nonlinear_iterations();
        result.linear_iterations = dirk->linear_iterations();
    }
    MPI_Barrier(comm); // every rank has finished stepping
    Real wall_time = MPI_Wtime() - start;
    MPI_Bcast(&wall_time, 1, MPIU_REAL, 0, comm);
    result.wall_time = wall_time;
    if (out) out->finish(result);
    return result;
}

} // namespace advectiondec
