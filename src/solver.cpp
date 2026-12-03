#include "advectiondec/solver.hpp"

#include <cmath>
#include <memory>

#include "advectiondec/output.hpp"
#include "advectiondec/problem.hpp"
#include "advectiondec/stepper.hpp"

namespace advectiondec {

RunResult run(const Config& config, MPI_Comm comm, bool write_output)
{
    const Problem problem = make_problem(config, comm);
    const auto& tc = config.time;
    const Real T = tc.final_time;
    const Real dt_target = tc.dt > 0 ? tc.dt : problem.cfl_dt(0);
    const int steps = std::max(1, static_cast<int>(std::ceil(T / dt_target - 1e-12)));
    const Real dt = T / steps;

    auto stepper = make_stepper(tc.method);
    AdvectionRHS rhs(problem, 0);
    declib::Form u = problem.project(problem.initial->initial());
    const Diagnostics diag(problem, u);

    std::unique_ptr<RunWriter> out;
    if (write_output) out = std::make_unique<RunWriter>(problem);
    const auto& oc = config.output;
    int snapshot = 0;
    auto write_snapshot = [&](int step, Real t) {
        if (!out) return;
        std::optional<declib::Form> ex;
        if (oc.write_exact) ex = diag.exact(t);
        out->snapshot(snapshot++, step, t, u, ex ? &*ex : nullptr);
    };

    RunResult result;
    result.steps = steps;
    result.dt = dt;
    result.first = diag.compute(u, 0, 0, 0);
    if (out) out->diagnostics(result.first);
    write_snapshot(0, 0);
    for (int n = 1; n <= steps; ++n) {
        const Real t0 = (n - 1) * dt;
        stepper->step(rhs, u, t0, dt);
        const Real t = n == steps ? T : n * dt;
        const bool last = n == steps;
        if (last || n % oc.diagnostics_every == 0) {
            DiagnosticsRow row = diag.compute(u, n, t, dt);
            if (out) out->diagnostics(row);
            if (last) result.last = row;
        }
        if (last || (oc.snapshots_every > 0 && n % oc.snapshots_every == 0)) write_snapshot(n, t);
    }
    return result;
}

} // namespace advectiondec
