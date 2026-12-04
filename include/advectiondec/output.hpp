/**
 * @file output.hpp
 * @brief Run directory output through DecLib's CheckpointFile.
 *
 * A run directory holds:
 * - `config.yaml`: the config with every default filled in;
 * - `run.h5`: a declib::CheckpointFile (see `declib/io/checkpoint.hpp` for
 *   its layout) with
 *   - the mesh `mesh`;
 *   - the time series `solution` (every snapshot), `exact` (the snapshots
 *     at which the exact solution is known, if `output.write_exact`) and
 *     `velocity` (the velocity form: saved once for a steady field, at every
 *     snapshot otherwise);
 *   - the group `/diagnostics` with one dataset per DiagnosticsRow column
 *     (`step`, `time`, `dt`, `l1_error`, `l2_error`, `linf_error`,
 *     `l2_norm`, `mass`, `min`, `max`, `undershoot`, `overshoot`; for a
 *     bundle of rank r > 1 also `l1_error_fiber<c>`, `l2_error_fiber<c>` and
 *     `linf_error_fiber<c>` for c = 0..r-1), each of
 *     shape (rows, 1), with NaN where a value is unknown, and, once the run
 *     has finished, the attributes `complete` (1), `steps`, `ranks`,
 *     `wall_time` (seconds from the start of the run to its last step),
 *     `nonlinear_iterations` and `linear_iterations` (of the implicit
 *     stage solves; 0 for explicit methods);
 * - `run.xdmf` (2D and 3D): an XDMF description of `run.h5` for ParaView
 *   and VisIt, showing 0-forms and n-forms.
 *
 * The files do not depend on the number of MPI ranks.
 */
#pragma once

#include <memory>
#include <string>

#include <declib/forms/form.hpp>
#include <declib/io/checkpoint.hpp>

#include "advectiondec/diagnostics.hpp"
#include "advectiondec/problem.hpp"
#include "advectiondec/solver.hpp"

namespace advectiondec {

/// @brief Names of the diagnostics datasets, in DiagnosticsRow order.
[[nodiscard]] const std::vector<std::string>& diagnostics_columns();

/// @brief Writes one run directory. Collective on the problem's communicator.
class RunWriter {
public:
    /// @brief Create the run directory, write `config.yaml`, and save the mesh (and a steady velocity) to `run.h5`.
    explicit RunWriter(const Problem& problem);
    ~RunWriter();
    RunWriter(const RunWriter&) = delete;
    RunWriter& operator=(const RunWriter&) = delete;

    /// @brief Append a diagnostics row.
    void diagnostics(const DiagnosticsRow& row);

    /// @brief Append @p u (and @p exact, if given) at time @p t; and the velocity at @p t if it is time-dependent.
    void snapshot(Real t, const declib::Form& u, const declib::Form* exact);

    /// @brief Mark the run complete, write `run.xdmf` and close `run.h5`.
    ///
    /// The attributes of `/diagnostics` `steps`, `ranks` (MPI ranks), `wall_time`,
    /// `nonlinear_iterations`, `linear_iterations` (from @p result) and, last, `complete` (1) are
    /// written here, so a file without `complete` is from a run that did not finish.
    void finish(const RunResult& result);

private:
    const Problem& problem_;
    MPI_Comm comm_;
    int rank_ = 0;
    std::string dir_;
    std::shared_ptr<declib::CheckpointFile> file_;
    Vec cell_ = nullptr; // one value, on rank 0
    int rows_ = 0;
};

} // namespace advectiondec
