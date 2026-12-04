/**
 * @file solver.hpp
 * @brief Run one simulation from a config.
 */
#pragma once

#include <optional>

#include "advectiondec/config.hpp"
#include "advectiondec/diagnostics.hpp"

namespace advectiondec {

/// @brief What a run returns: the diagnostics at the start and at the final time.
struct RunResult {
    int steps = 0;         ///< Number of time steps taken.
    Real dt = 0;           ///< Step size.
    DiagnosticsRow first;  ///< Diagnostics of the initial condition.
    DiagnosticsRow last;   ///< Diagnostics at the final time.
};

/**
 * @brief Advance the initial condition of @p config to its final time.
 *
 * The step is `time.dt` if set, otherwise the CFL step at t = 0 (the bound
 * on the speed of a time-dependent field at t = 0 bounds it at all times for
 * the fields provided), times the method's SSP coefficient if
 * `time.scale_cfl_by_ssp` and the method is SSP; then shortened so that a
 * whole number of steps reaches `time.final_time`.
 *
 * @param write_output Write the run directory (see output.hpp); false only computes the result.
 */
[[nodiscard]] RunResult run(const Config& config, MPI_Comm comm, bool write_output = true);

} // namespace advectiondec
