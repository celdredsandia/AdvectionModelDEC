/**
 * @file output.hpp
 * @brief Run directory output: resolved config, diagnostics CSV and HDF5 snapshots.
 *
 * Layout of a run directory:
 * - `config.yaml`: the config with every default filled in;
 * - `diagnostics.csv`: one DiagnosticsRow per line, see Diagnostics::csv_header();
 * - `snapshots.h5`: root attributes `dim`, `degree`, `orientation`,
 *   `mapping`; for each snapshot a group `/snapshots/<NNNNNN>` with attributes
 *   `step` and `time`, holding `solution/<stratum>` and, when known and asked
 *   for, `exact/<stratum>`. Each stratum dataset holds the cochain values on
 *   one DMStag stratum as a structured array in natural (rank-independent)
 *   order, indexed by element with the last axis fastest (HDF5 shape
 *   (Nz, Ny, Nx)); on these periodic grids an axis that the stratum's
 *   location is offset along carries one trailing padding entry (zero), so
 *   readers keep the first `cells[a]` entries per axis. `<stratum>` is
 *   `pt` for vertices or the axes the primal cell spans (`x`, `y`, `xy`, ...). A dual cell is stored on the
 *   stratum of the primal cell it crosses, so in both cases the value sits at
 *   the centre of the primal cell of that stratum.
 */
#pragma once

#include <fstream>
#include <optional>
#include <string>

#include <petscviewer.h>

#include <declib/forms/form.hpp>

#include "advectiondec/diagnostics.hpp"
#include "advectiondec/problem.hpp"

namespace advectiondec {

/// @brief Writes one run directory. Collective on the problem's communicator.
class RunWriter {
public:
    /// @brief Create the run directory and write `config.yaml` and the CSV header.
    explicit RunWriter(const Problem& problem);
    ~RunWriter();
    RunWriter(const RunWriter&) = delete;
    RunWriter& operator=(const RunWriter&) = delete;

    /// @brief Append a diagnostics row.
    void diagnostics(const DiagnosticsRow& row);

    /// @brief Write snapshot @p index of @p u at @p step, @p t, with the exact solution if given.
    void snapshot(int index, int step, Real t, const declib::Form& u, const declib::Form* exact);

private:
    void write_strata(const declib::Form& f, const std::string& group);

    const Problem& problem_;
    MPI_Comm comm_;
    int rank_ = 0;
    std::ofstream csv_;
    PetscViewer h5_ = nullptr;
};

} // namespace advectiondec
