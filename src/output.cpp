#include "advectiondec/output.hpp"

#include <filesystem>
#include <fstream>
#include <limits>

#include <petscviewerhdf5.h>

#define ADV_PETSC(call) PetscCallAbort(comm_, (call))

namespace advectiondec {

const std::vector<std::string>& diagnostics_columns()
{
    static const std::vector<std::string> names{"step",    "time", "dt",  "l1_error",   "l2_error",  "linf_error",
                                                "l2_norm", "mass", "min", "max", "undershoot", "overshoot"};
    return names;
}

RunWriter::RunWriter(const Problem& problem) : problem_(problem)
{
    ADV_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(problem.space->dm()), &comm_));
    MPI_Comm_rank(comm_, &rank_);
    const std::filesystem::path dir(problem.config.output.directory);
    dir_ = dir.string();
    if (rank_ == 0) {
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "config.yaml") << to_yaml(problem.config);
    }
    MPI_Barrier(comm_);
    file_ = declib::CheckpointFile::open(comm_, (dir / "run.h5").string(), declib::FileMode::Write);
    file_->save(*problem.manifold, "mesh");
    if (problem.velocity->steady()) file_->save(problem.velocity_form(0), "velocity");
    ADV_PETSC(VecCreateMPI(comm_, rank_ == 0 ? 1 : 0, 1, &cell_));
}

RunWriter::~RunWriter()
{
    if (cell_) VecDestroy(&cell_);
    if (file_ && file_->is_open()) file_->close();
}

void RunWriter::diagnostics(const DiagnosticsRow& row)
{
    const Real nan = std::numeric_limits<Real>::quiet_NaN();
    auto v = [&](const std::optional<Real>& x) { return x ? *x : nan; };
    const Real values[] = {Real(row.step), row.time,    row.dt,       v(row.l1_error), v(row.l2_error),
                           v(row.linf_error), row.l2_norm, v(row.mass), v(row.min),     v(row.max),
                           v(row.undershoot), v(row.overshoot)};
    const auto& names = diagnostics_columns();
    PetscViewer h5 = file_->viewer();
    ADV_PETSC(PetscViewerHDF5PushGroup(h5, "/diagnostics"));
    ADV_PETSC(PetscViewerHDF5PushTimestepping(h5));
    ADV_PETSC(PetscViewerHDF5SetTimestep(h5, rows_));
    for (std::size_t c = 0; c < names.size(); ++c) {
        if (rank_ == 0) ADV_PETSC(VecSetValue(cell_, 0, values[c], INSERT_VALUES));
        ADV_PETSC(VecAssemblyBegin(cell_));
        ADV_PETSC(VecAssemblyEnd(cell_));
        ADV_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(cell_), names[c].c_str()));
        ADV_PETSC(VecView(cell_, h5));
    }
    ADV_PETSC(PetscViewerHDF5PopTimestepping(h5));
    ADV_PETSC(PetscViewerHDF5PopGroup(h5));
    ++rows_;
}

void RunWriter::snapshot(Real t, const declib::Form& u, const declib::Form* exact)
{
    file_->save(u, "solution", t);
    if (exact) file_->save(*exact, "exact", t);
    if (!problem_.velocity->steady()) file_->save(problem_.velocity_form(t), "velocity", t);
}

void RunWriter::finish()
{
    if (problem_.dim >= 2) file_->write_xdmf((std::filesystem::path(dir_) / "run.xdmf").string());
    file_->close();
}

} // namespace advectiondec
