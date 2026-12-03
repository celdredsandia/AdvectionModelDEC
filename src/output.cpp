#include "advectiondec/output.hpp"

#include <cstdio>
#include <filesystem>

#include <declib/forms/form_space.hpp>
#include <petscdmstag.h>
#include <petscviewerhdf5.h>

#define ADV_PETSC(call) PetscCallAbort(comm_, (call))

namespace advectiondec {

RunWriter::RunWriter(const Problem& problem) : problem_(problem)
{
    ADV_PETSC(PetscObjectGetComm(reinterpret_cast<PetscObject>(problem.space->dm()), &comm_));
    MPI_Comm_rank(comm_, &rank_);
    const std::filesystem::path dir(problem.config.output.directory);
    if (rank_ == 0) {
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "config.yaml") << to_yaml(problem.config);
        csv_.open(dir / "diagnostics.csv");
        csv_ << Diagnostics::csv_header() << "\n";
    }
    MPI_Barrier(comm_);
    const std::string h5 = (dir / "snapshots.h5").string();
    ADV_PETSC(PetscViewerHDF5Open(comm_, h5.c_str(), FILE_MODE_WRITE, &h5_));
    const PetscInt dim = problem.dim, degree = problem.config.form.degree;
    ADV_PETSC(PetscViewerHDF5WriteAttribute(h5_, "/", "dim", PETSC_INT, &dim));
    ADV_PETSC(PetscViewerHDF5WriteAttribute(h5_, "/", "degree", PETSC_INT, &degree));
    ADV_PETSC(PetscViewerHDF5WriteAttribute(h5_, "/", "orientation", PETSC_STRING,
                                            problem.config.form.orientation.c_str()));
    ADV_PETSC(PetscViewerHDF5WriteAttribute(h5_, "/", "mapping", PETSC_STRING, problem.config.mesh.mapping.c_str()));
}

RunWriter::~RunWriter()
{
    if (h5_) PetscViewerDestroy(&h5_);
}

void RunWriter::diagnostics(const DiagnosticsRow& row)
{
    if (rank_ == 0) csv_ << Diagnostics::csv_row(row) << "\n" << std::flush;
}

void RunWriter::write_strata(const declib::Form& f, const std::string& group)
{
    DM dm = f.space().dm();
    Vec v = f.global_vec();
    ADV_PETSC(PetscViewerHDF5PushGroup(h5_, group.c_str()));
    for (const auto& s : problem_.strata) {
        DM da;
        Vec dav;
        ADV_PETSC(DMStagVecSplitToDMDA(dm, v, s.location, 0, &da, &dav));
        ADV_PETSC(PetscObjectSetName(reinterpret_cast<PetscObject>(dav), s.label.c_str()));
        ADV_PETSC(VecView(dav, h5_));
        ADV_PETSC(VecDestroy(&dav));
        ADV_PETSC(DMDestroy(&da));
    }
    ADV_PETSC(PetscViewerHDF5PopGroup(h5_));
}

void RunWriter::snapshot(int index, int step, Real t, const declib::Form& u, const declib::Form* exact)
{
    char name[64];
    std::snprintf(name, sizeof name, "/snapshots/%06d", index);
    const std::string group(name);
    write_strata(u, group + "/solution");
    if (exact) write_strata(*exact, group + "/exact");
    const PetscInt st = step;
    ADV_PETSC(PetscViewerHDF5WriteAttribute(h5_, group.c_str(), "step", PETSC_INT, &st));
    ADV_PETSC(PetscViewerHDF5WriteAttribute(h5_, group.c_str(), "time", PETSC_REAL, &t));
}

} // namespace advectiondec
