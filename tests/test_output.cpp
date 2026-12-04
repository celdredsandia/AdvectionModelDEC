#include <filesystem>
#include <string>

#include <gtest/gtest.h>
#include <petscsys.h>

#include <petscviewerhdf5.h>

#include <declib/io/checkpoint.hpp>

#include "advectiondec/config.hpp"
#include "advectiondec/problem.hpp"
#include "advectiondec/solver.hpp"

using namespace advectiondec;

namespace {

/// A directory under the system temp directory, unique per communicator size.
std::string run_directory(const char* name)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return (std::filesystem::temp_directory_path() / ("advectiondec_" + std::string(name) + "_np" + std::to_string(size)))
        .string();
}

} // namespace

TEST(Output, RunFileReloadsThroughCheckpointFile)
{
    if (!declib::CheckpointFile::available()) GTEST_SKIP() << "DecLib++ built without HDF5";
    Config c = parse_config(R"(
mesh: {dim: 2, cells: [12, 8], lengths: [1, 1]}
form: {degree: 1, orientation: twisted}
velocity: {field: constant, representation: flux, params: {velocity: [1, 0.5]}}
initial_condition: {profile: sine}
time: {method: ssprk33, cfl: 0.4, final_time: 0.25}
)");
    c.output.directory = run_directory("output");
    c.output.diagnostics_every = 2;
    c.output.snapshots_every = 4;
    const RunResult r = run(c, PETSC_COMM_WORLD);
    const int snapshots = 1 + r.steps / 4 + (r.steps % 4 != 0); // step 0, every 4th step, and the last
    const int rows = 1 + r.steps / 2 + (r.steps % 2 != 0);

    auto file = declib::CheckpointFile::open(PETSC_COMM_WORLD, c.output.directory + "/run.h5", declib::FileMode::Read);
    EXPECT_EQ(file->manifolds(), std::vector<std::string>{"mesh"});
    EXPECT_EQ(file->forms(), (std::vector<std::string>{"exact", "solution", "velocity"}));
    EXPECT_EQ(file->steps("velocity"), 0); // steady: saved once
    ASSERT_EQ(file->steps("solution"), snapshots);
    EXPECT_EQ(file->steps("exact"), snapshots);
    const std::vector<Real> times = file->times("solution");
    EXPECT_DOUBLE_EQ(times.front(), 0);
    EXPECT_NEAR(times.back(), c.time.final_time, 1e-12);

    // The first snapshot is the projected initial condition.
    const Problem p = make_problem(c, PETSC_COMM_WORLD);
    const declib::Form u0 = p.project(p.initial->initial());
    declib::Form v = file->load(p.space, "solution", 0);
    v.axpy(-1, u0);
    EXPECT_LT(v.norm_max(), 1e-14);

    // A reloaded mesh takes forms of the saved type, at any step and by time; the last
    // snapshot differs from the exact solution by the discretization error.
    auto M = file->load_manifold("mesh");
    const declib::SpacePtr V = M->space(p.space->type());
    const declib::Form last = file->load(V, "solution");
    const declib::Form exact = file->load_at_time(V, "exact", c.time.final_time);
    declib::Form e = last.copy();
    e.axpy(-1, exact);
    EXPECT_GT(e.norm_max(), 0);
    EXPECT_LT(e.norm_max(), 0.1 * exact.norm_max());

    // The diagnostics are time series of one value in /diagnostics: the last row is at the final time.
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    PetscViewer h5 = file->viewer();
    Vec cell;
    PetscCallAbort(PETSC_COMM_WORLD, VecCreateMPI(PETSC_COMM_WORLD, rank == 0 ? 1 : 0, 1, &cell));
    PetscCallAbort(PETSC_COMM_WORLD, PetscObjectSetName(reinterpret_cast<PetscObject>(cell), "time"));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5PushGroup(h5, "/diagnostics"));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5PushTimestepping(h5));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5SetTimestep(h5, rows - 1));
    PetscCallAbort(PETSC_COMM_WORLD, VecLoad(cell, h5));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5PopTimestepping(h5));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5PopGroup(h5));
    Real t_last = 0;
    PetscCallAbort(PETSC_COMM_WORLD, VecMax(cell, nullptr, &t_last));
    PetscCallAbort(PETSC_COMM_WORLD, VecDestroy(&cell));
    EXPECT_NEAR(t_last, c.time.final_time, 1e-12);

    // A finished run is marked complete, with its step count, MPI ranks and wall time.
    PetscInt complete = 0, steps = 0, ranks = 0, nonlinear = -1;
    Real wall_time = -1;
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5ReadAttribute(h5, "/diagnostics", "complete", PETSC_INT, nullptr, &complete));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5ReadAttribute(h5, "/diagnostics", "steps", PETSC_INT, nullptr, &steps));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5ReadAttribute(h5, "/diagnostics", "ranks", PETSC_INT, nullptr, &ranks));
    PetscCallAbort(PETSC_COMM_WORLD,
                   PetscViewerHDF5ReadAttribute(h5, "/diagnostics", "wall_time", PETSC_REAL, nullptr, &wall_time));
    PetscCallAbort(PETSC_COMM_WORLD, PetscViewerHDF5ReadAttribute(h5, "/diagnostics", "nonlinear_iterations", PETSC_INT,
                                                                  nullptr, &nonlinear));
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    EXPECT_EQ(complete, 1);
    EXPECT_EQ(nonlinear, 0); // explicit
    EXPECT_EQ(steps, r.steps);
    EXPECT_EQ(ranks, size);
    EXPECT_GT(wall_time, 0);
    file->close();
    if (rank == 0) {
        EXPECT_TRUE(std::filesystem::exists(c.output.directory + "/config.yaml"));
        EXPECT_TRUE(std::filesystem::exists(c.output.directory + "/run.xdmf"));
    }
    MPI_Barrier(PETSC_COMM_WORLD);
    if (rank == 0) std::filesystem::remove_all(c.output.directory);
}
