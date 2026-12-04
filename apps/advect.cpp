// advect: run one advection simulation from a YAML config.
//
//     advect config.yaml [--output DIR] [PETSc options]
//     mpiexec -n 4 advect config.yaml
//     advect --check config.yaml [--output DIR]
//
// Writes config.yaml, run.h5 (a DecLib CheckpointFile) and, in 2D and 3D,
// run.xdmf into the run directory (output.directory in the config, or DIR).
// With --check it only reads and validates the config and prints it with
// every default filled in (exit status 1 and the error if it is invalid);
// the Python workflow tools use it to check that their schema matches.
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include <petscsys.h>

#include "advectiondec/config.hpp"
#include "advectiondec/solver.hpp"

int main(int argc, char** argv)
{
    // Take our own arguments out of argv so that PETSc sees only its options.
    std::string config_path, output;
    bool check = false;
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--output") && i + 1 < argc) output = argv[++i];
        else if (!std::strcmp(argv[i], "--check")) check = true;
        else if (!std::strcmp(argv[i], "--help")) {
            std::printf("usage: advect config.yaml [--output DIR] [PETSc options]\n"
                        "       advect --check config.yaml [--output DIR]\n");
            return 0;
        } else if (config_path.empty() && argv[i][0] != '-') config_path = argv[i];
        else argv[kept++] = argv[i];
    }
    argc = kept;
    argv[argc] = nullptr;
    if (config_path.empty()) {
        std::fprintf(stderr, "usage: advect config.yaml [--output DIR] [PETSc options]\n");
        return 2;
    }
    if (check) {
        // Reading a config needs neither MPI nor PETSc.
        try {
            auto config = advectiondec::load_config(config_path);
            if (!output.empty()) config.output.directory = output;
            std::fputs(advectiondec::to_yaml(config).c_str(), stdout);
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "advect: %s\n", e.what());
            return 1;
        }
    }
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    int status = 0;
    try {
        auto config = advectiondec::load_config(config_path);
        if (!output.empty()) config.output.directory = output;
        const auto r = advectiondec::run(config, PETSC_COMM_WORLD);
        PetscPrintf(PETSC_COMM_WORLD, "%s: %d steps of %.6g to t = %.6g", config.name.c_str(), r.steps, r.dt,
                    r.last.time);
        if (r.last.l2_error) PetscPrintf(PETSC_COMM_WORLD, ", L2 error %.6e", *r.last.l2_error);
        PetscPrintf(PETSC_COMM_WORLD, "\n");
    } catch (const std::exception& e) {
        PetscPrintf(PETSC_COMM_WORLD, "advect: %s\n", e.what());
        status = 1;
    }
    PetscFinalize();
    return status;
}
