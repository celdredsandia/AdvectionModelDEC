cmake_minimum_required(VERSION 3.24)
project(AdvectionModelDEC VERSION 0.1.0 LANGUAGES C CXX)

option(ADVECTIONDEC_BUILD_LIBRARY "Build the solver library and advect (needs DecLib)" ON)
option(ADVECTIONDEC_BUILD_TESTS "Build the C++ test suite" ON)
option(ADVECTIONDEC_BUILD_DOCS "Build the Sphinx/Doxygen documentation" OFF)

if(ADVECTIONDEC_BUILD_DOCS)
  add_subdirectory(docs)
endif()
if(NOT ADVECTIONDEC_BUILD_LIBRARY)
  return()
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# DecLib++ brings PETSc, Kokkos and MPI with it. Point CMAKE_PREFIX_PATH at
# its install prefix, or DecLib_DIR at its build tree.
find_package(DecLib 0.1 REQUIRED)

# YAML configs (Ubuntu: libyaml-cpp-dev).
find_package(yaml-cpp 0.7 REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
  set(ADVECTIONDEC_YAML_TARGET yaml-cpp::yaml-cpp)
else()
  set(ADVECTIONDEC_YAML_TARGET yaml-cpp)
endif()

# Snapshots are written with PetscViewerHDF5, so PETSc needs HDF5.
include(CheckCXXSourceCompiles)
get_target_property(_petsc_includes PkgConfig::PETSc INTERFACE_INCLUDE_DIRECTORIES)
set(CMAKE_REQUIRED_INCLUDES ${_petsc_includes})
check_cxx_source_compiles([=[
  #include <petscsys.h>
  #if !defined(PETSC_HAVE_HDF5)
  #error no hdf5
  #endif
  int main() { return 0; }
]=] ADVECTIONDEC_PETSC_HAS_HDF5)
unset(CMAKE_REQUIRED_INCLUDES)
if(NOT ADVECTIONDEC_PETSC_HAS_HDF5)
  message(FATAL_ERROR "AdvectionModelDEC needs PETSc configured with HDF5 (--download-hdf5)")
endif()

add_library(advectiondec
  src/config.cpp
  src/fields.cpp
  src/problem.cpp
  src/stepper.cpp
  src/diagnostics.cpp
  src/output.cpp
  src/solver.cpp
)
target_include_directories(advectiondec PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(advectiondec PUBLIC DecLib::declib PRIVATE ${ADVECTIONDEC_YAML_TARGET})
target_compile_options(advectiondec PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wno-unused-parameter>)

add_executable(advect apps/advect.cpp)
target_link_libraries(advect PRIVATE advectiondec)

if(ADVECTIONDEC_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
