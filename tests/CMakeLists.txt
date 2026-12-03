find_package(GTest 1.11 REQUIRED)

add_executable(advectiondec_tests
  main.cpp
  test_config.cpp
  test_fields.cpp
  test_stepper.cpp
  test_solver.cpp
  test_output.cpp
  test_time.cpp
)
target_link_libraries(advectiondec_tests PRIVATE advectiondec GTest::gtest)

find_package(MPI REQUIRED COMPONENTS CXX)
set(ADVECTIONDEC_MPIEXEC_PREFLAGS "" CACHE STRING "Flags passed to mpiexec before the test executable")
separate_arguments(_preflags UNIX_COMMAND "${ADVECTIONDEC_MPIEXEC_PREFLAGS}")
foreach(np 1 2)
  add_test(NAME advectiondec_tests_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${_preflags}
                   $<TARGET_FILE:advectiondec_tests>)
  set_tests_properties(advectiondec_tests_np${np} PROPERTIES PROCESSORS ${np}
                       ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endforeach()

# The example configs run through the advect executable.
file(GLOB _examples ${PROJECT_SOURCE_DIR}/configs/examples/*.yaml)
foreach(cfg ${_examples})
  get_filename_component(name ${cfg} NAME_WE)
  add_test(NAME example_${name}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${_preflags} $<TARGET_FILE:advect> ${cfg}
                   --output ${CMAKE_CURRENT_BINARY_DIR}/runs/${name})
  set_tests_properties(example_${name} PROPERTIES PROCESSORS 2 LABELS example
                       ENVIRONMENT "OMP_NUM_THREADS=1;OMP_PROC_BIND=false")
endforeach()
