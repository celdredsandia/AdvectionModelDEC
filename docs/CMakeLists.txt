# Documentation target: `cmake --build build --target docs`.
# Enabled with -DADVECTIONDEC_BUILD_DOCS=ON from the top-level CMakeLists.txt.

find_package(Doxygen REQUIRED)
find_program(SPHINX_BUILD sphinx-build REQUIRED)

set(ADVECTIONDEC_DOCS_SOURCE ${CMAKE_CURRENT_SOURCE_DIR})
set(ADVECTIONDEC_DOCS_OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/html)

option(ADVECTIONDEC_DOCS_WERROR "Treat Sphinx warnings as errors" ON)
# Serial on purpose, as in DecLib: parallel readers can drop C++ domain objects.
set(_sphinx_flags)
if(ADVECTIONDEC_DOCS_WERROR)
  list(APPEND _sphinx_flags -W --keep-going)
endif()

# conf.py runs Doxygen with docs/Doxyfile, so one command builds everything.
add_custom_target(docs
  COMMAND ${CMAKE_COMMAND} -E env "PATH=$ENV{PATH}"
          ${SPHINX_BUILD} -b html ${_sphinx_flags}
          ${ADVECTIONDEC_DOCS_SOURCE} ${ADVECTIONDEC_DOCS_OUTPUT}
  WORKING_DIRECTORY ${ADVECTIONDEC_DOCS_SOURCE}
  COMMENT "Building HTML documentation in ${ADVECTIONDEC_DOCS_OUTPUT}"
  VERBATIM)
