Contributing
============

Workflow
--------

* Work on a feature branch and open a pull request against ``main``. CI
  builds DecLib's ``main``, installs it, builds this project and runs CTest
  and the ``advect-runs`` tests; a docs job builds this documentation with
  warnings as errors.
* ``plans/TODO.md`` holds the plan, grouped into milestones, with what marks each
  item done. Read it before starting, and update it in the same pull
  request that finishes, starts or discovers an item.
* Describe what the code does now in the README, these docs and the
  comments; plans and remaining work belong in ``plans/TODO.md``.
* Before pushing, the C++ tests and the ``advect-runs`` tests must both
  pass (see :doc:`testing`).

C++ conventions
---------------

Follow DecLib's conventions (its ``AGENTS.md`` has the details and the
PETSc version pitfalls):

* PETSc calls checked; type errors thrown when objects are built rather
  than when they are applied.
* ``std::shared_ptr<const T>`` from factories.
* 4-space indent, braces on the next line for functions, ``snake_case``
  functions, ``PascalCase`` types.
* Comments only where the reason is not obvious; Doxygen comments on
  everything in ``include/`` (see :doc:`writing-docs`).
* Code must build against PETSc 3.22 and the latest release.

Changing the config schema
--------------------------

A new key, default, check, field or profile parameter, or time method
changes ``src/config.cpp`` (and ``include/advectiondec/config.hpp``),
``python/advectiondec_tools/config.py``, both YAML writers, the example
configs and :doc:`../user-guide/configuration` together. Add a config that
exercises the new key to the lists in ``python/tests/test_config.py``,
which compares the two readers through ``advect --check``.
