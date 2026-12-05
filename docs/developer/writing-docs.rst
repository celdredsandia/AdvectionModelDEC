Writing documentation
=====================

The documentation is set up as DecLib's is.

How the docs are built
----------------------

.. code-block:: text

   include/advectiondec/*.hpp ──Doxygen──▶ XML ──Breathe/Exhale──┐
                                                                 ├──▶ Sphinx HTML
   docs/**/*.rst ───────────────────────────────────────────────┘

* ``docs/Doxyfile`` controls what Doxygen extracts. Only XML is generated.
* ``docs/conf.py`` runs Doxygen, then Exhale writes ``docs/api/cpp/``
  (generated, not committed).
* The user guide is reStructuredText under ``docs/user-guide``; its
  convergence figures are the plots in ``docs/convergence/`` that the
  studies produce.

Building locally
----------------

.. code-block:: bash

   pip install -r docs/requirements.txt   # also needs doxygen
   make -C docs html                      # output in docs/_build/html
   make -C docs strict                    # what CI runs: warnings are errors

or through CMake, without DecLib or PETSc:

.. code-block:: bash

   cmake -S . -B build-docs -DADVECTIONDEC_BUILD_LIBRARY=OFF -DADVECTIONDEC_BUILD_DOCS=ON
   cmake --build build-docs --target docs

The docs workflow (``.github/workflows/docs.yml``) builds them on every
pull request and publishes them to GitHub Pages from ``main``.

C++ comment style
-----------------

Use Javadoc-style ``/** ... */`` blocks with ``@brief``, ``@param``,
``@return`` and ``\f$ ... \f$`` for inline maths, or ``///`` and ``///<``
for one line:

.. code-block:: cpp

   /**
    * @brief Advance the initial condition of @p config to its final time.
    * @param write_output Write the run directory; false only computes the result.
    */

Put implementation details in a ``detail`` namespace: the Doxyfile excludes
it from the reference.

When a feature changes what a user can configure or see, update the user
guide page that describes it in the same pull request.
