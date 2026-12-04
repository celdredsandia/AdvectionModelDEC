"""Sphinx configuration for the AdvectionModelDEC documentation.

Set up as in DecLib++: the C++ API is extracted by Doxygen (``Doxyfile``)
into XML, rendered by Breathe, and organised into one page per class and
file by Exhale. The user guide is reStructuredText.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

DOCS_DIR = Path(__file__).parent.resolve()
REPO_ROOT = DOCS_DIR.parent

# -- Project information ------------------------------------------------------

project = "AdvectionModelDEC"
author = "AdvectionModelDEC developers"
copyright = "2026, AdvectionModelDEC developers"
release = "0.1.0"
version = ".".join(release.split(".")[:2])

# -- General configuration ----------------------------------------------------

extensions = [
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "breathe",
    "exhale",
    "myst_parser",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]

# Treat every unresolved cross-reference as a warning (CI runs with -W).
nitpicky = True
nitpick_ignore = [
    # Breathe does not emit namespace targets for qualified names.
    ("cpp:identifier", "advectiondec"),
    ("cpp:identifier", "std"),
    ("cpp:identifier", "std::size_t"),
    ("cpp:identifier", "size_t"),
    # `using declib::Real;` in namespace advectiondec gets no Doxygen target.
    ("cpp:identifier", "Real"),
]

# Types from DecLib++, PETSc and MPI have no Sphinx inventory to link to here.
nitpick_ignore_regex = [
    ("cpp:identifier", r"declib(::.*)?"),
    ("cpp:identifier", r"(Vec|Mat|DM|SNES|KSP|MPI_Comm|Petsc[A-Za-z]+|DMStag[A-Za-z]*)"),
]

# Default role for `single backticks`: inline code.
default_role = "code"
highlight_language = "cpp"

todo_include_todos = True

# -- Doxygen ------------------------------------------------------------------
# Run Doxygen here (rather than letting Exhale do it) so that the same
# Doxyfile drives local builds, CMake and CI.

DOXYGEN_XML = DOCS_DIR / "_build" / "doxygen" / "xml"


def _run_doxygen() -> None:
    (DOCS_DIR / "_build" / "doxygen").mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["doxygen", "Doxyfile"], cwd=DOCS_DIR, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("doxygen not found on PATH; it is required to build the C++ docs") from exc


if os.environ.get("ADVECTIONDEC_SKIP_DOXYGEN") != "1":
    _run_doxygen()

# -- Breathe ------------------------------------------------------------------

breathe_projects = {"AdvectionModelDEC": str(DOXYGEN_XML)}
breathe_default_project = "AdvectionModelDEC"
breathe_default_members = ("members",)
breathe_show_include = True

# -- Exhale -------------------------------------------------------------------

exhale_args = {
    "containmentFolder": "./api/cpp",
    "rootFileName": "library_root.rst",
    "rootFileTitle": "C++ API reference",
    "doxygenStripFromPath": str(REPO_ROOT / "include"),
    "createTreeView": False,
    "exhaleExecutesDoxygen": False,
    "fullToctreeMaxDepth": 2,
    "afterTitleDescription": (
        "Generated from the Doxygen comments in ``include/advectiondec``. "
        "Start with :cpp:struct:`advectiondec::Config`, :cpp:func:`advectiondec::run` "
        "and :cpp:class:`advectiondec::AdvectionRHS`."
    ),
    "contentsDirectives": False,
}

# -- HTML output --------------------------------------------------------------

html_theme = "furo"
html_title = f"AdvectionModelDEC {release}"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/celdredsandia/AdvectionModelDEC",
    "source_branch": "main",
    "source_directory": "docs/",
}

mathjax3_config = {
    "tex": {"macros": {"dd": r"\mathrm{d}", "hodge": r"\star"}},
}
