"""Doctest configuration."""

import importlib
import os
from collections.abc import Callable, Iterable, Sequence
from doctest import ELLIPSIS, NORMALIZE_WHITESPACE
from pathlib import Path
from typing import Any

from sybil import Document, Example, Region, Sybil
from sybil.document import PythonDocument
from sybil.evaluators.doctest import DocTestEvaluator
from sybil.evaluators.python import PythonEvaluator
from sybil.example import NotEvaluated
from sybil.parsers import myst
from sybil.parsers.abstract.codeblock import PythonDocTestOrCodeBlockParser
from sybil.parsers.abstract.doctest import DocTestStringParser

from optional_dependencies import OptionalDependencyEnum, auto
from optional_dependencies.utils import chain_checks, get_version, is_installed

optionflags = ELLIPSIS | NORMALIZE_WHITESPACE

# Hypothesis' 200ms per-example deadline is meaningless for tests that call into
# jax: an example that trips a fresh trace/compile, or just lands on a busy CPU
# during a full-suite run, blows past it. The deadline failure then does not
# reproduce on replay, so it surfaces as an unactionable `FlakyFailure`
# ("unreliable results: Falsified on the first call but did not on a subsequent
# one"). Turn it off globally; per-test `@settings` still override this.
#
# Imported defensively: `hypothesis` is declared only by the two `*hypothesis`
# packages and the root dev env, while each per-package CI job installs a
# minimal env (`uv sync --package <pkg>`) without it. An unconditional import
# here makes *loading this conftest* fail, which pytest reports as a usage
# error (exit code 4) before any test runs -- so it takes down every sibling
# package job, not just the hypothesis-using ones.
try:
    import hypothesis
except ImportError:
    pass
else:
    hypothesis.settings.register_profile("unxt", deadline=None)
    hypothesis.settings.load_profile("unxt")


class PlainDocTestParser:
    """Parser for plain >>> doctests in Python docstrings."""

    def __init__(self, doctest_optionflags: int = 0) -> None:
        self.doctest_parser = DocTestStringParser(DocTestEvaluator(doctest_optionflags))

    def __call__(self, document: Document) -> Iterable[Region]:
        """Parse plain doctest prompts from Python docstring text."""
        yield from self.doctest_parser(document.text, document.path)


class PyconCodeBlockParser(PythonDocTestOrCodeBlockParser):
    """Parser for MyST pycon code blocks with doctest evaluation."""

    def __init__(
        self,
        future_imports: Sequence[str] = (),
        doctest_optionflags: int = 0,
    ) -> None:
        """Initialize parser state."""
        self.doctest_parser = DocTestStringParser(DocTestEvaluator(doctest_optionflags))
        self.codeblock_parser = myst.CodeBlockParser(
            language="pycon",
            evaluator=PythonEvaluator(future_imports),
        )


markdown_parsers: Sequence[Callable[[Document], Iterable[Region]]] = [
    PyconCodeBlockParser(doctest_optionflags=optionflags),
    myst.DocTestDirectiveParser(optionflags=optionflags),
    myst.PythonCodeBlockParser(doctest_optionflags=optionflags),
    myst.SkipParser(),
]


class SrcPythonDocument(PythonDocument):
    """Import a module under ``src/`` by its dotted path below ``src/``.

    Sybil names the module by walking up ``__init__.py`` dirs, which stops at a
    PEP 420 namespace dir: ``unxts/interop/gala/_src/x.py`` becomes
    ``gala._src.x``, which imports the real ``gala``.
    """

    def import_document(self, example: Example) -> None:
        """Import the module and expose its names to the doctests."""
        parts = Path(self.path).with_suffix("").parts
        if "src" not in parts:
            return super().import_document(example)
        parts = parts[len(parts) - parts[::-1].index("src") :]
        if parts[-1] == "__init__":
            parts = parts[:-1]
        self.namespace.update(importlib.import_module(".".join(parts)).__dict__)
        self.pop_evaluator(self.import_document)
        raise NotEvaluated


docs = Sybil(parsers=markdown_parsers, patterns=["*.md"])
python = Sybil(
    parsers=[
        myst.SkipParser(),
        myst.PythonCodeBlockParser(doctest_optionflags=optionflags),
        PlainDocTestParser(doctest_optionflags=optionflags),
    ],
    patterns=["*.py"],
    document_types={".py": SrcPythonDocument},
)


_sybil_collect_file = (docs + python).pytest()

# These packages' ``src`` doctests still run with pytest's
# ``--doctest-modules --import-mode=importlib`` in their own CI job, so skip
# them here. Moving them onto ``SrcPythonDocument`` (as unxts.interop.gala is)
# also runs the docstrings of ``@dispatch`` methods, which ``--doctest-modules``
# never finds.
_DOCTEST_MODULE_SRC = (
    "packages/unxts.interop.numpyro/src/",
    "packages/unxts.interop.xarray/src/",
    "packages/unxts.hypothesis/src/",
    "packages/unxts.linalg/src/",
)


def pytest_collect_file(file_path: Path, parent: object) -> object:
    """Collect doctests with Sybil, except the namespace ``src`` handled above."""
    if any(marker in file_path.as_posix() for marker in _DOCTEST_MODULE_SRC):
        return None
    return _sybil_collect_file(file_path, parent)


class OptDeps(OptionalDependencyEnum):
    """External backends and interop sub-packages for ``unxt``.

    Declared locally (rather than importing the equivalent enum from ``unxt``)
    so that ``conftest`` never imports ``unxt`` before ``pytest_generate_tests``
    sets ``UNXT_ENABLE_RUNTIME_TYPECHECKING``.
    """

    ASTROPY = auto()
    UNXTS_INTEROP_MATPLOTLIB = auto()
    UNXTS_LINALG = auto()
    UNXTS_PARAMETRIC = auto()

    #: The gala interop extra is only usable with an importable gala backend;
    #: gala is skipped where it cannot build (e.g. Windows).
    UNXTS_INTEROP_GALA = chain_checks(
        get_version("unxts.interop.gala"), is_installed("gala")
    )


collect_ignore_glob = []
if not OptDeps.ASTROPY.installed:
    collect_ignore_glob.append("src/unxt/_interop/unxt_interop_astropy/*")
# The package docs are collected through the docs/packages/<name> symlinks, so
# ignore that (symlink) path, not the real package path.
if not OptDeps.UNXTS_INTEROP_GALA.installed:
    collect_ignore_glob.append("docs/packages/unxts.interop.gala/*")
    collect_ignore_glob.append("packages/unxts.interop.gala/docs/*")
    collect_ignore_glob.append("packages/unxts.interop.gala/src/*")
if not OptDeps.UNXTS_INTEROP_MATPLOTLIB.installed:
    collect_ignore_glob.append("docs/packages/unxts.interop.matplotlib/*")
    collect_ignore_glob.append("packages/unxts.interop.matplotlib/docs/*")
if not OptDeps.UNXTS_LINALG.installed:
    collect_ignore_glob.append("docs/packages/unxts.linalg/*")
    collect_ignore_glob.append("packages/unxts.linalg/docs/*")
if not OptDeps.UNXTS_PARAMETRIC.installed:
    collect_ignore_glob.append("docs/packages/unxts.parametric/*")
    collect_ignore_glob.append("packages/unxts.parametric/docs/*")


def pytest_generate_tests(metafunc: Any) -> None:
    os.environ["UNXT_ENABLE_RUNTIME_TYPECHECKING"] = "beartype.beartype"
