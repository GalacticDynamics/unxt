#!/usr/bin/env -S uv run --script
# /// script
#    dependencies = ["nox", "nox_uv"]
# ///
"""Nox setup."""

import argparse
import os
import shutil
from enum import StrEnum, auto
from pathlib import Path
from typing import assert_never

import nox
from nox_uv import session

nox.needs_version = ">=2024.3.2"
nox.options.default_venv_backend = "uv"

DIR = Path(__file__).parent.resolve()


class PackageEnum(StrEnum):
    """Enum for package names."""

    @staticmethod
    def _generate_next_value_(name: str, *_: object, **__: object) -> str:
        return name

    def __repr__(self) -> str:
        return f"{self.value!r}"

    unxt = auto()
    unxt_api = auto()
    unxt_hypothesis = auto()
    api = auto()
    hypothesis = auto()
    interop_gala = auto()
    interop_matplotlib = auto()
    interop_numpyro = auto()
    interop_xarray = auto()
    linalg = auto()
    parametric = auto()


# =============================================================================
# Comprehensive sessions


@session(
    uv_groups=["lint", "test", "docs"],
    uv_extras=["all"],
    reuse_venv=True,
    default=True,
)
def all(s: nox.Session, /) -> None:  # noqa: A001
    """Run all default sessions."""
    s.notify("lint")
    s.notify("test")
    s.notify("docs")


# =============================================================================
# Linting


@session(uv_groups=["lint"], reuse_venv=True)
def lint(s: nox.Session, /) -> None:
    """Run the linter."""
    s.notify("precommit")
    for package in PackageEnum:
        s.notify(f"pylint(package={package.value!r})")


@session(uv_groups=["lint"], reuse_venv=True)
def precommit(s: nox.Session, /) -> None:
    """Run the pre-commit hooks (via prek)."""
    # Two hooks are skipped here, and both skips are deliberate:
    #
    # `no-commit-to-branch` -- this is not a real commit, so it would always fail.
    #
    # `graphify-update` -- the committed code graph is not byte-reproducible
    # across operating systems. The same source, same `graphifyy` pin and same
    # `PYTHONHASHSEED=0` give 9674 edges on macOS and 9671 on Linux. Node ids
    # and clustering are identical -- it is edge extraction that differs: Linux
    # omits three `imports_from` edges, at `src/unxt/quantity.py` L152 (twice)
    # and `src/unxt/_src/experimental.py` L35. So a rebuild in this session would
    # fail for everyone not on the platform that built the committed graph --
    # permanently, and for CI, which runs this session. The commit hook keeps a
    # developer's graph current, and `graphify.yml` is the drift check.
    #
    # Merge into any SKIP already set, rather than clobber it.
    skip = ",".join(
        filter(None, [os.environ.get("SKIP"), "no-commit-to-branch", "graphify-update"])
    )
    s.run("prek", "run", "--all-files", *s.posargs, env={"SKIP": skip})


@session(uv_groups=["typecheck"], uv_extras=["all"], reuse_venv=True)
def pyright(s: nox.Session, /) -> None:
    """Type-check the typing smoke fixture with pyright.

    Scoped (via ``[tool.pyright]`` ``include``) to ``tests/typing`` -- the guard
    for the ``Quantity(1, "m")`` constructor typing. Not the whole tree, which
    is not yet pyright-clean.
    """
    s.run("pyright", *s.posargs)


@session(uv_groups=["typecheck"], uv_extras=["all"], reuse_venv=True)
def ty(s: nox.Session, /) -> None:
    """Type-check the typing smoke fixture with ty.

    Scoped (via ``[tool.ty.src]`` ``include``) to ``tests/typing`` -- the same
    ``Quantity(1, "m")`` constructor guard as the ``pyright`` session. Not the
    whole tree, which ty is not yet clean on. ty (0.0.x) is pinned; expect
    deliberate periodic bumps.
    """
    s.run("ty", "check", *s.posargs)


@session(uv_groups=["typecheck"], uv_extras=["all"], reuse_venv=True)
def mypy(s: nox.Session, /) -> None:
    """Type-check the typing smoke fixture with mypy.

    Scoped (via ``[tool.mypy]`` ``files``) to ``tests/typing`` -- the same
    ``Quantity(1, "m")`` constructor guard as the ``pyright`` session, not the
    whole tree (which mypy is not yet clean on). mypy types the ``unit`` param
    as ``Any``, so it does not discriminate the unit argument; what it gates is
    that the fixture stays strict-mypy-clean and the constructors return the
    right type. The raw-``value`` converter gap is suppressed per call site.
    """
    s.run("mypy", *s.posargs)


def _parse_pylint_paths(package: PackageEnum, /) -> list[str]:  # noqa: C901
    # Lint each package in isolation so the ``duplicate-code`` checker does not
    # flag the intentional similarity between a shim and its canonical package.
    # The C901 waiver is for a flat one-case-per-package lookup: the complexity
    # score tracks how many workspace packages exist, not any real branching.
    match package:
        case PackageEnum.unxt:
            return ["src/unxt"]
        case PackageEnum.unxt_api:
            return ["packages/unxt-api/src"]
        case PackageEnum.unxt_hypothesis:
            return ["packages/unxt-hypothesis/src"]
        case PackageEnum.api:
            return ["packages/unxts.api/src"]
        case PackageEnum.hypothesis:
            return ["packages/unxts.hypothesis/src"]
        case PackageEnum.interop_gala:
            return ["packages/unxts.interop.gala/src"]
        case PackageEnum.interop_matplotlib:
            return ["packages/unxts.interop.matplotlib/src"]
        case PackageEnum.interop_numpyro:
            return ["packages/unxts.interop.numpyro/src"]
        case PackageEnum.interop_xarray:
            return ["packages/unxts.interop.xarray/src"]
        case PackageEnum.linalg:
            return ["packages/unxts.linalg/src"]
        case PackageEnum.parametric:
            return ["packages/unxts.parametric/src"]
        case _:
            assert_never(package)


@session(uv_groups=["lint"], uv_extras=["workspace"], reuse_venv=True)
@nox.parametrize("package", list(PackageEnum))
def pylint(s: nox.Session, /, package: PackageEnum) -> None:
    """Run PyLint."""
    s.run("pylint", *_parse_pylint_paths(package), *s.posargs)


# =============================================================================
# Testing


@session(uv_groups=["test"], uv_extras=["workspace"], reuse_venv=True)
def test(s: nox.Session, /) -> None:
    """Run the unit and regular tests."""
    for package in PackageEnum:
        s.notify(f"pytest(package={package.value!r})", posargs=s.posargs)
    # s.notify("pytest_benchmark", posargs=s.posargs)


def _parse_pytest_paths(package: PackageEnum, /) -> list[str]:  # noqa: C901
    # C901 as in ``_parse_pylint_paths``: a flat one-case-per-package lookup.
    # The canonical ``unxts.*`` namespace packages point only at their ``tests``
    # directory: pytest's namespace-package path insertion would otherwise let a
    # leaf like ``unxts/interop/xarray`` shadow the real ``xarray`` when it
    # collects the src doctests. Those doctests are exercised via the docs pages.
    # unxts.interop.gala also collects its ``src``: with
    # ``consider_namespace_packages`` pytest imports it as ``unxts.interop.gala``.
    match package:
        case PackageEnum.unxt:
            return ["README.md", "docs", "src/", "tests/"]
        case PackageEnum.unxt_api:
            return ["packages/unxt-api/"]
        case PackageEnum.unxt_hypothesis:
            return ["packages/unxt-hypothesis/"]
        case PackageEnum.api:
            return ["packages/unxts.api/tests"]
        case PackageEnum.hypothesis:
            return ["packages/unxts.hypothesis/tests"]
        case PackageEnum.interop_gala:
            return [
                "packages/unxts.interop.gala/src",
                "packages/unxts.interop.gala/tests",
                "-o",
                "consider_namespace_packages=true",
            ]
        case PackageEnum.interop_matplotlib:
            return ["packages/unxts.interop.matplotlib/tests"]
        case PackageEnum.interop_numpyro:
            return ["packages/unxts.interop.numpyro/tests"]
        case PackageEnum.interop_xarray:
            return ["packages/unxts.interop.xarray/tests"]
        case PackageEnum.linalg:
            return ["packages/unxts.linalg/tests"]
        case PackageEnum.parametric:
            return ["packages/unxts.parametric/tests"]
        case _:
            assert_never(package)


# ``test-all`` (not ``test``) because the ``workspace`` extra pulls in
# matplotlib via ``unxt[interop-mpl]``, so the matplotlib integration tests are
# collected and need ``pytest-mpl`` to register the ``mpl_image_compare`` marker.
#
# The ``workspace`` *group* as well as the same-named extra: the extra is
# published, so it deliberately omits the deprecated ``unxt-hypothesis`` shim
# (``pip install unxt[all]`` must not drag it in). Only the dev-only group
# lists every workspace member, and this session sweeps over all of
# ``PackageEnum`` -- including that shim, whose tests import it.
@session(uv_groups=["test-all", "workspace"], uv_extras=["workspace"], reuse_venv=True)
@nox.parametrize("package", list(PackageEnum))
def pytest(s: nox.Session, /, package: PackageEnum) -> None:
    """Run the unit and regular tests."""
    package_paths = _parse_pytest_paths(package)
    s.run("pytest", *package_paths, *s.posargs)


@session(uv_groups=["test"], reuse_venv=True)
def pytest_benchmark(s: nox.Session, /) -> None:
    """Run the benchmarks."""
    s.run("pytest", "tests/benchmark", "--codspeed", *s.posargs)


# =============================================================================
# Documentation


@session(uv_groups=["docs"], uv_extras=["workspace"], reuse_venv=True)
def docs(s: nox.Session, /) -> None:
    """Build the docs. Pass "--serve" to serve. Pass "-b linkcheck" to check links."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true", help="Serve after building")
    parser.add_argument(
        "-b", dest="builder", default="html", help="Build target (default: html)"
    )
    parser.add_argument("--offline", action="store_true", help="run in offline mode")
    parser.add_argument("--output-dir", dest="output_dir", default="_build")
    args, posargs = parser.parse_known_args(s.posargs)

    if args.builder != "html" and args.serve:
        s.error("Must not specify non-HTML builder with --serve")

    s.chdir("docs")

    # Generate custom intersphinx inventories
    s.run("python", "_static/generate_jaxtyping_inv.py")
    s.run("python", "_static/generate_equinox_inv.py")
    s.run("python", "_static/generate_quax_blocks_inv.py")

    # Convert jupytext markdown files to notebooks
    s.run(
        "jupytext",
        "--to",
        "notebook",
        "how-to/optimize-performance.md",
        "--output",
        "how-to/optimize-performance.ipynb",
    )

    if args.builder == "linkcheck":
        s.run("sphinx-build", "-b", "linkcheck", ".", "_build/linkcheck", *posargs)
        return

    shared_args = (
        "-n",  # nitpicky mode
        "-T",  # full tracebacks
        f"-b={args.builder}",
        f"-d={args.output_dir}/doctrees",
        "-D",
        "language=en",
        ".",
        f"{args.output_dir}/{args.builder}",
        *posargs,
    )

    if args.serve:
        s.run("sphinx-autobuild", *shared_args)
    else:
        s.run("sphinx-build", "--keep-going", *shared_args)


@session(uv_groups=["docs"], reuse_venv=True)
def build_api_docs(s: nox.Session, /) -> None:
    """Build (regenerate) API docs."""
    s.chdir("docs")
    s.run(
        "sphinx-apidoc",
        "-o",
        "reference/api/",
        "--module-first",
        "--no-toc",
        "--force",
        "../src/unxt",
    )


# =============================================================================
# Packaging


@session(uv_groups=["build"])
def build(s: nox.Session, /) -> None:
    """Build an SDist and wheel."""
    build_path = DIR.joinpath("build")
    if build_path.exists():
        shutil.rmtree(build_path)

    s.run("python", "-m", "build")


# =============================================================================

if __name__ == "__main__":
    nox.main()
