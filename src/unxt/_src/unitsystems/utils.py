"""Unit system utils."""

__all__: tuple[str, ...] = ()

import re
from typing import Any

from plum import dispatch

from unxt._src.dimensions import name_of
from unxt.dims import AbstractDimension, dimension_of
from unxt.units import AbstractUnit

# ------------------------------------

#: Spell out the punctuation of an unknown dimension's powers (``pix-1``,
#: ``pix1.5``, ``pix1/5``) so distinct powers keep distinct field names.
_POWER_SYMBOLS = str.maketrans({" ": "_", "-": "_neg", ".": "_pt", "/": "_over"})


@dispatch.abstract
def parse_dimlike_name(pt: Any, /) -> str:
    """Get the dimension name from the object."""
    raise NotImplementedError  # pragma: no cover


@dispatch
def parse_dimlike_name(pt: str, /) -> str:
    """Return the dimension name.

    Note that this does not check for the existence of that dimension.

    Examples
    --------
    >>> from unxt._src.unitsystems.utils import parse_dimlike_name

    >>> parse_dimlike_name("length")
    'length'

    >>> parse_dimlike_name("not real")
    'not_real'

    >>> try:
    ...     parse_dimlike_name("*62")
    ... except ValueError as e:
    ...     print(e)
    Input contains characters other than letters, digits, '_' and spaces

    """
    if re.search(r"[^a-zA-Z0-9_ ]", pt):
        msg = "Input contains characters other than letters, digits, '_' and spaces"
        raise ValueError(msg)

    return pt.replace(" ", "_")


@dispatch
def parse_dimlike_name(pt: AbstractDimension, /) -> str:
    """Return the dimension name from a dimension.

    Examples
    --------
    >>> import unxt as u
    >>> from unxt._src.unitsystems.utils import parse_dimlike_name

    >>> parse_dimlike_name(u.dimension("length"))
    'length'

    >>> parse_dimlike_name(u.dimension("speed"))
    'speed'

    astropy names every dimension it does not recognize ``unknown``, so its
    irreducible units are spelled out to keep two such dimensions apart:

    >>> parse_dimlike_name(u.dimension_of(u.unit("pix")))
    'unknown_pix'

    >>> parse_dimlike_name(u.dimension_of(u.unit("Fr")))  # electrical charge (ESU)
    'electrical_charge_ESU'

    """
    # A dimension can carry several equivalent physical-type aliases (e.g.
    # ``speed`` / ``velocity``), held in an unordered ``_physical_type``. Pick
    # the alphabetically-first alias so the name -- and hence the field order
    # and class identity of any dynamically generated unit system -- is
    # deterministic across runs and ``PYTHONHASHSEED`` (``min`` also happens to
    # yield ``"speed"`` over ``"velocity"``).
    name = min(pt._physical_type)  # noqa: SLF001
    if name == "unknown":
        name += "_" + name_of(pt).translate(_POWER_SYMBOLS)
    # Some names have characters a field name cannot, e.g. astropy's
    # "electrical charge (ESU)", or a custom unit's name.
    return parse_dimlike_name(re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_"))


@dispatch
def parse_dimlike_name(pt: AbstractUnit, /) -> str:
    """Return the dimension name from a unit.

    Examples
    --------
    >>> import unxt as u
    >>> from unxt._src.unitsystems.utils import parse_dimlike_name

    >>> parse_dimlike_name(u.unit("km"))
    'length'

    """
    return parse_dimlike_name(dimension_of(pt))
