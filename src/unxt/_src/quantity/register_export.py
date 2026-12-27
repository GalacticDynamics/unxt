"""Let `jax.export` save functions that take or return quantities.

`jax.export.Exported.serialize` stores the types of the arguments and results, so
JAX needs to know how to write down the unit of a quantity.
"""

__all__: tuple[str, ...] = ("register_export", "unit_from_json", "unit_to_json")

import json
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import jax
import jax.export
import numpy as np
import unxts.api as uapi
from astropy.units import CompositeUnit

from .angle import Angle
from .base import AbstractQuantity
from .quantity import Quantity


def unit_to_json(unit: Any, /) -> str | list[Any]:
    """Describe a unit exactly with JSON types.

    >>> import unxt as u
    >>> unit_to_json(u.unit("km / s"))
    'km / s'

    A string holds only some digits of a scale, so there the parts are listed:

    >>> unit_to_json(u.unit(3.0856775814913674e19 * u.unit("m")))
    [3.0856775814913675e+19, [['m', '1']]]

    """
    if uapi.unit(text := unit.to_string()) == unit:
        return text
    parts = zip(unit.bases, unit.powers, strict=True)
    return [float(unit.scale), [[b.to_string(), str(p)] for b, p in parts]]


def unit_from_json(obj: str | list[Any], /) -> Any:
    """Return the unit that `unit_to_json` described.

    >>> unit_from_json([2.5, [["m", "1"], ["s", "-1/2"]]])
    Unit("2.5 m / s(1/2)")

    """
    if isinstance(obj, str):
        return uapi.unit(obj)
    scale, parts = obj
    bases = [uapi.unit(b) for b, _ in parts]
    return CompositeUnit(scale, bases, [Fraction(p) for _, p in parts])


def register_export(
    cls: type[AbstractQuantity],
    /,
    to_json: Callable[[Any], Any] = unit_to_json,
    from_json: Callable[[Any], Any] = unit_from_json,
) -> None:
    """Register a quantity class whose only static field is its unit."""

    def serialize(auxdata: Any, /) -> bytes:
        # equinox also stores a marker for fields that are not set
        (unit,) = (a for a in auxdata if hasattr(a, "to_string"))
        return json.dumps(to_json(unit)).encode()

    def from_children(unit: Any, children: Any, /) -> Any:
        template = cls(np.zeros(getattr(unit, "shape", ())), unit)
        return jax.tree.unflatten(jax.tree.structure(template), children)

    jax.export.register_pytree_node_serialization(
        cls,
        serialized_name=f"unxt.{cls.__name__}",
        serialize_auxdata=serialize,
        deserialize_auxdata=lambda data: from_json(json.loads(data)),
        from_children=from_children,
    )


register_export(Quantity)
register_export(Angle)
