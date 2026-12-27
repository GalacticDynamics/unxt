"""Let `jax.export` save functions that take or return a `QuantityMatrix`."""

__all__: tuple[str, ...] = ()

from typing import Any

from ._quantity_matrix import QuantityMatrix
from ._units_matrix import UnitsMatrix
from unxt._src.quantity.register_export import (
    register_export,
    unit_from_json,
    unit_to_json,
)


def _to_json(units: UnitsMatrix, /) -> dict[str, Any]:
    entries = [unit_to_json(x) for x in units._units.ravel()]
    return {"shape": units.shape, "units": entries}


def _from_json(obj: dict[str, Any], /) -> UnitsMatrix:
    entries = iter([unit_from_json(x) for x in obj["units"]])

    def build(shape: list[int]) -> Any:
        if not shape:
            return next(entries)
        return tuple(build(shape[1:]) for _ in range(shape[0]))

    return UnitsMatrix(build(obj["shape"]))


register_export(QuantityMatrix, _to_json, _from_json)
