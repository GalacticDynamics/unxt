"""Unit conversion functions for xarray objects.

Copyright (c) 2023 Galactic Dynamics. All rights reserved.
"""

__all__ = (
    "attach_units",
    "extract_units",
    "extract_unit_attributes",
    "strip_units",
)

from collections.abc import Container, Hashable, Mapping
from typing import Any, Final

from plum import dispatch
from xarray import DataArray, Dataset, Variable

import unxt as u
from unxt.quantity import AllowValue, convert_to_quantity_value

# Name of the attribute used to store units
UNIT_ATTR: Final = "units"


#: Spellings of degrees that the CF conventions require for latitude and
#: longitude, and that astropy cannot parse.
_CF_DEGREES: Final = frozenset(
    f"{degree}{sep}{direction}"
    for degree in ("degree", "degrees")
    for sep, direction in (
        ("_", "north"),
        ("_", "east"),
        ("_", "N"),
        ("_", "E"),
        ("", "N"),
        ("", "E"),
    )
)


def _parse_unit_attr(name: Hashable, value: Any, /) -> u.AbstractUnit:
    """Parse a ``units`` attribute, naming the variable if that fails."""
    if isinstance(value, str) and value in _CF_DEGREES:
        return u.unit("deg")
    try:
        return u.unit(value)
    except (TypeError, ValueError) as e:
        where = "the data" if name is None else repr(name)
        msg = (
            f"cannot parse the {UNIT_ATTR!r} attribute {value!r} of {where}. Pass "
            "its unit to `quantify` to override the attribute, or None to skip it."
        )
        raise ValueError(msg) from e


def _array_attach_units(
    data: Any, /, unit: u.AbstractUnit | str | None
) -> u.Quantity | Any:
    """Attach units to array data.

    Parameters
    ----------
    data : array-like
        The data to attach units to.
    unit : AbstractUnit | str | None
        The unit to attach. If None, returns data unchanged.

    Returns
    -------
    Quantity | array-like
        If unit is not None, returns a Quantity. Otherwise returns data unchanged.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxts.interop.xarray._src.conversion import _array_attach_units

    >>> data = jnp.array([1.0, 2.0, 3.0])
    >>> q = _array_attach_units(data, "m")
    >>> q
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    >>> _array_attach_units(data, None) is data
    True

    Data that is already a Quantity cannot be re-quantified: attaching a unit
    to it raises `ValueError` naming the unit the data already carries, rather
    than the opaque "Cannot convert 'Quantity' to a value" `TypeError` that
    `unxt.Quantity` would otherwise raise.

    """
    if unit is None:
        return data

    if (existing := u.unit_of(data)) is not None:
        msg = (
            f"cannot attach unit '{unit}': the data is already a Quantity with "
            f"unit '{existing}'. Convert it with `unxt.uconvert` instead of "
            "re-quantifying."
        )
        raise ValueError(msg)

    # `_mk` is the unchecked constructor: it writes the fields, so neither field
    # converter runs. The theorem it asks for is that both are redundant *here*,
    # which holds because this line runs them itself. `convert_to_quantity_value`
    # is the value field's own converter -- xarray hands over NumPy, so it is
    # load-bearing and cannot be dropped, only hoisted -- and `u.unit` is the
    # unit field's, so the converter would re-dispatch it on its own output for
    # nothing. `Quantity` defines no `__check_init__` and is not an
    # `AbstractParametricQuantity`, so nothing else is skipped: 55us -> 39us.
    return u.Q._mk(value=convert_to_quantity_value(data), unit=u.unit(unit))  # noqa: SLF001


def _consume_unit_attrs(obj: DataArray | Dataset, /) -> None:
    """Drop the unit attribute wherever the data itself now carries the unit.

    Once a unit lives on the data as a `Quantity`, the ``units`` attribute is
    a stale duplicate: a later conversion would leave it contradicting the data
    (so plot labels and CF serialization report the pre-conversion unit), and it
    would make a second ``quantify()`` try to re-quantify a `Quantity`.

    The attribute is dropped only where the unit demonstrably survived onto the
    data. xarray coerces *dimension* coordinates back to plain index arrays,
    discarding the Quantity; there the attribute remains the only record of the
    unit and must be kept. Mutates ``obj`` in place -- callers pass an object
    they have just constructed.
    """

    def drop_if_carried(node: Any, /) -> None:
        """Drop the attr from one variable/coordinate if its data carries a unit."""
        if u.unit_of(node.data) is not None:
            node.attrs.pop(UNIT_ATTR, None)

    # A Dataset holds many data variables; a DataArray *is* the single one.
    # Branching explicitly (rather than unifying into one list) keeps the two
    # element types apart, so this needs no ``type: ignore``.
    if isinstance(obj, Dataset):
        for var in obj.data_vars.values():
            drop_if_carried(var)
    else:
        drop_if_carried(obj)

    for coord in obj.coords.values():
        drop_if_carried(coord)


@dispatch
def extract_unit_attributes(
    obj: DataArray, /, *, skip: Container[Hashable] = ()
) -> dict[Hashable, u.AbstractUnit | None]:
    """Extract unit attributes from a DataArray.

    Parameters
    ----------
    obj : DataArray
        The DataArray to extract unit attributes from.
    skip : Container[Hashable], optional
        Names whose attribute is not read.

    Returns
    -------
    dict[Hashable, AbstractUnit | None]
        Mapping of variable names to normalized unit objects.
        The DataArray's own data units are stored under the ``None`` key.

    Examples
    --------
    >>> import xarray as xr
    >>> from unxts.interop.xarray._src.conversion import extract_unit_attributes

    >>> da = xr.DataArray([1.0, 2.0], dims=["x"], attrs={"units": "m"})
    >>> extract_unit_attributes(da)
    {None: Unit("m")}

    """
    units: dict[Hashable, u.AbstractUnit | None] = {}

    # For DataArray, use None as the key for the data variable
    if None not in skip and (v := obj.attrs.get(UNIT_ATTR)) is not None:
        units[None] = _parse_unit_attr(None, v)

    # Extract from coordinates
    for name, coord in obj.coords.items():
        if name not in skip and (v := coord.attrs.get(UNIT_ATTR)) is not None:
            units[name] = _parse_unit_attr(name, v)

    return units


@dispatch
def extract_unit_attributes(
    obj: Dataset, /, *, skip: Container[Hashable] = ()
) -> dict[Hashable, u.AbstractUnit | None]:
    """Extract unit attributes from a Dataset.

    Parameters
    ----------
    obj : Dataset
        The Dataset to extract unit attributes from.
    skip : Container[Hashable], optional
        Names whose attribute is not read.

    Returns
    -------
    dict[Hashable, AbstractUnit | None]
        Mapping of variable names to normalized unit objects.

    Examples
    --------
    >>> import xarray as xr
    >>> from unxts.interop.xarray._src.conversion import extract_unit_attributes

    >>> ds = xr.Dataset({"a": ("x", [1, 2], {"units": "m"}), "b": ("y", [3, 4])})
    >>> extract_unit_attributes(ds)
    {'a': Unit("m")}

    """
    units: dict[Hashable, u.AbstractUnit | None] = {}

    # Extract from all variables (data and coords)
    for name, var in obj.variables.items():
        if name not in skip and (v := var.attrs.get(UNIT_ATTR)) is not None:
            units[name] = _parse_unit_attr(name, v)

    return units


@dispatch
def extract_unit_attributes(obj: object, /, **_: Any) -> dict:
    msg = f"Cannot extract unit attributes from type: {type(obj)}"
    raise TypeError(msg)


@dispatch
def extract_units(obj: DataArray, /) -> dict[Hashable, u.AbstractUnit | None]:
    """Extract units from Quantities in a DataArray.

    Parameters
    ----------
    obj : DataArray
        The DataArray to extract units from.

    Returns
    -------
    dict[Hashable, AbstractUnit | None]
        Mapping of variable names to their units.
        The DataArray's own data units are stored under the ``None`` key.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import xarray as xr
    >>> import unxt as u
    >>> from unxts.interop.xarray._src.conversion import extract_units

    >>> q = u.Q([1.0, 2.0], "m")
    >>> da = xr.DataArray(q, dims=["x"])
    >>> units = extract_units(da)
    >>> units[None]
    Unit("m")

    """
    units: dict[Hashable, u.AbstractUnit | None] = {}

    # Extract from data
    if (unit := u.unit_of(obj.data)) is not None:
        units[None] = unit

    # Extract from coordinates
    for name, coord in obj.coords.items():
        if (unit := u.unit_of(coord.data)) is not None:
            units[name] = unit

    return units


@dispatch
def extract_units(obj: Dataset, /) -> dict[Hashable, u.AbstractUnit | None]:
    """Extract units from Quantities in a Dataset.

    Parameters
    ----------
    obj : Dataset
        The Dataset to extract units from.

    Returns
    -------
    dict[Hashable, AbstractUnit | None]
        Mapping of variable names to their units.

    """
    units: dict[Hashable, u.AbstractUnit | None] = {}

    # Extract from all variables
    for name, var in obj.variables.items():
        if (unit := u.unit_of(var.data)) is not None:
            units[name] = unit

    return units


@dispatch
def extract_units(obj: object, /) -> dict:
    msg = f"Cannot extract units from type: {type(obj)}"
    raise TypeError(msg)


#: What a unit mapping is allowed to carry as a value.
_UNIT_VALUE_TYPES: Final = (u.AbstractUnit, str, type(None))


def _validate_units(
    units: "Mapping[Hashable, Any]", valid_names: "set[Any]", obj_kind: str
) -> None:
    """Reject a unit mapping with unknown names or non-unit values.

    *Names*: without this, a typo in a ``**unit_kwargs`` name (e.g.
    ``quantify(temperatrue="K")``) is silently dropped by ``units.get(name)``,
    leaving the data unquantified with no error or warning.

    *Values*: this replaces what the parametrized
    ``Mapping[Hashable, AbstractUnit | str | None]`` annotation used to do at
    dispatch time. That annotation made the whole ``attach_units`` plum function
    non-faithful -- disabling its method caching -- and its failure mode was to
    fall through to the ``object`` overload, whose message blames the *object*'s
    type rather than naming the offending unit value.
    """
    # Sort so the message is deterministic: `units` insertion order follows the
    # accessor's ``set(...)`` iteration, which is not stable across processes.
    unknown = sorted(repr(k) for k in units if k not in valid_names)
    if unknown:
        # ``None`` is the DataArray's own-data key; render it explicitly so the
        # message stays helpful (and non-empty) when there are no other names.
        names = ("None (the data)" if n is None else repr(n) for n in valid_names)
        valid = ", ".join(sorted(names)) or "(none)"
        msg = (
            f"got unit(s) for name(s) not in the {obj_kind}: {', '.join(unknown)}. "
            f"Valid names: {valid}."
        )
        raise ValueError(msg)

    bad = sorted(
        f"{'None (the data)' if k is None else repr(k)} -> {type(v).__name__}"
        for k, v in units.items()
        if not isinstance(v, _UNIT_VALUE_TYPES)
    )
    if bad:
        msg = (
            f"unit values must be a unit, a unit string, or None; got {', '.join(bad)}."
        )
        raise TypeError(msg)


def _can_hold_quantity(obj: DataArray | Dataset, name: Hashable, /) -> bool:
    """Whether a coordinate can hold a `Quantity`.

    One that backs an index (a *dimension* coordinate, or a level of a stacked
    one) cannot: xarray builds the index by coercing to a plain array. Skipping
    it is the same outcome xarray would reach anyway, but chosen here rather than
    left to `Quantity.__array__` to discard silently. See "Dimension Coordinates
    Cannot Hold Quantities" in the guide.
    """
    return obj.coords[name].dims != (name,) and name not in obj.xindexes


def _with_data(
    variables: Mapping[Hashable, Any], new: Mapping[Hashable, Any], /
) -> dict[Hashable, Variable]:
    """Return the variables named in ``new``, with that data.

    ``Variable.copy`` keeps the encoding, and copies the attributes, which
    `_consume_unit_attrs` relies on: it must not change the caller's object.
    """
    return {
        name: variables[name].variable.copy(deep=False, data=data)
        for name, data in new.items()
    }


def _replace_dataset(obj: Dataset, new: Mapping[Hashable, Any], /) -> Dataset:
    """Return a copy of ``obj`` with the data in ``new``, keeping its indexes."""
    variables = _with_data(obj, new)
    coords = {k: v for k, v in variables.items() if k in obj.coords}
    data_vars = {k: v for k, v in variables.items() if k not in obj.coords}
    return obj.copy(deep=False).assign_coords(coords).assign(data_vars)


@dispatch
def attach_units(obj: DataArray, units: Mapping) -> DataArray:
    """Attach units to a DataArray's variables.

    Parameters
    ----------
    obj : DataArray
        The DataArray to attach units to.
    units : Mapping[Hashable, AbstractUnit | str | None]
        Mapping of variable names to units.
        Use ``None`` as the key to attach units to the DataArray's own data.

    Returns
    -------
    DataArray
        New DataArray with units attached as Quantities.

    Examples
    --------
    >>> import xarray as xr
    >>> from unxts.interop.xarray._src.conversion import attach_units

    >>> da = xr.DataArray([1.0, 2.0], dims=["x"])
    >>> quantified = attach_units(da, {None: "m"})
    >>> quantified.data
    Quantity(Array([1., 2.], dtype=float32), unit='m')

    The consumed ``units`` attribute does not survive onto the result:

    >>> da = xr.DataArray([1.0, 2.0], dims=["x"], attrs={"units": "m"})
    >>> attach_units(da, {None: "m"}).attrs
    {}

    """
    _validate_units(units, {None} | set(obj.coords), "DataArray")

    new = {
        name: _array_attach_units(obj.coords[name].data, unit)
        for name, unit in units.items()
        if name is not None and _can_hold_quantity(obj, name)
    }
    # The None key is the DataArray's own data.
    data = _array_attach_units(obj.data, units.get(None))
    result = obj.copy(deep=False, data=data).assign_coords(_with_data(obj.coords, new))
    _consume_unit_attrs(result)
    return result


@dispatch
def attach_units(obj: Dataset, units: Mapping) -> Dataset:
    """Attach units to a Dataset's variables.

    Parameters
    ----------
    obj : Dataset
        The Dataset to attach units to.
    units : Mapping[Hashable, AbstractUnit | str | None]
        Mapping of variable names to units.

    Returns
    -------
    Dataset
        New Dataset with units attached as Quantities.

    """
    _validate_units(units, set(obj.data_vars) | set(obj.coords), "Dataset")

    new = {
        name: _array_attach_units(obj[name].data, unit)
        for name, unit in units.items()
        if name in obj.data_vars or _can_hold_quantity(obj, name)
    }
    result = _replace_dataset(obj, new)
    _consume_unit_attrs(result)
    return result


@dispatch
def attach_units(obj: object, units: Mapping) -> object:
    msg = f"Cannot attach units to type: {type(obj)}"
    raise TypeError(msg)


@dispatch
def strip_units(obj: DataArray) -> DataArray:
    """Strip units from a DataArray, converting Quantities to plain arrays.

    Parameters
    ----------
    obj : DataArray
        The DataArray to strip units from.

    Returns
    -------
    DataArray
        New DataArray with plain arrays instead of Quantities.

    Examples
    --------
    >>> import xarray as xr
    >>> import unxt as u
    >>> from unxts.interop.xarray._src.conversion import strip_units

    >>> q = u.Q([1.0, 2.0], "m")
    >>> da = xr.DataArray(q, dims=["x"])
    >>> stripped = strip_units(da)
    >>> stripped.data
    Array([1., 2.], dtype=float32)

    """
    new = {
        name: u.ustrip(AllowValue, obj.coords[name].data)
        for name in dict(extract_units(obj))
        if name is not None
    }
    data = u.ustrip(AllowValue, obj.data)
    return obj.copy(deep=False, data=data).assign_coords(_with_data(obj.coords, new))


@dispatch
def strip_units(obj: Dataset) -> Dataset:
    """Strip units from a Dataset, converting Quantities to plain arrays.

    Parameters
    ----------
    obj : Dataset
        The Dataset to strip units from.

    Returns
    -------
    Dataset
        New Dataset with plain arrays instead of Quantities.

    """
    new = {
        name: u.ustrip(AllowValue, obj[name].data) for name in dict(extract_units(obj))
    }
    return _replace_dataset(obj, new)


@dispatch
def strip_units(obj: object) -> object:
    msg = f"Cannot strip units from type: {type(obj)}"
    raise TypeError(msg)
