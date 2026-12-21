"""Unitsystem compatibility."""

__all__ = (
    "convert_gala_unitsystem_to_unxt_unitsystem",
    "convert_unxt_unitsystem_to_gala_unitsystem",
)


from contextlib import suppress
from dataclasses import replace

import astropy.units as apyu
import gala.units
from astropy.units import UnitBase as AstropyUnit
from plum import conversion_method, convert, dispatch

from unxt.unitsystems import (
    AbstractUnitSystem,
    DimensionlessUnitSystem,
    dimensionless,
    galactic,
    solarsystem,
)


@dispatch
def unitsystem(value: gala.units.UnitSystem, /) -> AbstractUnitSystem:
    """Return a `gala.units.UnitSystem` as a `unxt.AbstractUnitSystem`.

    Examples
    --------
    >>> import unxt as u
    >>> import gala.units as gu
    >>> import astropy.units as apyu

    >>> usys = gu.UnitSystem(apyu.km, apyu.s, apyu.Msun, apyu.radian)

    >>> u.unitsystem(usys)
    unitsystem(['km', 's', 'solMass', 'rad'])

    A unit of K, A, cd or mol, such as a temperature, is kept:

    >>> u.unitsystem(gu.UnitSystem(apyu.kpc, apyu.Myr, apyu.Msun, apyu.rad, apyu.K))
    unitsystem(['kpc', 'Myr', 'solMass', 'rad', 'K'])

    A preferred unit that the base units compose exactly is kept as a named
    derived unit:

    >>> u.unitsystem(gu.UnitSystem(apyu.cm, apyu.s, apyu.g, apyu.rad, apyu.erg))
    unitsystem(['cm', 's', 'g', 'rad'], derived=['erg'])

    gala's ``galactic`` and ``solarsystem`` become unxt's unit systems of the
    same name:

    >>> u.unitsystem(gu.galactic) is u.unitsystems.galactic
    True

    gala unit systems carry no name, so a system is matched with gala's ``==``,
    which compares all its units. A hand-built ``UnitSystem(kpc, Myr, Msun, rad)``
    lacks the ``km / s`` that gala's ``galactic`` prefers for speeds, so it
    stays a four-unit system. gala's ``solarsystem`` has no units beyond its
    base units, so a hand-built ``UnitSystem(AU, yr, Msun, rad)`` is
    ``solarsystem``.

    """
    for named, out in (
        (gala.units.galactic, galactic),
        (gala.units.solarsystem, solarsystem),
    ):
        # gala's ``==`` raises if ``value`` has a unit ``named`` cannot look up
        # or compare, such as a temperature or a logarithmic unit.
        with suppress(ValueError, AttributeError):
            if value == named:
                return out
    registry = value._registry.values()  # noqa: SLF001
    out = unitsystem(*value._core_units, *filter(_is_extra_base, registry))  # noqa: SLF001
    # Other preferred units become named derived units where the base units
    # compose them exactly: erg next to cm, s and g, but not km / s next to kpc
    # and Myr.
    return replace(out, derived=tuple(x for x in registry if _is_label(out, x)))


def _is_label(usys: AbstractUnitSystem, x: AstropyUnit, /) -> bool:
    """Whether ``x`` is valid as a named derived unit of ``usys``."""
    # astropy raises AttributeError for the physical type of a logarithmic unit
    # gala wraps, e.g. dex(K).
    try:
        replace(usys, derived=(x,))
    except (ValueError, AttributeError):
        return False
    return True


# gala's core units are a length, time, mass and angle. Of the other units a
# gala system can hold, only units of these bases are kept.
_EXTRA_BASES = frozenset(map(apyu.Unit, ("K", "A", "cd", "mol")))


def _is_extra_base(x: AstropyUnit, /) -> bool:
    """Whether ``x`` is a unit (e.g. mK) of a base in `_EXTRA_BASES`."""
    d = x.decompose()
    # gala can wrap a logarithmic unit, e.g. dex(K), in a unit that decomposes
    # back to the logarithmic unit.
    return isinstance(d, AstropyUnit) and d.powers == [1] and d.bases[0] in _EXTRA_BASES


@dispatch
def unitsystem(_: gala.units.DimensionlessUnitSystem, /) -> DimensionlessUnitSystem:
    """Return a `gala.units.DimensionlessUnitSystem` as a `unxt.DimensionlessUnitSystem`.

    Examples
    --------
    >>> import unxt as u
    >>> from gala.units import DimensionlessUnitSystem

    >>> usys = DimensionlessUnitSystem()

    >>> u.unitsystem(usys)
    DimensionlessUnitSystem()

    """  # noqa: E501
    return dimensionless


# =============================================================================
# Convert


@conversion_method(type_from=gala.units.UnitSystem, type_to=AbstractUnitSystem)  # type: ignore[arg-type]
def convert_gala_unitsystem_to_unxt_unitsystem(
    usys: gala.units.UnitSystem, /
) -> AbstractUnitSystem:
    """Convert a `gala.units.UnitSystem` to a `unxt.AbstractUnitSystem`.

    This is a `plum.conversion_method` and is registered with `plum`'s
    dispatch table as a side effect of importing this module. Prefer calling
    `plum.convert(usys, AbstractUnitSystem)` over calling this function
    directly.

    Examples
    --------
    >>> import unxt as u
    >>> import gala.units as gu
    >>> import astropy.units as apyu

    >>> usys = gu.UnitSystem(apyu.km, apyu.s, apyu.Msun, apyu.radian)
    >>> usys
    <UnitSystem (km, s, solMass, rad)>

    >>> convert(usys, u.AbstractUnitSystem)
    unitsystem(['km', 's', 'solMass', 'rad'])

    """
    return unitsystem(usys)


@conversion_method(type_from=AbstractUnitSystem, type_to=gala.units.UnitSystem)  # type: ignore[arg-type]
def convert_unxt_unitsystem_to_gala_unitsystem(
    usys: AbstractUnitSystem, /
) -> gala.units.UnitSystem:
    """Convert a `unxt.AbstractUnitSystem` to a `gala.units.UnitSystem`.

    This is a `plum.conversion_method` and is registered with `plum`'s
    dispatch table as a side effect of importing this module. Prefer calling
    `plum.convert(usys, gala.units.UnitSystem)` over calling this function
    directly.

    Examples
    --------
    >>> import unxt as u
    >>> import gala.units as gu
    >>> import astropy.units as apyu
    >>> from plum import convert

    >>> usys = u.unitsystem(apyu.km, apyu.s, apyu.Msun, apyu.radian)
    >>> usys
    unitsystem(['km', 's', 'solMass', 'rad'])

    >>> convert(usys, gu.UnitSystem)
    <UnitSystem (km, s, solMass, rad)>

    unxt's ``galactic`` and ``solarsystem``, and any unxt system equal to them,
    become gala's systems of the same name, so the temperature unit is dropped.
    unxt's ``dimensionless`` becomes gala's ``dimensionless``.

    >>> convert(u.unitsystems.galactic, gu.UnitSystem) is gu.galactic
    True

    """
    if usys == galactic:
        return gala.units.galactic
    if usys == solarsystem:
        return gala.units.solarsystem
    if isinstance(usys, DimensionlessUnitSystem):
        return gala.units.dimensionless
    units = (*usys.base_units, *usys.derived)
    return gala.units.UnitSystem(*(convert(u, AstropyUnit) for u in units))
