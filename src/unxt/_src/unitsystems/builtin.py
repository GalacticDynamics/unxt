"""Built-in unit systems."""

__all__ = (
    "DimensionlessUnitSystem",
    "LTMAUnitSystem",
    "LengthTimeMassAngleTemperatureUnitSystem",
    "dimensionless",
)

from dataclasses import dataclass
from typing import Annotated, Any, TypeAlias, final, override

import jax.tree_util as jtu
import wadler_lindig as wl
from astropy.units import UnitBase as AstropyUnitBase, dimensionless_unscaled

from . import builtin_dimensions as ud
from .base import AbstractUnitSystem, setstate_compat

Unit: TypeAlias = AstropyUnitBase


@jtu.register_static
@final
@dataclass(frozen=True, slots=True, repr=False)
class DimensionlessUnitSystem(AbstractUnitSystem):
    """A unit system with only dimensionless units.

    Prefer the ``dimensionless`` realization from `unxt.unitsystems`. Distinct
    instances compare equal by value:

    Examples
    --------
    >>> from unxt.unitsystems import DimensionlessUnitSystem
    >>> dims1 = DimensionlessUnitSystem()
    >>> dims2 = DimensionlessUnitSystem()
    >>> dims1 == dims2
    True

    """

    __setstate__ = setstate_compat

    #: The dimensionless unit.
    dimensionless: Annotated[Unit, ud.dimensionless] = dimensionless_unscaled

    @override
    def __pdoc__(self, **kwargs: Any) -> wl.AbstractDoc:
        """Render as ``DimensionlessUnitSystem()``, in every mode.

        The generic rendering would be ``unitsystem()`` -- correct, and it does
        round-trip, since ``unitsystem()`` returns this system -- but the class
        name reads better for the one system that has no units to show.
        """
        return wl.TextDoc("DimensionlessUnitSystem()")


#: The dimensionless unit system. This realization takes no configuration, so a
#: single shared instance is defined here alongside its class; the rest of the
#: realizations live in ``realizations.py``. Defining it here lets ``core.py``
#: reference it without importing ``realizations`` (which imports ``core``).
dimensionless = DimensionlessUnitSystem()


@jtu.register_static
@final
@dataclass(frozen=True, slots=True, repr=False)
class LTMAUnitSystem(AbstractUnitSystem):
    """Length, time, mass, angle unit system."""

    __setstate__ = setstate_compat

    #: Units for the length dimension.
    length: Annotated[Unit, ud.length]

    #: Units for the time dimension.
    time: Annotated[Unit, ud.time]

    #: Units for the mass dimension.
    mass: Annotated[Unit, ud.mass]

    #: Units for the angle 'dimension'.
    angle: Annotated[Unit, ud.angle]


@jtu.register_static
@final
@dataclass(frozen=True, slots=True, repr=False)
class LengthTimeMassAngleTemperatureUnitSystem(AbstractUnitSystem):
    """Length, time, mass, angle, temperature unit system.

    The class of the ``galactic`` and ``solarsystem`` realizations.

    Examples
    --------
    >>> import unxt as u
    >>> usys = u.unitsystem("kpc", "Myr", "Msun", "rad", "K")
    >>> isinstance(usys, u.unitsystems.LengthTimeMassAngleTemperatureUnitSystem)
    True
    >>> usys == u.unitsystems.galactic
    True

    """

    __setstate__ = setstate_compat

    #: Units for the length dimension.
    length: Annotated[Unit, ud.length]

    #: Units for the time dimension.
    time: Annotated[Unit, ud.time]

    #: Units for the mass dimension.
    mass: Annotated[Unit, ud.mass]

    #: Units for the angle 'dimension'.
    angle: Annotated[Unit, ud.angle]

    #: Units for the temperature dimension.
    temperature: Annotated[Unit, ud.temperature]


@jtu.register_static
@final
@dataclass(frozen=True, slots=True, repr=False)
class LengthMassTimeTemperatureUnitSystem(AbstractUnitSystem):
    """Length, mass, time, temperature unit system (e.g. Planck units).

    Registered so that this shape keeps its conventional field order instead of
    the alphabetical order a novel unit system would sort into. Prefer the
    ``planck`` realization from `unxt.unitsystems`.
    """

    __setstate__ = setstate_compat

    #: Units for the length dimension.
    length: Annotated[Unit, ud.length]

    #: Units for the mass dimension.
    mass: Annotated[Unit, ud.mass]

    #: Units for the time dimension.
    time: Annotated[Unit, ud.time]

    #: Units for the temperature dimension.
    temperature: Annotated[Unit, ud.temperature]


@jtu.register_static
@final
@dataclass(frozen=True, slots=True, repr=False)
class LengthMassTimeElectricalChargeUnitSystem(AbstractUnitSystem):
    """Length, mass, time, electrical-charge unit system (e.g. atomic units).

    Registered so that this shape keeps its conventional field order instead of
    the alphabetical order a novel unit system would sort into. Prefer the
    ``atomic`` realization from `unxt.unitsystems`.
    """

    __setstate__ = setstate_compat

    #: Units for the length dimension.
    length: Annotated[Unit, ud.length]

    #: Units for the mass dimension.
    mass: Annotated[Unit, ud.mass]

    #: Units for the time dimension.
    time: Annotated[Unit, ud.time]

    #: Units for the electrical-charge dimension.
    electrical_charge: Annotated[Unit, ud.charge]


@jtu.register_static
@final
@dataclass(frozen=True, slots=True, repr=False)
class SIUnitSystem(AbstractUnitSystem):
    """SI unit system + angles.

    Note: this is not part of the public API! Use the `si` instance (realization) from
    `unxt.unitsystems` instead.

    Examples
    --------
    >>> import unxt as u
    >>> from unxt._src.unitsystems.builtin import SIUnitSystem
    >>> usys = SIUnitSystem(
    ...     length=u.unit("meter"),
    ...     time=u.unit("second"),
    ...     mass=u.unit("kilogram"),
    ...     electric_current=u.unit("ampere"),
    ...     temperature=u.unit("Kelvin"),
    ...     amount=u.unit("mole"),
    ...     luminous_intensity=u.unit("candela"),
    ...     angle=u.unit("radian"),
    ... )
    >>> usys
    unitsystem(['m', 'kg', 's', 'mol', 'A', 'K', 'cd', 'rad'])

    """

    __setstate__ = setstate_compat

    # Base SI dimensions
    #: Units for the length dimension.
    length: Annotated[Unit, ud.length]

    #: Units for the mass dimension.
    mass: Annotated[Unit, ud.mass]

    #: Units for the time dimension.
    time: Annotated[Unit, ud.time]

    #: Units for the amount of substance dimension.
    amount: Annotated[Unit, ud.amount]

    #: Units for the electric current dimension.
    electric_current: Annotated[Unit, ud.current]

    #: Units for the temperature dimension.
    temperature: Annotated[Unit, ud.temperature]

    #: Units for the luminous intensity dimension.
    luminous_intensity: Annotated[Unit, ud.luminous_intensity]

    # + angles
    #: Units for the angle 'dimension'.
    angle: Annotated[Unit, ud.angle]
