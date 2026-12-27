"""Test the `unxt.unitsystems` module."""

import copy
import dataclasses
import itertools
import pickle
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated

import astropy.units as apyu
import numpy as np
import pytest
from astropy import constants as const
from astropy.constants import G as const_G  # noqa: N811

import unxt as u
import unxt.unitsystems as usx
from unxt import dimension, unit, unitsystems
from unxt._src.unitsystems import base as us_base
from unxt._src.unitsystems.utils import parse_dimlike_name
from unxt.unitsystems import (
    NAMED_UNIT_SYSTEMS,
    AbstractUnitSystem,
    AbstractUSysFlag,
    DimensionlessUnitSystem,
    DynamicalSimUSysFlag,
    StandardUSysFlag,
    cgs,
    dimensionless,
    equivalent,
    galactic,
    planck,
    si,
    solarsystem,
    unitsystem,
)


@pytest.fixture
def clean_unitsystems_registry(monkeypatch):
    clean_registry = {}
    monkeypatch.setattr(
        "unxt._src.unitsystems.base._UNITSYSTEMS_REGISTRY", clean_registry
    )
    return clean_registry


# ===================================================================


def test_unitsystem_from_() -> None:
    """Test the `unxt.AbstractUnitSystem.from_`."""
    usys = unitsystem(5 * apyu.kpc, 50 * apyu.Myr, 1e5 * apyu.Msun, "rad")
    assert np.isclose((8 * apyu.Myr).decompose(usys).value, 8 / 50)


def test_unitsystem_unknown_name_raises_clear_error() -> None:
    """A single string that is not a registered system name errors clearly.

    ``unitsystem("m")`` looks up a *named* system (like ``"galactic"``); "m" is a
    unit, not a system name, so it must raise a helpful ``ValueError`` -- not a
    bare ``KeyError: 'm'`` -- that names the registered systems and points to the
    unit path (``unitsystem(unit(...))``).
    """
    with pytest.raises(ValueError, match="not a registered unit system") as exc_info:
        unitsystem("m")

    msg = str(exc_info.value)
    # The message lists every registered system so the user can self-correct.
    # Derive the expected names from the registry so the test tracks add/remove
    # /rename of systems rather than a hard-coded list that can silently rot.
    assert NAMED_UNIT_SYSTEMS  # guard: an empty registry would vacuously pass
    for name in NAMED_UNIT_SYSTEMS:
        assert name in msg, f"{name!r} missing from the error message"
    # ... and points at the unit path for the likely intent. Match the specific
    # hint, not a bare "unit" (which also occurs in "unit system").
    assert "If you meant a unit" in msg
    assert "unxt.unit(" in msg


def test_unitsystem_known_name_still_resolves() -> None:
    """Registered names still resolve (regression guard for the error path)."""
    assert unitsystem("galactic") == galactic


def test_no_arg_unitsystem_is_dimensionless() -> None:
    """``unitsystem()`` with no arguments is the dimensionless system.

    Previously it built a base-unit-less ``UnitSystem()`` that was **not**
    ``dimensionless`` and, worse, answered every derived-dimension lookup with a
    silent SI default (``unitsystem()["length"] == Unit("m")``). It now returns
    the ``dimensionless`` singleton, matching ``unitsystem(None)`` and
    ``unitsystem([])``, which already did.
    """
    usys = unitsystem()

    assert usys is dimensionless
    assert type(usys) is DimensionlessUnitSystem
    assert usys == dimensionless
    # Whatever ``dimensionless`` reports for base_units, the no-arg call agrees.
    assert usys.base_units == dimensionless.base_units

    # It must agree with the other empty spellings.
    assert unitsystem() is unitsystem(None)
    assert unitsystem() is unitsystem([])

    # A derived-dimension lookup must NOT silently return an SI unit -- the empty
    # system defines no length, so this raises just as ``dimensionless`` does
    # (see ``TestDimensionlessUnitSystem.test_getitem``).
    with pytest.raises(apyu.UnitConversionError):
        _ = usys["length"]


def test_unitsystem_from_list_of_units_builds_system() -> None:
    """A list/tuple of units builds a system from those units.

    A single-element list must not be mistaken for a named-system lookup
    (regression: ``unitsystem(["km"])`` used to unpack to ``unitsystem("km")``
    and raise).
    """
    usys = unitsystem(["km"])
    assert usys["length"] == unit("km")
    assert usys == unitsystem([unit("km")])

    # a multi-element list agrees with the variadic form
    assert unitsystem(["kpc", "Myr", "solMass", "rad"]) == unitsystem(
        "kpc", "Myr", "solMass", "rad"
    )


def test_unitsystem_identity_is_order_independent() -> None:
    """Set-like identity: the same units in any order give the same system.

    Results are equal and same-type; built-in shapes keep conventional order.
    """
    a = unitsystem("m", "s")
    b = unitsystem("s", "m")
    assert a == b
    assert type(a) is type(b)

    # built-in systems are matched by dimension set and keep their conventional
    # field order regardless of input order
    g1 = unitsystem("kpc", "Myr", "solMass", "rad", "K")
    g2 = unitsystem("Myr", "K", "rad", "kpc", "solMass")
    assert g1 == g2
    assert type(g1) is type(g2)
    assert g1 == galactic
    assert isinstance(g1, unitsystems.LengthTimeMassAngleTemperatureUnitSystem)
    # conventional field order (length, time, mass, angle, temperature) is kept
    assert g2.base_dimensions == galactic.base_dimensions


def test_natural_shape_construction_preserves_conventional_order() -> None:
    """Natural-system shapes keep conventional order for user construction.

    A shape like (length, mass, time, temperature) uses the pre-registered class
    in conventional order, not the alphabetical order a novel shape would sort
    into -- and is order-independent.
    """
    usys = unitsystem("m", "kg", "s", "K")
    assert type(usys) is type(planck)
    assert usys.base_dimensions == planck.base_dimensions
    assert unitsystem("K", "s", "m", "kg") == usys


def test_compare() -> None:
    """Test the `unxt.AbstractUnitSystem.compare` method."""
    usys1 = unitsystem("kpc", "Myr", "radian", "Msun", "K")
    usys1_clone = unitsystem("kpc", "Myr", "radian", "Msun", "K")

    usys2 = unitsystem("kpc", "Myr", "radian", "Msun", "mK")
    usys3 = unitsystem("kpc", "Myr", "radian", "kg", "K")

    assert usys1 == usys1_clone
    assert usys1_clone == usys1

    assert usys1 != usys2
    assert usys2 != usys1

    assert usys1 != usys3
    assert usys3 != usys1


def test_regression_dimension_aliases_spaces() -> None:
    usys = unitsystem("kpc", "Myr", "radian", "Msun")
    assert usys["angular speed"] == usys["angular velocity"]


def test_getitem_resolves_every_base_dimension() -> None:
    """``usys[dim]`` must resolve for every base dimension of every realization.

    Regression: ``__getitem__`` recomputed the field name from the dimension via
    astropy's first physical-type alias, which does not match the field names
    declared on ``SIUnitSystem`` (e.g. dimension ``current``
    -> astropy alias ``electrical_current`` vs. field ``electric_current``), so
    looking up those dimensions raised ``AttributeError``.
    """
    for usys in (si, cgs, galactic, solarsystem, dimensionless):
        for dim, field in zip(
            usys.base_dimensions, usys._base_field_names, strict=True
        ):
            assert usys[dim] is getattr(usys, field)


def test_uconvert_to_realization_all_base_dimensions() -> None:
    """``uconvert``/``ustrip`` to a realization work for every base dimension.

    The dimensions whose astropy alias differs from the declared field name
    (SI current/amount) previously raised
    ``AttributeError`` from the ``__getitem__`` path.

    Expected units are read from the realization's *attributes*, never via
    ``__getitem__`` -- that is the path under test, so using it to compute the
    expected value would let the assertions pass vacuously.
    """
    assert u.uconvert(si, u.Q(3.0, "mA")).unit == si.electric_current
    assert u.uconvert(si, u.Q(1.0, "mmol")).unit == si.amount

    # ``ustrip`` resolves the unit through the same ``__getitem__`` path.
    assert np.isclose(u.ustrip(si, u.Q(3.0, "mA")), 0.003)


def test_pickle(tmpdir: Path) -> None:
    """Test pickling and unpickling a `unxt.AbstractUnitSystem`."""
    usys = unitsystem("kpc", "Myr", "radian", "Msun")

    path = tmpdir / "test.pkl"
    with path.open(mode="wb") as f:
        pickle.dump(usys, f)

    with path.open(mode="rb") as f:
        usys2 = pickle.load(f)  # noqa: S301

    assert usys == usys2


def test_non_frozen(clean_unitsystems_registry):
    # Passes
    class NoFrozen1(AbstractUnitSystem):
        pass

    clean_unitsystems_registry.clear()

    # Fails
    with pytest.raises(TypeError, match="cannot inherit non-frozen"):

        @dataclass(slots=False)
        class NoFrozen2(AbstractUnitSystem):
            pass

    clean_unitsystems_registry.clear()

    # Passes
    @dataclass(frozen=True, slots=True)
    class NoFrozen3(AbstractUnitSystem):
        pass


@pytest.mark.usefixtures("clean_unitsystems_registry")
def test_non_unit_fields():
    """Test that non-Unit fields are skipped."""

    @dataclass(frozen=True, slots=True)
    class SomeNoneUnitFields(AbstractUnitSystem):
        a: Annotated[apyu.Unit, dimension("length")]
        b: int

    assert SomeNoneUnitFields._base_field_names == ("a",)


@pytest.mark.usefixtures("clean_unitsystems_registry")
def test_wrong_annotation():
    """Test that non-Unit fields are skipped."""
    # No dimension annotation
    with pytest.raises(
        TypeError, match="Field 'a' must be an Annotated with a dimension"
    ):

        @dataclass(frozen=True, slots=True)
        class BadAnnotations(AbstractUnitSystem):
            a: Annotated[apyu.Unit, "no dimension annotation"]

    # Too many dimension annotations
    match = "Field 'a' must be an Annotated with only one dimension"
    with pytest.raises(TypeError, match=match):

        @dataclass(frozen=True, slots=True)
        class BadAnnotations(AbstractUnitSystem):
            a: Annotated[apyu.Unit, dimension("length"), dimension("time")]


def test_unitsystem_already_registered():
    """Test that a unit system can only be registered once."""

    class MyUnitSystem(AbstractUnitSystem):
        absement: Annotated[apyu.Unit, dimension("absement")]
        time: Annotated[apyu.Unit, dimension("time")]

    assert MyUnitSystem._base_dimensions in unitsystems.UNITSYSTEMS_REGISTRY

    with pytest.raises(ValueError, match="already exists"):

        class MyUnitSystem(AbstractUnitSystem):
            absement: Annotated[apyu.Unit, dimension("absement")]
            time: Annotated[apyu.Unit, dimension("time")]

    # Clean up custom unit system from the registry. Access through ``us_base``
    # (not import-time bindings) so this stays consistent with the
    # fixture-aware access used elsewhere.
    del us_base._UNITSYSTEMS_REGISTRY[MyUnitSystem._base_dimensions]


@pytest.mark.usefixtures("clean_unitsystems_registry")
def test_unitsystem_same_dimension_set_different_order_rejected():
    """A dimension *set* maps to a single class, regardless of field order.

    Two classes spanning the same dimensions but declaring them in a different
    order would leave the by-set index (and thus ``unitsystem(*units)``) to
    resolve by registration order; registration rejects the second one instead.
    """

    @dataclass(frozen=True, slots=True)
    class LengthTime(AbstractUnitSystem):
        length: Annotated[apyu.Unit, dimension("length")]
        time: Annotated[apyu.Unit, dimension("time")]

    with pytest.raises(ValueError, match="maps to a single unit-system class"):

        @dataclass(frozen=True, slots=True)
        class TimeLength(AbstractUnitSystem):
            time: Annotated[apyu.Unit, dimension("time")]
            length: Annotated[apyu.Unit, dimension("length")]

    # The rejected class left no partial entry; the dimension set still resolves
    # to the first (only) class registered for it. Reference the live registry
    # via the module so the fixture's monkeypatched copy is seen (a top-level
    # ``from ... import`` name would be bound to the original dict).
    assert (dimension("time"), dimension("length")) not in us_base._UNITSYSTEMS_REGISTRY
    assert LengthTime._base_dimensions in us_base._UNITSYSTEMS_REGISTRY
    assert us_base.registered_unitsystem(LengthTime._base_dimensions) is LengthTime


@pytest.mark.usefixtures("clean_unitsystems_registry")
def test_construction_consults_isolated_registry():
    """``unitsystem(...)`` reads the fixture-isolated registry, not the real one.

    Regression: ``core`` bound the by-dimension-set lookup at import, so a
    fixture that rebound only the ``base`` module's name left construction
    consulting the original registry while registration wrote to the isolated
    one. Register a class under the fixture, then build its dimension set:
    ``unitsystem`` can only return *that* class if lookup and registration share
    the isolated dict.
    """

    @dataclass(frozen=True, slots=True)
    class IsolatedLengthTime(AbstractUnitSystem):
        length: Annotated[apyu.Unit, dimension("length")]
        time: Annotated[apyu.Unit, dimension("time")]

    built = unitsystem("m", "s")
    assert type(built) is IsolatedLengthTime
    assert built["length"] == unit("m")
    assert built["time"] == unit("s")


@pytest.mark.usefixtures("clean_unitsystems_registry")
def test_distinct_slotted_class_cannot_overwrite_registration():
    """A distinct ``__slots__`` class must not clobber a same-dimensions entry.

    Regression: the duplicate-registration guard once exempted *any* class with
    ``__slots__`` in its ``__dict__`` -- a stand-in for "the dataclass slots
    rebuild" -- so an unrelated class that merely declared ``__slots__`` in its
    body silently overwrote the incumbent. The guard now admits only the
    genuine rebuild (shared annotation identity).
    """

    class LengthTime(AbstractUnitSystem):
        length: Annotated[apyu.Unit, dimension("length")]
        time: Annotated[apyu.Unit, dimension("time")]

    with pytest.raises(ValueError, match="already exists"):

        class Impostor(AbstractUnitSystem):
            __slots__ = ("length", "time")
            length: Annotated[apyu.Unit, dimension("length")]
            time: Annotated[apyu.Unit, dimension("time")]

    # The incumbent is untouched; the impostor left no entry in the registry.
    dims = LengthTime._base_dimensions
    assert us_base._UNITSYSTEMS_REGISTRY[dims] is LengthTime
    assert us_base.registered_unitsystem(dims) is LengthTime


def test_units_of_distinct_unknown_dimensions():
    """Two units that astropy both calls ``unknown`` still get one field each."""
    usys = unitsystem("kpc", "pix", "ct")
    assert usys.base_units == (unit("kpc"), unit("ct"), unit("pix"))
    assert usys[u.dimension_of(unit("pix"))] == unit("pix")
    assert unitsystem("ct", "kpc", "pix") == usys
    # The name follows the dimension, not how its unit is spelled.
    for spelling in ("pix", "Mpix", "2 pix"):
        assert parse_dimlike_name(unit(spelling)) == "unknown_pix"
    # Powers that differ only in their punctuation stay apart.
    assert len(unitsystem("pix(3/2) ct(1/10)", "pix(1/5) ct(1/10)")) == 2


@pytest.mark.parametrize("esu_or_emu", ["Fr", "statA", "abC", "Bi"])
def test_units_of_esu_and_emu_dimensions(esu_or_emu):
    """A unit of an ESU or EMU dimension, whose astropy name has parentheses."""
    usys = unitsystem("kpc", esu_or_emu)
    assert usys[u.dimension_of(unit(esu_or_emu))] == unit(esu_or_emu)


def test_parse_dimlike_name_is_deterministic_for_multialias_dimensions():
    """A dimension with several physical-type aliases resolves to a stable name.

    ``speed`` carries both ``"speed"`` and ``"velocity"`` in an unordered
    ``_physical_type``; picking the alphabetically-first alias keeps the name --
    and hence any dynamically generated unit-system's field order and class
    identity -- independent of set iteration order / ``PYTHONHASHSEED``.
    """
    speed = dimension("speed")
    assert parse_dimlike_name(speed) == "speed"
    assert parse_dimlike_name(speed) == min(speed._physical_type)

    # The generated class identity is order-independent for a speed-bearing set.
    assert type(unitsystem("km", "km/s")) is type(unitsystem("km/s", "km"))


class TestDimensionlessUnitSystem:
    """Test `unxt.unitsystems.DimensionlessUnitSystem`."""

    def test_getitem(self) -> None:
        """Test :meth:`unxt.unitsystems.DimensionlessUnitSystem.__getitem__`."""
        assert dimensionless["dimensionless"] == apyu.one

        with pytest.raises(apyu.UnitConversionError):
            _ = dimensionless["length"]

    def test_decompose(self) -> None:
        """Test that dimensionless unitsystem can be decomposed."""
        with pytest.raises(ValueError, match="can not be decomposed into"):
            (15 * apyu.kpc).decompose(dimensionless)

    def test_str(self) -> None:
        """Test that the string representation is correct."""
        assert str(dimensionless) == "DimensionlessUnitSystem()"


def test_dimensionless_value_equality():
    """A freshly-built dimensionless system equals the ``dimensionless`` realization."""
    assert DimensionlessUnitSystem() == dimensionless


def test_building_system_does_not_mutate_realizations():
    """Building a system must never mutate the global si/cgs/dimensionless.

    Regression test: the built-in realizations were ``SingletonMixin`` frozen
    dataclasses, so constructing any SI/CGS/dimensionless-dimensioned system via
    the public ``unitsystem(...)`` API ran ``__init__`` on the cached singleton
    and overwrote its fields process-wide.
    """
    si_before = unitsystems.si.base_units
    cgs_before = unitsystems.cgs.base_units
    dimensionless_before = dimensionless.base_units

    # Build unrelated systems with the same dimensions but different units.
    custom_si = unitsystem("km", "g", "minute", "mol", "A", "K", "cd", "deg")
    custom_cgs = unitsystem("m", "kg", "s", "deg")
    custom_dimensionless = unitsystem(unit("percent"))

    # The globals are untouched.
    assert unitsystems.si.base_units == si_before
    assert unitsystems.cgs.base_units == cgs_before
    assert dimensionless.base_units == dimensionless_before

    # And the custom systems really do carry their own (different) units.
    assert custom_si.base_units != si_before
    assert custom_cgs.base_units != cgs_before
    assert custom_dimensionless.base_units != dimensionless_before


def test_equivalent():
    """Test that equivalent unit systems are equal."""
    usys1 = unitsystem("kpc", "Myr", "radian", "Msun")
    usys2 = unitsystem("km", "yr", "deg", "kg")
    assert equivalent(usys1, usys2)

    usys3 = unitsystem("kpc", "Myr", "radian")
    assert not equivalent(usys1, usys3)


def test_extend():
    """Test adding additional units to a unit system."""
    usys1 = unitsystem("kpc", "Myr", "radian", "Msun")
    usys2 = unitsystem(usys1, "K")
    assert usys2["temperature"] == unit("K")

    usys3 = unitsystem(usys1, "K", "pc")
    assert usys3["temperature"] == unit("K")
    assert usys3["length"] == unit("pc")  # overridden


@pytest.mark.parametrize(
    ("units", "bad", "implied_by"),
    [
        # velocity is length / time
        (("kpc", "Myr", "Msun", "rad", "km/s"), "km / s", "'kpc', 'Myr'"),
        (("kpc", "Myr", "Msun", "rad", "km/s", "km/(s Myr)"), "km / s", "'kpc', 'Myr'"),
        # specific energy is length^2 / time^2
        (("kpc", "Gyr", "Msun", "rad", "km2/s2"), "km2 / s2", "'kpc', 'Gyr'"),
        (("m", "s", "kg", "rad", "erg"), "erg", "'m', 's', 'kg'"),
        # angular speed is angle / time; solid angle is angle^2
        (("kpc", "Myr", "rad", "mas/yr"), "mas / yr", "'Myr', 'rad'"),
        (("rad", "sr"), "sr", "'rad'"),
        # a dimensionless unit is implied by no units at all
        (("m", "s", "%"), "%", "no units"),
    ],
)
def test_dependent_units_rejected(units, bad, implied_by):
    """A unit whose dimension follows from the others' is rejected, by name."""
    msg = f"{bad!r} has a dimension already implied by {implied_by}"
    with pytest.raises(ValueError, match=re.escape(msg)):
        unitsystem(*units)


def test_dependent_dimensions_rejected_in_subclass():
    """A unit-system class with dependent dimensions cannot be defined."""
    with pytest.raises(ValueError, match="'speed' has a dimension already implied"):

        @dataclass(frozen=True)
        class _LTSUnitSystem(AbstractUnitSystem):
            length: Annotated[apyu.UnitBase, dimension("length")]
            time: Annotated[apyu.UnitBase, dimension("time")]
            speed: Annotated[apyu.UnitBase, dimension("speed")]


@pytest.mark.parametrize(
    "units",
    [
        ("km", "km/s"),  # speed does not follow from length alone
        ("kpc", "km/s", "Msun", "rad"),
        (unit("%"),),
    ],
)
def test_independent_units_accepted(units):
    """Units of independent dimensions build a system."""
    assert len(unitsystem(*units)) == len(units)


def test_abstract_usys_flag():
    """Test that the abstract unit system flag fails."""
    with pytest.raises(TypeError, match="Do not use"):
        unitsystem(AbstractUSysFlag, "kpc")

    with pytest.raises(ValueError, match="unit system flag classes"):
        AbstractUSysFlag()


def test_standard_flag():
    """Test defining unit system with the standard flag."""
    usys1 = unitsystem(StandardUSysFlag, "kpc", "Myr")
    usys2 = unitsystem("kpc", "Myr")
    assert usys1 == usys2

    with pytest.raises(ValueError, match="unit system flag classes"):
        StandardUSysFlag()


def test_simulation_usys():
    """Test defining the simulation unit system with expected inputs."""
    tmp_G = const_G.decompose([apyu.kpc, apyu.Myr, apyu.Msun])
    usys1 = unitsystem(DynamicalSimUSysFlag, "kpc", "Myr", "rad")
    assert np.isclose((1 * usys1["mass"]).to_value("Msun"), 1 / tmp_G.value)

    usys2 = unitsystem(DynamicalSimUSysFlag, "kpc", "Msun", "rad")
    assert np.isclose((1 * usys2["time"]).to_value("Myr"), 1 / np.sqrt(tmp_G.value))

    base_units = ("kpc", "Myr", "Msun", "km / s")
    for u1, u2 in itertools.product(base_units, base_units):
        if u1 == u2:
            continue

        usys = unitsystem(DynamicalSimUSysFlag, u1, u2)
        assert len(usys) == 3  # a given speed is not kept beside length, time

        # Verify each base dimension returns a valid unit.
        for dim in ("length", "mass", "time"):
            result = usys[dim]
            assert isinstance(result, apyu.UnitBase), (
                f"usys[{dim!r}] for ({u1!r}, {u2!r}) returned {result!r}, "
                f"expected an astropy UnitBase"
            )


def test_simulation_usys_underdetermined():
    """Too few base dimensions to solve for the rest: pass them through as-is."""
    usys = unitsystem(DynamicalSimUSysFlag, apyu.Unit("kg"))
    assert usys == unitsystem(apyu.Unit("kg"))


@pytest.mark.parametrize(
    "usys",
    [
        unitsystem(DynamicalSimUSysFlag, "kpc", "Msun"),
        unitsystems.hep,
        unitsystems.geometrized,
        unitsystems.planck,
        unitsystems.atomic,
    ],
    ids=["dynamical", "hep", "geometrized", "planck", "atomic"],
)
@pytest.mark.parametrize(
    ("dim", "unit_str"),
    [
        ("velocity", "km / s"),
        ("acceleration", "km / s2"),
        ("energy", "J"),
        ("force", "N"),
    ],
)
def test_derived_unit_of_scaled_system_is_printable(usys, dim, unit_str) -> None:
    """Derived units of a flag-solved system can be printed and converted to.

    Regression: these systems have `CompositeUnit` base units, so a derived
    unit nested a composite inside its own bases, which astropy cannot format
    -- ``repr(usys["velocity"])`` raised ``AttributeError: 'CompositeUnit'
    object has no attribute '_get_format_name'``.
    """
    assert repr(usys[dim])  # used to raise; `repr` formats via `str`

    # Converting onto the derived unit raised the same error, and must agree
    # with stripping to the system as a whole.
    q = u.Quantity(1.0, unit_str)
    assert np.isclose(q.uconvert(usys[dim]).value, q.ustrip(usys), rtol=1e-5)


# ===================================================================
# Natural unit systems (issues #228-#232)


@pytest.mark.parametrize(
    ("flag", "constants"),
    [
        (unitsystems.HEPUSysFlag, ("c", "hbar")),
        (unitsystems.GeometrizedUSysFlag, ("c", "G")),
        (unitsystems.PlanckUSysFlag, ("c", "hbar", "G", "k_B")),
    ],
)
def test_natural_unitsystem_constants_are_unity(flag, constants):
    """The defining constants of each natural system are numerically 1."""
    usys = unitsystem(flag)
    for name in constants:
        value = getattr(const, name).decompose(usys).value
        assert np.isclose(value, 1.0), (flag.__name__, name, value)


def test_atomic_unitsystem_is_natural():
    """Atomic units set m_e = hbar = e = 4*pi*eps0 = 1.

    Verification strategy: m_e, e, and the Bohr radius are checked directly
    against their base-unit SI values; hbar is checked with ``decompose`` in the
    (length, mass, time) sub-basis; and 4*pi*eps0 by forming the electrostatic
    combination explicitly. ``decompose`` is not used for the charge itself:
    astropy cannot decompose a charge (``A s`` here, with ``A`` its irreducible
    electromagnetic base) into a basis that also contains ``s``.
    """
    usys = unitsystems.atomic
    length, mass, time = usys["length"], usys["mass"], usys["time"]
    charge = usys["electrical charge"]
    # base units carry the defining constants
    assert np.isclose((1 * length).to_value("m"), const.a0.value)
    assert np.isclose((1 * mass).to_value("kg"), const.m_e.value)
    assert np.isclose((1 * charge).to_value("C"), const.e.si.value)
    # hbar is unity in the (length, mass, time) sub-basis
    hbar = const.hbar.decompose([length, mass, time]).value
    assert np.isclose(hbar, 1.0)
    # 4*pi*eps0 is unity: eps0 has dimension charge**2 time**2 / (mass length**3)
    coulomb = (4 * np.pi * const.eps0) / (charge**2 * time**2 / mass / length**3)
    assert np.isclose(coulomb.decompose().value, 1.0)


@pytest.mark.parametrize(
    ("name", "flag", "dims"),
    [
        ("hep", unitsystems.HEPUSysFlag, ["length", "mass", "time"]),
        ("geometrized", unitsystems.GeometrizedUSysFlag, ["length", "mass", "time"]),
        (
            "planck",
            unitsystems.PlanckUSysFlag,
            ["length", "mass", "time", "temperature"],
        ),
        (
            "atomic",
            unitsystems.AtomicUSysFlag,
            ["length", "mass", "time", "electrical charge"],
        ),
    ],
)
def test_natural_unitsystem_name_flag_and_dims(name, flag, dims):
    """Name lookup, flag construction, and the realization all agree."""
    from_name = unitsystem(name)
    from_flag = unitsystem(flag)
    realization = getattr(unitsystems, name)

    assert from_name == from_flag
    assert from_name == realization
    assert [str(d) for d in from_name.base_dimensions] == dims


def test_hep_energy_scale_override():
    """The HEP energy scale is configurable (default 1 GeV)."""
    gev = unitsystem(unitsystems.HEPUSysFlag)
    tev = unitsystem(unitsystems.HEPUSysFlag, energy="TeV")
    # larger energy -> smaller length/time, larger mass (hbar = c = 1)
    assert tev["time"] == gev["time"] / 1000
    assert tev["mass"] == gev["mass"] * 1000


def test_geometrized_length_scale_override():
    """The geometrized length scale is configurable (default 1 m)."""
    usys = unitsystem(unitsystems.GeometrizedUSysFlag, length="km")
    assert usys["length"] == unit("km")


@pytest.mark.parametrize(
    "flag",
    [
        unitsystems.HEPUSysFlag,
        unitsystems.GeometrizedUSysFlag,
        unitsystems.PlanckUSysFlag,
        unitsystems.AtomicUSysFlag,
    ],
)
def test_natural_unitsystem_rejects_extra_positional_args(flag):
    """Stray positional arguments fail fast rather than being silently ignored."""
    with pytest.raises(TypeError, match="does not take positional arguments"):
        unitsystem(flag, "km")


def test_natural_unitsystem_pickle(tmp_path: Path) -> None:
    """Natural unit systems round-trip through pickle."""
    for usys in (
        unitsystems.hep,
        unitsystems.geometrized,
        unitsystems.planck,
        unitsystems.atomic,
    ):
        path = tmp_path / "usys.pkl"
        with path.open(mode="wb") as f:
            pickle.dump(usys, f)
        with path.open(mode="rb") as f:
            usys2 = pickle.load(f)  # noqa: S301
        assert usys == usys2


def test_equivalent_checks_dimensions_and_unit_convertibility() -> None:
    """`equivalent(usys, usys)` = same base dimensions + convertible units.

    Same dimensions in interconvertible units are equivalent even when the
    specific units differ (galactic uses kpc/Myr, solarsystem AU/yr); different
    base dimensions are not.
    """
    assert equivalent(galactic, solarsystem)
    assert equivalent(galactic, galactic)
    assert not equivalent(galactic, si)
    assert not equivalent(si, cgs)


class TestParseFieldNamesAndDimensions:
    """Field-scanning edge cases in `parse_field_names_and_dimensions`."""

    def test_non_unit_annotated_field_is_skipped(self):
        """An ``Annotated`` field whose origin is not a unit is not a base dimension.

        Unit systems may carry annotated bookkeeping fields; only the ones
        annotated as units participate in the dimension signature.
        """

        class Carrier:
            length: Annotated[apyu.UnitBase, dimension("length")]
            label: Annotated[str, "not-a-unit"]

        names, dims = us_base.parse_field_names_and_dimensions(Carrier)
        assert names == ("length",)
        assert dims == (dimension("length"),)

    def test_repeated_dimension_is_rejected(self):
        """Two fields claiming the same dimension is an ambiguous signature."""

        class TwoLengths:
            length: Annotated[apyu.UnitBase, dimension("length")]
            breadth: Annotated[apyu.UnitBase, dimension("length")]

        with pytest.raises(ValueError, match="Some dimensions are repeated"):
            us_base.parse_field_names_and_dimensions(TwoLengths)


class TestNamedNaturalUnits:
    """The fully-determined natural systems spell their bases by name."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("planck", ["l_P", "m_P", "t_P", "T_P"]),
            ("atomic", ["a_0", "m_e", "t_au", "e"]),
        ],
    )
    def test_bases_are_named(self, name, expected):
        """Each base prints as its physics symbol."""
        usys = getattr(usx, name)
        assert [str(b) for b in usys.base_units] == expected

    @pytest.mark.parametrize("name", ["planck", "atomic"])
    def test_names_reparse_exactly(self, name):
        """The point of naming them: the spelling reconstructs.

        ``to_string()`` truncates a scaled unit past six significant figures,
        so ``1.61626e-35 m`` did not compare equal on reconstruction.
        """
        for base in getattr(usx, name).base_units:
            assert u.unit(str(base)) == base

    @pytest.mark.parametrize("name", ["planck", "atomic"])
    def test_no_numeric_scale_in_repr(self, name):
        """No scale factor survives into the repr."""
        assert not re.search(r"\de[+-]\d", repr(getattr(usx, name)))

    def test_values_track_astropy_constants(self):
        """Defined from the constant expressions, not hard-coded numbers.

        A CODATA revision in astropy must move these with it.
        """
        expected = np.sqrt(const.hbar * const_G / const.c**3).decompose()
        assert (1 * usx.planck["length"]).to(apyu.m).value == pytest.approx(
            expected.value
        )

    @pytest.mark.parametrize(
        ("unit_str", "latex"),
        [("l_P", r"\ell_\mathrm{P}"), ("a_0", r"a_{0}"), ("m_e", r"m_\mathrm{e}")],
    )
    def test_latex_is_typeset_not_escaped(self, unit_str, latex):
        r"""Without a ``format`` override astropy emits ``\mathrm{a\_0}``."""
        assert latex in u.unit(unit_str).to_string("latex")

    def test_defining_e_does_not_disturb_scientific_notation(self):
        """A unit named ``e`` is the elementary charge, not an exponent."""
        assert u.unit("1e5 m") == u.unit("100000 m")
        assert u.unit("1.5e3 kg") == u.unit("1500 kg")

    def test_astropy_a0_is_untouched(self):
        """``a0`` was already taken by astropy (dimensionless); we use ``a_0``."""
        assert apyu.Unit("a0").physical_type == "dimensionless"


class TestUnitSystemRendering:
    """``repr`` round-trips; ``str`` reads."""

    @staticmethod
    def _realizations():
        return {
            name: obj
            for name in dir(usx)
            if not name.startswith("_")
            and isinstance(obj := getattr(usx, name), u.AbstractUnitSystem)
        }

    def test_repr_round_trips_for_every_realization(self):
        """``eval(repr(usys)) == usys`` for every *named* system.

        Discovered dynamically rather than hard-coded, so a new realization is
        covered without anyone remembering to add it.

        This is the guarantee, and it stops here. An *ad hoc* system carrying a
        unit whose scale exceeds six significant figures -- built from a flag,
        or by extending a measured-constant system -- reprs with the short,
        truncated units and does not reconstruct exactly. Buying that back cost
        a full-precision spelling that turned those reprs into a wall of
        seventeen significant figures, which was worse than the problem.
        """
        ns = {
            "__builtins__": {},
            "unitsystem": u.unitsystem,
            "DimensionlessUnitSystem": DimensionlessUnitSystem,
        }
        for name, usys in self._realizations().items():
            assert eval(repr(usys), ns) == usys, name  # noqa: S307

    def test_units_always_use_the_list_form(self):
        """Every arity spells its units as a list, not just ``n == 1``.

        A lone string is looked up as a *system* name, so ``unitsystem("km")``
        raises where ``unitsystem(["km"])`` reconstructs. Using the list at
        every arity keeps one spelling instead of a special case.
        """
        ns = {"__builtins__": {}, "unitsystem": u.unitsystem}
        for usys in (u.unitsystem(["km"]), u.unitsystem("m", "s", "kg", "rad")):
            assert repr(usys).startswith("unitsystem([")
            assert eval(repr(usys), ns) == usys  # noqa: S307

    def test_no_realization_reprs_with_a_numeric_scale(self):
        """No realization shows a raw scale factor.

        The conventional systems spell their units exactly; the
        measured-constant ones (``planck``, ``atomic``, ``hep``,
        ``geometrized``) fall back to their registered *name*, which round-trips
        and reads far better than seventeen significant figures. Without this,
        a regression could reintroduce the long form and the round-trip test
        alone would still pass.
        """
        for name, usys in self._realizations().items():
            assert not re.search(r"\de[+-]\d", repr(usys)), name

    def test_unnameable_lossy_system_reprs_readably(self):
        """An ad-hoc system with a lossy scale stays readable.

        It gives up exact reconstruction rather than spelling every scale at
        full precision. ``str`` and ``repr`` agree on the units here; only the
        quoting differs.
        """
        adhoc = u.unitsystem(usx.DynamicalSimUSysFlag, "m", "kg")
        assert repr(adhoc) == "unitsystem(['m', 'kg', '122404 s'])"
        assert not re.search(r"\d{10,}", repr(adhoc))

    def test_str_is_the_readable_unquoted_form(self):
        """``str`` drops the quotes."""
        usys = u.unitsystem("kpc", "Myr", "Msun", "radian")
        assert str(usys) == "unitsystem(kpc, Myr, solMass, rad)"

    def test_dims_preset_gives_the_dimension_names(self):
        """The form that used to squat on ``__str__``."""
        usys = u.unitsystem("kpc", "Myr", "Msun", "radian")
        assert f"{usys:dims}" == "LTMAUnitSystem(length, time, mass, angle)"

    def test_every_shape_renders_the_same_way(self):
        """One constructor, one style.

        Guards the `repr=False` on the dataclass decorators: without it each
        subclass carries a generated ``__repr__`` that shadows the base's, and
        this reverts silently.
        """
        for usys in (u.unitsystem("m", "s", "kg", "rad"), u.unitsystem(["km"])):
            assert repr(usys).startswith("unitsystem(")


# ===================================================================
# Named derived units: labels inside a system, not part of its definition


CGS_LABELS = {
    "force": "dyn",
    "energy": "erg",
    "pressure": "Ba",
    "dynamic viscosity": "P",
    "kinematic viscosity": "St",
}


@pytest.mark.parametrize(("dim", "label"), CGS_LABELS.items())
def test_cgs_derived_units_are_named(dim, label):
    """``cgs`` looks up its named derived units, e.g. erg for energy."""
    assert cgs[dim].to_string() == label


def test_cgs_derived_units_do_not_define_the_system():
    """The labels stay out of the base units, the length and the class."""
    plain = unitsystem("cm", "s", "g", "rad")
    assert cgs.base_units == plain.base_units
    assert len(cgs) == 4
    assert type(cgs) is type(plain)


def test_derived_unit_falls_back_to_composition():
    """A dimension without a label is composed from the base units."""
    assert cgs["velocity"] == unit("cm / s")


def test_derived_units_given_to_unitsystem():
    """``unitsystem`` takes the labels as ``derived``, units or strings."""
    usys = unitsystem("cm", "s", "g", derived=["erg", apyu.dyn])
    assert usys.derived == (unit("dyn"), unit("erg"))
    assert usys["energy"].to_string() == "erg"
    assert usys["force"].to_string() == "dyn"
    assert unitsystem(["cm", "s", "g"], derived=["erg"]) == unitsystem(
        "cm", "s", "g", derived=["erg"]
    )


@pytest.mark.parametrize(
    ("units", "derived", "match"),
    [
        # erg is 1e-7 m2 kg / s2, not exactly the m, kg, s energy unit
        (("m", "s", "kg", "rad"), ["erg"], "'erg'"),
        # km / s is not kpc / Myr
        (("kpc", "Myr", "Msun", "rad"), ["km/s"], "'km / s'"),
        # the ampere does not follow from cm, s, g
        (("cm", "s", "g", "rad"), ["A"], "'A'"),
        # a base dimension already has its unit
        (("cm", "s", "g", "rad"), ["cm"], "'cm'"),
        # one label per dimension
        (("cm", "s", "g", "rad"), ["erg", "cm2 g / s2"], "already has a unit"),
        # astropy names no dimension for cm3 g
        (("cm", "s", "g", "rad"), ["cm3 g"], r"'cm3 g'.*no named dimension"),
        # no units compose any label
        ((), ["erg"], "'erg'"),
    ],
)
def test_derived_unit_must_equal_the_composed_unit(units, derived, match):
    """A label must be exactly the unit the base units compose, else it errors."""
    with pytest.raises(ValueError, match=match):
        unitsystem(*units, derived=derived)


@pytest.mark.parametrize("name", ["kpc5", "Msun2 / kpc3", "kpc(1/2) Myr"])
def test_unnamed_dimension_converts_to_a_unit_system(name):
    """A dimension that astropy has no name for still has a composed unit."""
    unit = u.unit(name)
    assert unit.physical_type == "unknown"
    assert galactic[u.dimension_of(unit)] == unit
    q = u.Q(2.0, unit.decompose()).uconvert(galactic)
    assert q.unit == unit
    assert u.Q(3.0, unit).ustrip(galactic) == pytest.approx(3.0)


def test_derived_units_set_equality_and_hash():
    """Systems that differ only in labels are different static values."""
    plain = unitsystem("cm", "s", "g", "rad")
    assert cgs != plain
    assert hash(cgs) != hash(plain)
    assert cgs == unitsystem("cm", "s", "g", "rad", derived=cgs.derived)


def test_derived_units_order_does_not_matter():
    """Labels are sorted, so their order changes neither ``==`` nor `hash`."""
    a = unitsystem("cm", "s", "g", derived=["erg", "dyn"])
    b = unitsystem("cm", "s", "g", derived=["dyn", "erg"])
    assert a == b
    assert hash(a) == hash(b)
    assert repr(a) == "unitsystem(['cm', 'g', 's'], derived=['dyn', 'erg'])"


def test_derived_units_sort_by_dimension_not_spelling():
    """Equal labels spelled differently keep the same place in the order."""
    a = unitsystem("cm", "s", "g", derived=["erg", "dyn"])
    b = unitsystem("cm", "s", "g", derived=["cm2 g / s2", "dyn"])
    assert a == b


def test_unpickled_labels_are_sorted():
    """A pickle state with labels out of order loads equal to the sorted system."""
    usys = type(cgs).__new__(type(cgs))
    usys.__setstate__([*cgs.base_units, tuple(reversed(cgs.derived))])
    assert usys == cgs
    assert hash(usys) == hash(cgs)


def test_derived_units_do_not_share_a_jit_trace():
    """Under `jax.jit` a label-only difference retraces."""
    import jax  # noqa: PLC0415

    traces = []

    @jax.jit
    def f(x, usys):
        traces.append(usys)
        return x

    f(1.0, cgs)
    f(1.0, unitsystem("cm", "s", "g", "rad"))
    assert len(traces) == 2


def test_derived_units_repr_round_trips():
    """``repr`` shows the labels and rebuilds the system."""
    assert repr(cgs) == (
        "unitsystem(['cm', 's', 'g', 'rad'], derived=['Ba', 'P', 'dyn', 'erg', 'St'])"
    )
    assert eval(repr(cgs), {"unitsystem": unitsystem}) == cgs  # noqa: S307


@pytest.mark.parametrize(
    "usys", [cgs, unitsystem("cm", "s", "g", derived=["erg"])], ids=["cgs", "new"]
)
def test_derived_units_pickle(usys, tmp_path: Path):
    """Labels survive pickling, for built-in and generated classes."""
    path = tmp_path / "usys.pkl"
    path.write_bytes(pickle.dumps(usys))
    usys2 = pickle.loads(path.read_bytes())  # noqa: S301
    assert usys2 == usys
    assert usys2.derived == usys.derived


def test_extending_a_system_keeps_the_labels_that_still_hold():
    """``unitsystem(usys, ...)`` keeps each label the new base units compose."""
    assert unitsystem(cgs, "cm") == cgs
    assert unitsystem(cgs, "K").derived == cgs.derived
    # kg breaks every label with a mass in it; St (cm2 / s) has none
    assert unitsystem(cgs, "kg").derived == (unit("St"),)
    assert unitsystem(cgs, "m").derived == ()


@pytest.mark.parametrize(
    "usys",
    [unitsystem("cm", "g", "s"), unitsystem("cm", "s", "g", derived=["erg"])],
    ids=["plain", "labelled"],
)
def test_generated_unitsystem_copies(usys):
    """A generated class copies, labels included."""
    assert copy.copy(usys) == usys
    assert copy.deepcopy(usys) == usys


def test_derived_units_given_as_one_string_rejected():
    """``derived`` is a sequence of units; a lone unit is a clear error."""
    with pytest.raises(TypeError, match="sequence of units"):
        unitsystem("cm", "s", "g", derived="erg")


@pytest.mark.parametrize(
    "build",
    [
        lambda: type(cgs)(*cgs.base_units, derived=list(cgs.derived)),
        lambda: replace(cgs, derived=list(cgs.derived)),
    ],
    ids=["class", "replace"],
)
def test_derived_units_stored_as_a_tuple(build):
    """A class or ``replace`` given a list of labels stores a tuple."""
    usys = build()
    assert type(usys.derived) is tuple
    assert usys == cgs
    assert hash(usys) == hash(cgs)


@pytest.mark.parametrize("usys", [galactic, cgs, si, dimensionless], ids=str)
def test_pickle_from_before_derived_loads(usys):
    """A built-in system pickled before ``derived`` existed loads unchanged.

    Such a pickle holds the base units as a list, which pickle hands to
    ``__setstate__``; ``derived`` is the first field and is missing from it.
    """
    old = type(usys).__new__(type(usys))
    old.__setstate__(list(usys.base_units))
    assert old == replace(usys, derived=())


def test_pickle_state_keeps_the_old_layout():
    """The pickled state is the base units, then the labels only if any.

    That is the layout an older unxt reads: a label-free system loads there
    exactly, and a labelled one with its base units in place.
    """
    assert galactic.__getstate__() == list(galactic.base_units)
    assert cgs.__getstate__() == [*cgs.base_units, cgs.derived]


def test_subclass_keeps_its_own_setstate(clean_unitsystems_registry):
    """The old-pickle loader does not replace a subclass's own ``__setstate__``."""

    def own(self, state):
        pass

    @dataclass(frozen=True, slots=True)
    class _AmountUnitSystem(AbstractUnitSystem):
        amount: Annotated[apyu.UnitBase, dimension("amount of substance")]
        __setstate__ = own

    assert _AmountUnitSystem.__setstate__ is own


@pytest.mark.parametrize("slots", [True, False])
def test_unpickling_places_base_units_by_dimension(clean_unitsystems_registry, slots):
    """A labelled pickle loads right where another class owns its dimensions."""
    data = pickle.dumps(unitsystem("cm", "s", "cd", derived=["cm / s"]))
    clean_unitsystems_registry.clear()

    @dataclass(frozen=True, slots=slots)
    class _TLIUnitSystem(AbstractUnitSystem):
        time: Annotated[apyu.UnitBase, dimension("time")]
        length: Annotated[apyu.UnitBase, dimension("length")]
        luminous_intensity: Annotated[apyu.UnitBase, dimension("luminous intensity")]
        note: str = "mine"
        derived: tuple = dataclasses.field(default=(), kw_only=True)

    usys = pickle.loads(data)  # noqa: S301
    assert type(usys) is _TLIUnitSystem
    assert (usys.time, usys.length, usys.luminous_intensity) == (
        apyu.s,
        apyu.cm,
        apyu.cd,
    )
    assert usys.derived == (apyu.cm / apyu.s,)


def test_unpickling_keeps_fields_where_they_were(clean_unitsystems_registry):
    """Fields load where they were, whatever their values' dimensions."""

    @dataclass(frozen=True, slots=True)
    class _NotedUnitSystem(AbstractUnitSystem):
        length: Annotated[apyu.UnitBase, dimension("length")]
        time: Annotated[apyu.UnitBase, dimension("time")]
        note: str = "mine"

    # copy and deepcopy reduce and set state as pickle does; a local class
    # cannot be pickled.
    for usys in (
        _NotedUnitSystem(apyu.m, apyu.s),
        _NotedUnitSystem(apyu.s, apyu.m),  # not checked at construction
        _NotedUnitSystem(apyu.m, apyu.m),
    ):
        for out in (copy.copy(usys), copy.deepcopy(usys)):
            assert (out.length, out.time, out.note) == (
                usys.length,
                usys.time,
                usys.note,
            )

    # Without slots, a redeclared ``derived`` default is a class attribute.
    @dataclass(frozen=True)
    class _AreaUnitSystem(AbstractUnitSystem):
        length: Annotated[apyu.UnitBase, dimension("length")]
        derived: tuple = dataclasses.field(default=(apyu.cm**2,), kw_only=True)

    usys = _AreaUnitSystem(apyu.cm)
    for out in (copy.copy(usys), copy.deepcopy(usys)):
        assert (out.length, out.derived) == (apyu.cm, (apyu.cm**2,))

    swapped = type(cgs)(apyu.s, apyu.m, apyu.g, apyu.rad)
    assert pickle.loads(pickle.dumps(swapped)) == swapped  # noqa: S301


def test_generated_label_free_system_reduces_as_before():
    """A label-free generated system pickles in the form older unxt calls."""
    from unxt._src.unitsystems.core import _call_unitsystem  # noqa: PLC0415

    usys = unitsystem("cm", "g", "s")
    assert usys.__reduce__() == (_call_unitsystem, usys.base_units)


def test_generated_labelled_system_reduces_to_what_older_unxt_calls():
    """Labels ride in the state; the callable takes no keyword older unxt lacks."""
    from unxt._src.unitsystems.core import _call_unitsystem  # noqa: PLC0415

    usys = unitsystem("cm", "g", "s", derived=["erg"])
    assert usys.__reduce__() == (
        _call_unitsystem,
        usys.base_units,
        (*usys.base_units, usys.derived),
    )


def test_fractional_power_dimension_composes_and_labels():
    """ESU charge, a fractional-power dimension, composes and takes ``Fr``."""
    esu_charge = u.dimension_of(unit("Fr"))
    assert unitsystem("cm", "s", "g")[esu_charge] == unit("Fr")
    assert unitsystem("cm", "s", "g", derived=["Fr"])[esu_charge] == unit("Fr")
