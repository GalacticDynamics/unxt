"""Tests for unxts.interop.gala unit-system conversions."""

import copy

import astropy.units as apyu
import gala.units as gu
import unxts.interop.gala  # noqa: F401 -- registers the conversion methods
from plum import convert

import unxt as u


def test_gala_to_unxt():
    usys = gu.UnitSystem(apyu.km, apyu.s, apyu.Msun, apyu.radian)
    assert convert(usys, u.AbstractUnitSystem) == u.unitsystem(
        apyu.km, apyu.s, apyu.Msun, apyu.radian
    )


def test_unxt_to_gala():
    usys = u.unitsystem(apyu.km, apyu.s, apyu.Msun, apyu.radian)
    assert convert(usys, gu.UnitSystem) == gu.UnitSystem(
        apyu.km, apyu.s, apyu.Msun, apyu.radian
    )


def test_round_trip():
    usys = gu.galactic
    assert convert(convert(usys, u.AbstractUnitSystem), gu.UnitSystem) is usys


def test_gala_dimensionless_to_unxt():
    assert u.unitsystem(gu.DimensionlessUnitSystem()) == u.unitsystems.dimensionless


def test_hand_built_gala_galactic_without_km_s_is_not_galactic():
    usys = gu.UnitSystem(apyu.kpc, apyu.Myr, apyu.Msun, apyu.radian)
    assert convert(usys, u.AbstractUnitSystem) == u.unitsystem(
        "kpc", "Myr", "Msun", "rad"
    )


def test_copies_of_gala_solarsystem_are_solarsystem():
    core = (apyu.AU, apyu.yr, apyu.Msun, apyu.radian)
    redundant = gu.UnitSystem(*core, apyu.AU / apyu.yr)
    for usys in (copy.deepcopy(gu.solarsystem), gu.UnitSystem(*core), redundant):
        assert convert(usys, u.AbstractUnitSystem) is u.unitsystems.solarsystem


def test_unxt_dimensionless_to_gala():
    assert convert(u.unitsystems.dimensionless, gu.UnitSystem) is gu.dimensionless


def test_named_systems_round_trip_through_gala():
    for usys in (u.unitsystems.galactic, u.unitsystems.solarsystem):
        assert convert(convert(usys, gu.UnitSystem), u.AbstractUnitSystem) is usys


def test_gala_to_unxt_drops_units_that_are_not_new_base_units():
    core = (apyu.kpc, apyu.Myr, apyu.Msun, apyu.radian)
    for extra in (apyu.K * apyu.kg, apyu.K / apyu.m, apyu.K**2):
        usys = gu.UnitSystem(*core, apyu.K, extra)
        assert convert(usys, u.AbstractUnitSystem) == u.unitsystems.galactic
    for extra in (
        apyu.DexUnit(apyu.K),
        apyu.mag,
        apyu.dex,
        apyu.ABmag,
        apyu.dex(apyu.cm / apyu.s**2),
        apyu.bit,
        apyu.deg_C,
    ):
        usys = gu.UnitSystem(*core, extra)
        assert convert(usys, u.AbstractUnitSystem) == u.unitsystem(*core)


def test_gala_to_unxt_keeps_extra_base_units():
    core = (apyu.kpc, apyu.Myr, apyu.Msun, apyu.radian)
    for extra in (apyu.mK, apyu.A, apyu.cd, apyu.mol):
        usys = gu.UnitSystem(*core, extra)
        assert convert(usys, u.AbstractUnitSystem) == u.unitsystem(*core, extra)


def test_copies_of_gala_galactic_are_galactic():
    hand_built = gu.UnitSystem(
        apyu.kpc, apyu.Myr, apyu.Msun, apyu.radian, apyu.km / apyu.s
    )
    for usys in (gu.UnitSystem(gu.galactic), hand_built):
        assert convert(usys, u.AbstractUnitSystem) is u.unitsystems.galactic


def test_a_temperature_unit_round_trips_through_gala():
    usys = u.unitsystem("km", "s", "kg", "rad", "K")
    assert convert(convert(usys, gu.UnitSystem), u.AbstractUnitSystem) == usys


def test_unxt_system_equal_to_galactic_maps_to_gala_galactic():
    usys = u.unitsystem("K", "kpc", "Myr", "Msun", "rad")
    assert convert(usys, gu.UnitSystem) is gu.galactic


def test_cgs_labels_round_trip_through_gala():
    """The cgs labels become gala's preferred units, and come back as labels."""
    gala_cgs = convert(u.unitsystems.cgs, gu.UnitSystem)
    assert gala_cgs["energy"] == apyu.erg
    assert convert(gala_cgs, u.AbstractUnitSystem) == u.unitsystems.cgs


def test_gala_to_unxt_keeps_only_exact_preferred_units_as_labels():
    """A preferred unit becomes a label only if the base units compose it."""
    usys = gu.UnitSystem(apyu.cm, apyu.s, apyu.g, apyu.rad, apyu.erg, apyu.km / apyu.s)
    assert convert(usys, u.AbstractUnitSystem).derived == (apyu.erg,)
