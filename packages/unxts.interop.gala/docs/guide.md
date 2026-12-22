# How to convert between gala and unxt unit systems

This guide shows you how to convert between [`gala`][gala-link]'s `gala.units.UnitSystem` and `unxt`'s [`unxt.unitsystems.AbstractUnitSystem`][unxt-AbstractUnitSystem].

## Setup

Importing `unxts.interop.gala` registers the conversions with [`plum`](https://beartype.github.io/plum/) as a side effect. `unxt` imports the package automatically when both it and `gala` are importable (`gala` can be absent on some platforms, e.g. Windows, in which case the conversions are not registered), so in practice you usually only need to import `unxt` and `gala`:

```{code-block} python

>>> import unxt
>>> import gala.units as gu

```

## `gala` → `unxt`

The most direct route is {func}`unxt.unitsystems.unitsystem`, which accepts a `gala.units.UnitSystem`:

```{code-block} python

>>> gu.galactic
<UnitSystem (kpc, Myr, solMass, rad)>

>>> unxt.unitsystem(gu.galactic)
unitsystem(['kpc', 'Myr', 'solMass', 'rad', 'K'])

```

gala's `galactic` and `solarsystem` become `unxt`'s unit systems of the same name, so the result also has `unxt`'s temperature unit, K. gala unit systems carry no name, so a system is matched with gala's `==`, which compares all its units. A copy of `galactic`, or a system built by hand with all its units including its preferred `km / s`, counts as `galactic`. gala's `solarsystem` has no units beyond its base units, so any gala system equal to it, such as `UnitSystem(AU, yr, Msun, rad)`, counts as `solarsystem`. Any other gala unit system keeps its base units, plus any unit it has of K, A, cd or mol, such as a temperature. A preferred unit of a named dimension that the base units compose exactly, such as `pc / Myr` next to pc and Myr, becomes one of the system's named derived units.

Because the conversions are registered with `plum`, you can equivalently use `plum.convert` with the target type:

```{code-block} python

>>> from plum import convert

>>> usys = convert(gu.galactic, unxt.AbstractUnitSystem)
>>> usys
unitsystem(['kpc', 'Myr', 'solMass', 'rad', 'K'])

```

## `unxt` → `gala`

The reverse conversion goes through `plum.convert` with `gala.units.UnitSystem` as the target:

```{code-block} python

>>> convert(usys, gu.UnitSystem)
<UnitSystem (kpc, Myr, solMass, rad)>

```

`unxt`'s `galactic` and `solarsystem`, and any `unxt` system equal to them, become gala's systems of the same name, so the temperature unit is dropped. `unxt`'s `dimensionless` becomes gala's `dimensionless`.

## Round trip

gala's `galactic` and `solarsystem` round-trip exactly, because each library's named system converts to the other's:

```{code-block} python

>>> convert(convert(gu.galactic, unxt.AbstractUnitSystem), gu.UnitSystem) is gu.galactic
True

```

:::{warning}

Other gala unit systems can lose **preferred units** for derived dimensions on a round trip. A `gala.units.UnitSystem` can register a preferred unit for a _derived_ dimension alongside its base units, such as `km / s` for speeds:

```{code-block} python

>>> import astropy.units as apyu
>>> usys = gu.UnitSystem(apyu.pc, apyu.Myr, apyu.Msun, apyu.rad, apyu.km / apyu.s)
>>> usys["speed"]
Unit("km / s")
>>> convert(convert(usys, unxt.AbstractUnitSystem), gu.UnitSystem)["speed"]
Unit("pc / Myr")

```

A `unxt` unit system only names a derived unit that equals the one its base units compose, so the conversion to `unxt` drops `km / s` here and `unxt` composes `pc / Myr` instead. The preference cannot be reconstructed on the way back. If you need the original object, keep a reference to it.

:::

## See also

- [API](api) — the exposed conversion functions.
- [unxt unit systems reference](https://unxt.readthedocs.io/en/latest/reference/unitsystems.html)
- [gala documentation](https://gala.adrian.pw/en/stable/)

[gala-link]: https://gala.adrian.pw/en/stable/
[unxt-AbstractUnitSystem]: https://unxt.readthedocs.io/en/latest/reference/api/unitsystems.html#unxt.unitsystems.AbstractUnitSystem
