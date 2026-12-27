"""Tools for representing systems of units using ``astropy.units``."""

__all__ = ("UNITSYSTEMS_REGISTRY", "AbstractUnitSystem")

import functools as ft
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, ClassVar, get_args, get_type_hints

import jax.tree_util as jtu
import numpy as np
import wadler_lindig as wl
import wadler_lindig_parts as wlp
from astropy.units import (
    CompositeUnit,
    NamedUnit,
    PhysicalType,
    UnitBase as AstropyUnitBase,
    UnitsError,
)
from astropy.units.physical import _physical_unit_mapping

from is_annotated import isannotated

from .utils import parse_dimlike_name
from unxt._src import fmt  # noqa: F401  # registers ``abbrev`` and the aliases
from unxt.dims import AbstractDimension, dimension, dimension_of
from unxt.units import AbstractUnit, unit

Unit = AstropyUnitBase


_UNITSYSTEMS_REGISTRY: dict[
    tuple[AbstractDimension, ...], type["AbstractUnitSystem"]
] = {}
UNITSYSTEMS_REGISTRY = MappingProxyType(_UNITSYSTEMS_REGISTRY)


def registered_unitsystem(
    dims: tuple[AbstractDimension, ...], /
) -> "type[AbstractUnitSystem] | None":
    """Return the registered class spanning exactly ``dims``, else `None`.

    A unit system is identified by *which* dimensions it spans, not the order
    they are declared in, so the match is by set. ``__init_subclass__`` enforces
    one class per dimension set, so at most one entry can match.

    The registry holds one entry per distinct dimension set -- a handful in
    practice -- so this scans rather than maintaining a second frozenset-keyed
    index in lockstep with ``_UNITSYSTEMS_REGISTRY``. At 7 registered classes
    the scan is a fraction of a percent of a ``unitsystem(...)`` call, and one
    registry cannot fall out of sync with itself.
    """
    want = frozenset(dims)
    return next(
        (cls for d, cls in _UNITSYSTEMS_REGISTRY.items() if frozenset(d) == want),
        None,
    )


#: Realization -> its registered name, populated by ``realizations`` at import.
#:
#: Declared here rather than imported from ``realizations`` because that module
#: imports *this* one; the dependency points inward and the consumer registers.
NAME_BY_SYSTEM: dict["AbstractUnitSystem", str] = {}


def check_independent(
    labels: Sequence[str], dims: Sequence[AbstractDimension], /
) -> None:
    """Raise if a dimension is a product of powers of the dimensions before it.

    Each dimension is a vector of exponents over astropy's irreducible units
    (m, s, kg, rad, K, ...). A lone dimension is always independent, which keeps
    a dimensionless system valid.
    """
    if len(dims) < 2:
        return
    vecs = (d._unit.decompose() for d in dims)  # noqa: SLF001
    powers = [dict(zip(v.bases, v.powers, strict=True)) for v in vecs]
    irreducible = list(dict.fromkeys(b for p in powers for b in p))
    mat = np.array([[float(p.get(b, 0)) for b in irreducible] for p in powers])
    kept: list[int] = []
    for i, row in enumerate(mat):
        coef = np.linalg.lstsq(mat[kept].T, row, rcond=None)[0]
        if np.allclose(mat[kept].T @ coef, row):
            used = zip(kept, coef, strict=True)
            by = [repr(labels[j]) for j, c in used if not np.isclose(c, 0)]
            msg = (
                f"{labels[i]!r} has a dimension already implied by "
                f"{', '.join(by) or 'no units'}: the base units of a unit system "
                f"must be dimensionally independent."
            )
            raise ValueError(msg)
        kept.append(i)


def _exact_unit_strs(usys: "AbstractUnitSystem", /) -> list[str] | None:
    """Return each base unit's short string, or `None` if any is lossy.

    ``Unit.to_string()`` truncates past six significant figures. That is
    invisible for every conventional unit, but the measured-constant
    realizations lose it: ``planck``'s length becomes ``1.61626e-35 m``, which
    does not compare equal on reconstruction.
    """
    out = []
    for base in usys.base_units:
        short = base.to_string()
        if unit(short) != base:
            return None
        out.append(short)
    return out


@ft.lru_cache(maxsize=1024)
def _compose(
    base_units: tuple[AbstractUnit, ...], key: AbstractDimension, /
) -> AbstractUnit:
    """Compose the unit of a derived dimension from the base units.

    Cached, because it searches astropy's whole table of dimensions.
    """
    out: AbstractUnit
    for k, v in _physical_unit_mapping.items():
        if v == key:
            # Not via a string: ``m**1.5`` (ESU charge) does not parse.
            out = CompositeUnit(1, [unit(x) for x, _ in k], [y for _, y in k])
            break
    else:  # e.g. the dimension of a label like ``cm3 g``
        msg = f"Physical type {key!r} doesn't exist in unit registry."
        raise KeyError(msg)

    out = out.decompose(base_units)
    out._scale = 1.0  # noqa: SLF001
    # A system built on a scaled unit -- every flag-solved one, e.g.
    # ``unitsystem(DynamicalSimUSysFlag, "kpc", "solMass")`` -- has
    # `CompositeUnit` base units, and `decompose` nests those inside
    # ``out.bases``. astropy's formatters call `_get_format_name` on each
    # base, which only `NamedUnit` has, so such a unit can be neither
    # printed nor converted to. Reducing to irreducible bases keeps the same
    # physical unit and makes it usable.
    if any(not isinstance(b, NamedUnit) for b in out.bases):
        out = out.decompose()
    return out


def _is_dataclass_slots_rebuild(
    existing: type["AbstractUnitSystem"], cls: type["AbstractUnitSystem"]
) -> bool:
    """Report whether ``cls`` is the ``slots=True`` rebuild of ``existing``.

    ``@dataclass(slots=True)`` / ``make_dataclass(slots=True)`` cannot add
    ``__slots__`` in place, so they build a *new* class that copies the original
    class namespace and re-runs ``__init_subclass__``. That second pass tries to
    re-register dimensions the first pass already claimed, and must be allowed to
    overwrite its own slotless first entry -- but a genuinely *distinct* class
    competing for the same dimensions must not.

    The namespace copy shares the original's annotation object *by identity*
    (verified: ``make_dataclass``/``dataclass`` copy ``cls.__dict__`` wholesale),
    which no independently-defined class -- even one with a byte-identical body --
    ever does. That identity, plus the slotless -> slotted transition, marks the
    rebuild unambiguously and version-independently (``__annotations__`` on
    Python <= 3.13, ``__annotate_func__`` on 3.14+ per PEP 749).
    """
    if "__slots__" not in cls.__dict__ or "__slots__" in existing.__dict__:
        return False
    for key in ("__annotations__", "__annotate_func__"):
        carrier = cls.__dict__.get(key)
        if carrier is not None and carrier is existing.__dict__.get(key):
            return True
    return False


def _base_fields(usys: "AbstractUnitSystem", /) -> list[Any]:
    return [f for f in fields(usys) if f.name != "derived"]


def _sorted_labels(labels: Any, /) -> tuple[AbstractUnit, ...]:
    """Sort labels by dimension, so their order changes neither ``==`` nor `hash`.

    The key is the dimension in SI base units: a system has one label per
    dimension, and ``erg`` and ``cm2 g / s2`` sort to the same place, so
    spelling does not change ``==``. It still changes `hash`, which follows
    astropy's unit hash, as it does for base units.
    """

    def key(d: AbstractUnit) -> tuple[tuple[str, Any], ...]:
        si = d.decompose()
        return tuple(sorted(zip((b.name for b in si.bases), si.powers, strict=True)))

    return tuple(sorted(labels, key=key))


def getstate_compat(self: "AbstractUnitSystem", /) -> list[Any]:
    """Pickle the fields as older unxt did, then ``derived`` if there are labels.

    A frozen slots dataclass pickles its fields as a list, and ``derived``, a
    base-class field, would come first. Older unxt has no ``derived`` and reads
    the list positionally, so keeping it out of the front means an older unxt
    loads a label-free system exactly and a labelled one with its units in
    place (it ignores the extra item).
    """
    state = [getattr(self, f.name) for f in _base_fields(self)]
    return [*state, self.derived] if self.derived else state


def setstate_compat(self: "AbstractUnitSystem", state: Any, /) -> None:
    """Load a state from `getstate_compat`, or from before ``derived`` existed.

    A tuple comes from a labelled generated system's ``__reduce__``. The
    instance is then already built by ``unitsystem``, maybe as a class that
    orders its fields differently, so only its labels, the last item, are set.
    """
    if isinstance(state, tuple):
        object.__setattr__(self, "derived", _sorted_labels(state[-1]))
        return
    fs = _base_fields(self)
    n = len(fs)
    for f, v in zip(fs, state[:n], strict=True):
        object.__setattr__(self, f.name, v)
    labels = state[n] if len(state) > n else ()
    object.__setattr__(self, "derived", _sorted_labels(labels))


# Register AbstractUnitSystem as a static PyTree node
# This ensures unit systems are treated as constants in JAX transformations
@jtu.register_static
@dataclass(frozen=True, slots=True, eq=True)
class AbstractUnitSystem:
    """Represents a system of units.

    This class behaves like a dictionary with keys set by physical types (i.e.
    "length", "velocity", "energy", etc.). If a unit for a particular physical
    type is not specified on creation, a composite unit will be created with the
    base units. See the examples below for some demonstrations.

    Examples
    --------
    If only base units are specified, any physical type specified as a key to
    this object will be composed out of the base units:

    >>> from unxt import unitsystem
    >>> usys = unitsystem("m", "s", "kg", "radian")
    >>> usys
    unitsystem(['m', 's', 'kg', 'rad'])

    >>> usys["velocity"]
    Unit("m / s")

    The base units must be dimensionally independent, so a unit whose
    dimension follows from the others is rejected. A velocity in ``km / s`` next
    to ``kpc`` and ``Myr`` would disagree with the ``kpc / Myr`` they imply:

    >>> try:
    ...     unitsystem("kpc", "Myr", "Msun", "radian", "km / s")
    ... except ValueError as e:
    ...     print(e)
    'km / s' has a dimension already implied by 'kpc', 'Myr': the base units of
    a unit system must be dimensionally independent.

    >>> usys = unitsystem("kpc", "Myr", "Msun", "radian", "K")

    Unit systems can be hashed:

    >>> isinstance(hash(usys), int)
    True

    And iterated over:

    >>> [x for x in usys]
    [Unit("kpc"), Unit("Myr"), Unit("solMass"), Unit("rad"), Unit("K")]

    With length equal to the number of base units

    >>> len(usys)
    5

    A system can also name units for derived dimensions. These are labels, not
    base units: each must equal the unit the base units compose, exactly.

    >>> usys = unitsystem("cm", "s", "g", derived=["erg"])
    >>> usys["energy"]
    Unit("erg")
    >>> len(usys)
    3

    """

    #: Named units for derived dimensions (labels, see above), stored as a
    #: tuple sorted by dimension. Part of ``==`` and `hash`, so a label-only
    #: difference retraces under `jax.jit`.
    derived: Sequence[AbstractUnit] = field(default=(), kw_only=True)

    # ===============================================================
    # Class-level

    #: The single source of truth: base dimension -> declared field name, in
    #: declaration order. Built once at class creation, so ``__getitem__`` is an
    #: O(1) lookup with no scan and no exception on the derived-dimension path.
    #: ``_base_dimensions`` / ``_base_field_names`` are its keys / values.
    _dimension_to_field: ClassVar[Mapping[AbstractDimension, str]]

    #: The base dimensions, in declaration order (``_dimension_to_field``'s keys).
    _base_dimensions: ClassVar[tuple[AbstractDimension, ...]]

    #: The declared field names, in declaration order (its values).
    _base_field_names: ClassVar[tuple[str, ...]]

    def __init_subclass__(cls) -> None:
        # Set before ``@dataclass(slots=True)`` rebuilds the class, which then
        # keeps them rather than generating its own; a subclass's own win.
        if not {"__getstate__", "__setstate__"} & cls.__dict__.keys():
            cls.__getstate__ = getstate_compat
            cls.__setstate__ = setstate_compat

        # In Python 3.14+, annotations are stored via __annotate_func__ (PEP
        # 749) rather than __annotations__. make_dataclass(slots=True) triggers
        # __init_subclass__ via types.new_class() *before* cls.__annotate__ is
        # set, so that first call has neither __annotations__ nor
        # __annotate_func__ in the class's own dict. Skip it; the second call
        # (after _add_slots copies __annotate_func__) has the correct
        # annotations.
        has_own_annotations = (
            "__annotations__" in cls.__dict__  # Python <=3.13
            or "__annotate_func__" in cls.__dict__  # Python 3.14+
        )
        if not has_own_annotations:
            return

        # Register class with a tuple of it's dimensions.
        # This requires processing the type hints, not the dataclass fields
        # since those are made after the original class is defined.
        field_names, dims = parse_field_names_and_dimensions(cls)
        check_independent(field_names, dims)

        # Validate *before* mutating the registry, so a rejected registration
        # leaves no partial entry behind.
        #
        # Exact-signature duplicate: the same ordered dimensions are already
        # registered. `@dataclass(slots=True)` / `make_dataclass(slots=True)`
        # rebuild the class a second time to add `__slots__`, re-running this
        # hook; that pass re-registers the *same* class and is allowed to
        # overwrite its own slotless first pass. Keying that exception off
        # ``"__slots__" not in cls.__dict__`` alone would also wave through a
        # *distinct* class that merely declares ``__slots__`` in its body,
        # silently clobbering the incumbent -- so admit only the genuine rebuild
        # (see ``_is_dataclass_slots_rebuild``).
        existing = _UNITSYSTEMS_REGISTRY.get(dims)
        if existing is not None and not _is_dataclass_slots_rebuild(existing, cls):
            msg = f"Unit system with dimensions {dims} already exists."
            raise ValueError(msg)

        # Same dimension *set*, different field order: a unit system is
        # identified by which dimensions it spans, not their order, so two
        # classes must not compete for one set. Without this, registration order
        # would silently decide which class ``unitsystem(*units)`` returns.
        # ``owner._base_dimensions == dims`` is the ``slots=True`` rebuild
        # re-registering the same class (same ordered dims); only a *different*
        # ordering is a conflict.
        owner = registered_unitsystem(dims)
        if owner is not None and owner._base_dimensions != dims:  # noqa: SLF001
            msg = (
                f"Unit system for dimension set {set(dims)!r} is already "
                f"registered as {owner.__name__!r}; a dimension set maps to a "
                f"single unit-system class."
            )
            raise ValueError(msg)

        # All checks passed: store the dimension -> field-name mapping and the
        # two ordered views onto it, then commit to the registry.
        cls._dimension_to_field = MappingProxyType(
            dict(zip(dims, field_names, strict=True))
        )
        cls._base_dimensions = dims
        cls._base_field_names = field_names
        _UNITSYSTEMS_REGISTRY[dims] = cls

    def __post_init__(self) -> None:
        labels = tuple(self.derived)
        dims = [dimension_of(d) for d in labels]
        for i, (d, dim) in enumerate(zip(labels, dims, strict=True)):
            if dim in self._dimension_to_field or dim in dims[:i]:
                why = f"its dimension {dim!r} already has a unit in this system"
            else:
                try:
                    composed = _compose(tuple(self.base_units), dim)
                except KeyError:
                    why = "it has no named dimension"
                except UnitsError:
                    why = "the base units cannot compose it"
                else:
                    if d == composed:
                        continue
                    why = f"the base units compose {composed.to_string()!r}"
            msg = (
                f"derived unit {d.to_string()!r} is not a label for this system: "
                f"{why}. A derived unit must equal the composed unit exactly."
            )
            raise ValueError(msg)

        # Sorted by dimension (see `_sorted_labels`), after validation, which
        # names a function unit like ``dex(K)`` that the sort key cannot read.
        object.__setattr__(self, "derived", _sorted_labels(labels))

    # ===============================================================
    # USys API

    @property  # TODO: classproperty
    def base_dimensions(self) -> tuple[AbstractDimension, ...]:
        """Dimensions required for the unit system."""
        return self._base_dimensions

    @property
    def base_units(self) -> tuple[AbstractUnit, ...]:
        """List of core units."""
        return tuple(getattr(self, k) for k in self._base_field_names)

    # ===============================================================
    # Python stuff

    def __getitem__(self, key: AbstractDimension | str) -> AbstractUnit:
        """Get the unit for a given physical type.

        Examples
        --------
        >>> from unxt import unitsystem
        >>> usys = unitsystem("m", "s", "kg", "radian")

        Something in the base dimensions:

        >>> usys["length"]
        Unit("m")

        Something not in the base dimensions:

        >>> usys["velocity"]
        Unit("m / s")

        """
        key = dimension(key)
        # Use the stored dimension -> field-name pairing rather than re-deriving
        # the field name from the dimension: astropy's first physical-type alias
        # (what ``parse_dimlike_name`` returns) need not match the field declared
        # on the class (e.g. the ``current`` dimension aliases to
        # ``electrical_current`` but ``SIUnitSystem`` names the field
        # ``electric_current``). The mapping is built once at class creation, so
        # this is O(1) for base dimensions and costs a single failed dict lookup
        # for the derived-dimension path below, which then scans the labels.
        name = self._dimension_to_field.get(key)
        if name is not None:
            return getattr(self, name)
        for d in self.derived:
            if dimension_of(d) == key:
                return d
        return _compose(tuple(self.base_units), key)

    def __len__(self) -> int:
        """Return the number of base units in the system.

        Examples
        --------
        >>> from unxt import unitsystem
        >>> usys = unitsystem("m", "s", "kg", "radian")
        >>> len(usys)
        4

        """
        # Note: This is required for q.decompose(usys) to work, where q is a
        # Quantity
        return len(self.base_dimensions)

    # TODO: should this be changed to _base_field_names -> Iterator[str]?
    def __iter__(self) -> Iterator[AbstractUnit]:
        """Iterate over the base units.

        This is different than a dictionary, which would iterate over the
        physical types (the keys).

        Examples
        --------
        >>> from unxt import unitsystem
        >>> usys = unitsystem("m", "s", "kg", "radian")
        >>> list(iter(usys))
        [Unit("m"), Unit("s"), Unit("kg"), Unit("rad")]

        """
        yield from self.base_units

    def __pdoc__(
        self, *, show_units: bool = True, quote_units: bool = True, **kwargs: Any
    ) -> "wl.AbstractDoc":
        """Return the Wadler-Lindig representation of this unit system.

        Every unit system renders through this one method. Before it, the four
        classes that hand-rolled a ``__repr__`` printed ``unitsystem(m, s, kg,
        rad)`` while every other shape -- including every dynamically-created
        one -- fell through to the dataclass default, so the *same constructor*
        produced two different styles depending on which shape you landed on.

        Parameters
        ----------
        show_units
            If `True`, render the base units, prefixed by the ``unitsystem``
            constructor. If `False`, render the base *field* names, prefixed by
            the class name -- the shape of the system rather than its units.
            These are the dataclass field names, and they are not always the
            dimension names: SI renders ``amount`` for ``amount of substance``
            and ``electric_current`` for ``electrical current``.
        quote_units
            If `True`, quote each unit so the rendering is valid Python that
            reconstructs the object. This is what `repr` uses; `str` takes the
            unquoted form.
        kwargs
            Ignored; accepted so this composes with `wadler_lindig.pdoc`.

        Examples
        --------
        >>> import wadler_lindig as wl
        >>> from unxt import unitsystem
        >>> usys = unitsystem("m", "s", "kg", "radian")

        >>> wl.pprint(usys)
        unitsystem(['m', 's', 'kg', 'rad'])

        >>> wl.pprint(usys, quote_units=False)
        unitsystem(m, s, kg, rad)

        >>> wl.pprint(usys, show_units=False)
        LTMAUnitSystem(length, time, mass, angle)

        """
        indent = kwargs.get("indent", 2)

        def call(head: str, items: list[Any], /, *, end: str = ")") -> "wl.AbstractDoc":
            # One break opportunity per item, so a long system wraps instead of
            # running off the line.
            return wl.bracketed(
                begin=wl.TextDoc(head),
                docs=[wl.TextDoc(s) if isinstance(s, str) else s for s in items],
                sep=wl.comma,
                end=wl.TextDoc(end),
                indent=indent,
            )

        if not show_units:
            return call(
                f"{type(self).__name__}(", [str(f) for f in self._base_field_names]
            )

        if not quote_units:
            return call("unitsystem(", [b.to_string() for b in self.base_units])

        # Prefer the explicit units: they round-trip *and* say what the system
        # is. Where a unit has no short exact spelling, fall back to the
        # realization's registered name, which is both -- ``unitsystem('planck')``
        # beats a wall of seventeen significant figures.
        strs = _exact_unit_strs(self)
        if strs is None:
            if (name := NAME_BY_SYSTEM.get(self)) is not None:
                return wl.TextDoc(f"unitsystem({name!r})")
            # Neither exactly spellable nor named. Show the short units and
            # accept that this one does not reconstruct: spelling the scale at
            # full precision bought exact round-tripping for an *ad hoc*
            # system at the cost of a wall of seventeen significant figures,
            # and every system anyone names is already handled above.
            strs = [b.to_string() for b in self.base_units]
        # Always the list form. A lone string argument is looked up as a
        # *system* name rather than a unit, so a one-unit system needs the list
        # to reconstruct -- and using it at every arity keeps one spelling
        # instead of a special case that only shows up for ``n == 1``.
        if not self.derived:
            return call("unitsystem([", [repr(s) for s in strs], end="])")
        labels = [repr(d.to_string()) for d in self.derived]
        return call(
            "unitsystem(",
            [
                call("[", [repr(s) for s in strs], end="]"),
                call("derived=[", labels, end="]"),
            ],
        )

    def __repr__(self) -> str:
        """Return a *reconstructing* representation: ``eval(repr(u)) == u``.

        This is plain ``call`` layout, so it routes through `__pdoc__` -- which
        is where the reconstruction logic lives. Keeping ``repr`` on that path
        rather than on the product-style one is what makes the round-trip hold.

        Examples
        --------
        >>> from unxt import unitsystem
        >>> usys = unitsystem("m", "s", "kg", "radian")
        >>> repr(usys)
        "unitsystem(['m', 's', 'kg', 'rad'])"

        """
        return wlp.render(self, wlp.Spec.of(layout="call"))

    def __str__(self) -> str:
        """Return a readable string representation of the unit system.

        The abbreviated call form -- which for a unit system means unquoted
        units, the same idea a quantity spells as a short class name.

        Examples
        --------
        >>> from unxt import unitsystem
        >>> usys = unitsystem("m", "s", "kg", "radian")
        >>> str(usys)
        'unitsystem(m, s, kg, rad)'

        The dimension-name form is the ``dim`` unit axis:

        >>> f"{usys:dims}"
        'LTMAUnitSystem(length, time, mass, angle)'

        """
        return wlp.render(self, wlp.Spec.of(layout="call", abbrev=True))

    def __format__(self, format_spec: str, /) -> str:
        """Format the unit system.

        Examples
        --------
        >>> from unxt import unitsystem
        >>> usys = unitsystem("kpc", "Myr", "Msun", "radian")

        >>> f"{usys}"
        'unitsystem(kpc, Myr, solMass, rad)'

        >>> f"{usys:compact}"
        'unitsystem(kpc, Myr, solMass, rad)'

        >>> f"{usys:dims}"
        'LTMAUnitSystem(length, time, mass, angle)'

        """
        return wlp.pspec(self, format_spec)

    # ===============================================================
    # Plum stuff

    #: This tells `plum` that this type can be efficiently cached.
    __faithful__: ClassVar[bool] = True


# ---------------------------------------------------------------


@wlp.pparts.dispatch  # type: ignore[misc]
def pparts(
    obj: AbstractUnitSystem, /, *, markup: str = "text", **kw: Any
) -> tuple[Any, ...]:
    """Decompose a unit system into fragments, so every markup applies to it.

    Examples
    --------
    >>> from unxt import unitsystem
    >>> from wadler_lindig_parts import pparts, parts_to_markup

    >>> usys = unitsystem("m", "s", "kg", "radian")
    >>> parts_to_markup(pparts(usys))
    'unitsystem(m, s, kg, rad)'

    >>> parts_to_markup(pparts(usys, markup="html"), markup="html")
    '<span>unitsystem</span>(<span>m</span>, <span>s</span>, <span>kg</span>, <span>rad</span>)'

    """  # noqa: E501
    # No elements to format: a value spec is ignored (wadler-lindig-parts>=0.4).
    unit_kw = {k: v for k, v in kw.items() if k == "unit_style"}
    parts: list[Any] = [wlp.PPart("name", "unitsystem"), wlp.PPart("open", "(", "sep")]
    for i, b in enumerate(obj.base_units):
        if i:
            parts.append(wlp.PPart("comma", ", ", "sep"))
        parts.extend(wlp.pparts(b, markup=markup, **unit_kw))
    parts.append(wlp.PPart("close", ")", "sep"))
    return tuple(parts)


def parse_field_names_and_dimensions(
    cls: type,
) -> tuple[tuple[str, ...], tuple[AbstractDimension, ...]]:
    # Register class with a tuple of it's dimensions.
    # This requires processing the type hints, not the dataclass fields
    # since those are made after the original class is defined.
    type_hints = get_type_hints(cls, include_extras=True)

    field_names = []
    dims = []
    for name, type_hint in type_hints.items():
        # Check it's Annotated
        if not isannotated(type_hint):
            continue

        # Get the arguments to Annotated
        origin, *f_args = get_args(type_hint)

        # Check that the first argument is a UnitBase
        if not issubclass(origin, Unit):
            continue

        # Need for one of the arguments to be a Dimension
        f_dim = [x for x in f_args if isinstance(x, PhysicalType)]
        if not f_dim:
            msg = f"Field {name!r} must be an Annotated with a dimension."
            raise TypeError(msg)
        if len(f_dim) > 1:
            msg = (
                f"Field {name!r} must be an Annotated with only one dimension; "
                f"got {f_dim}"
            )
            raise TypeError(msg)

        field_names.append(parse_dimlike_name(name))
        dims.append(f_dim[0])

    if len(set(dims)) < len(dims):
        msg = "Some dimensions are repeated."
        raise ValueError(msg)

    return tuple(field_names), tuple(dims)
