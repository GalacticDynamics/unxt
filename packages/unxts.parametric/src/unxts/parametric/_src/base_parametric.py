# pylint: disable=import-error, no-member, unsubscriptable-object
#    b/c it doesn't understand dataclass fields

__all__ = ("AbstractParametricQuantity",)

from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any

import equinox as eqx
import wadler_lindig as wl
import wadler_lindig_parts as wlp
from astropy.units import PhysicalType
from jaxtyping import Array, Shaped
from plum import dispatch, parametric, type_unparametrized

from dataclassish import fields

from .config import config as parametric_config
from unxt._src.dimensions import name_of
from unxt.config import config
from unxt.dims import AbstractDimension, dimension
from unxt.quantity import AbstractQuantity, StaticValue
from unxt.units import AbstractUnit, unit as parse_unit


@lru_cache(maxsize=256)
def _dimension_of_unit(unit: AbstractUnit) -> AbstractDimension:
    """Return the dimension of a unit, memoized for the construction hot path.

    `dimension_of` is a `plum`-dispatched function whose resolver is
    non-faithful (it carries `type[...]` class overloads, e.g.
    ``dimension_of(ParametricQuantity["length"])``), so `plum` cannot cache its
    method resolution and re-resolves on every call (~60us). `__check_init__`
    runs on every `AbstractParametricQuantity` construction -- including every
    arithmetic result -- and `__infer_type_parameter__` on every
    *unparametrized* one, so we memoize the unit -> dimension lookup here. Units
    are hashable and the mapping is immutable, so the cache is sound; this
    mirrors the `dimension_of(AbstractUnit)` implementation
    (``dimension(unit.physical_type)``) while bypassing dispatch.

    .. note::

        This memo is a workaround, not a permanent fixture. Once plum makes
        ``type[...]`` overloads cacheable (beartype/plum#290) `dimension_of`
        resolves from cache like any other faithful function, and every caller
        here can drop the memo and call `dimension_of` directly.

    """
    return dimension(unit.physical_type)


@parametric
class AbstractParametricQuantity(AbstractQuantity):
    """Arrays with associated units.

    This class is parametrized by the dimensions of the units.

    """

    value: eqx.AbstractVar[Shaped[Array | StaticValue, "*shape"]]
    """The value of the `AbstractQuantity`."""

    unit: eqx.AbstractVar[AbstractUnit]
    """The unit associated with this value."""

    def __post_init__(self) -> None:
        """Check whether the arguments are valid."""
        self._type_parameter: AbstractDimension

    def __check_init__(self) -> None:
        """Check whether the arguments are valid."""
        expected_dimensions = self._type_parameter
        got_dimensions = _dimension_of_unit(self.unit)
        if got_dimensions != expected_dimensions:  # pylint: disable=unreachable
            msg = "Physical type mismatch."  # TODO: better error message
            raise ValueError(msg)

    # ---------------------------------------------------------------
    # Plum stuff

    @classmethod
    @dispatch
    def __init_type_parameter__(
        cls, dims: AbstractDimension, /
    ) -> tuple[AbstractDimension]:
        """Check whether the type parameters are valid."""
        return (dims,)

    @classmethod
    @dispatch
    def __init_type_parameter__(cls, dims: str, /) -> tuple[AbstractDimension]:
        """Check whether the type parameters are valid."""
        dims_: AbstractDimension
        try:
            dims_ = dimension(dims)
        except ValueError:
            dims_ = _dimension_of_unit(parse_unit(dims))
        return (dims_,)

    @classmethod
    @dispatch
    def __init_type_parameter__(cls, unit: AbstractUnit, /) -> tuple[AbstractDimension]:
        """Infer the type parameter from the arguments."""
        dims = _dimension_of_unit(unit)
        if dims != "unknown":  # pylint: disable=unreachable
            return (dims,)
        return (PhysicalType(unit, unit.to_string(fraction=False)),)

    @classmethod
    def __infer_type_parameter__(
        cls, value: Any, unit: Any, **kwargs: Any
    ) -> tuple[AbstractDimension]:
        """Infer the type parameter from the arguments."""
        # Note: replace with `dimension_of` when caching is fixed (beartype/plum#290)
        return (_dimension_of_unit(parse_unit(unit)),)

    @classmethod
    @dispatch
    def __le_type_parameter__(
        cls, left: tuple[AbstractDimension], right: tuple[AbstractDimension]
    ) -> bool:
        """Define an order on type parameters.

        That is, check whether `left <= right` or not.
        """
        (dim_left,) = left
        (dim_right,) = right
        return dim_left == dim_right

    # ---------------------------------------------------------------
    # misc

    # TODO: see if pickling can be accomplished without reduce.
    # https://docs.python.org/3.12/library/pickle.html
    def __reduce__(
        self,
    ) -> tuple[Callable[..., "AbstractParametricQuantity"], tuple[Any, ...]]:
        r"""Return the reduced value: a constructor and arguments.

        The ``__reduce__`` protocol has limited support for keyword-only
        argument. The only built-in means to pass kwargs is to the
        ``__setstate__`` method or through a callable with signature ``(obj,
        state)``. Neither of these methods allow for the kwargs to be passed to
        the constructor, only after the object is partially initialized. This
        does not work well for JAX, Equinox, or particularly run-time
        typechecking. To get around this, instead of the class type as the
        customary first element of reduced value we will instead return a
        `functools.partial`-wrapping of the class type with the kwargs bundled
        into the partial object. This is allowed by the ``__reduce__`` protocol,
        which says the first returned item must be any "callable object that
        will be called to create the initial version of the object." In
        conjunction with the standard args, the `functools.partial`-wrapped
        class type will properly construct any parametric subclass.

        Returns
        -------
        functools.partial[type]
            The `plum.type_unparametrized` form of this class object, which is
            the parametric class without the specialization to the specific
            parameter. The specialized subtype cannot be pickled since it is
            dynamically produced. The type is wrapped into a `functools.partial`
            with the keyword-only arguments to the constructor.
        tuple[Any, ...]
            The arguments to this class. Note: the keyword-only arguments are
            bundled with the type.

        Examples
        --------
        >>> import copy as pycopy
        >>> import pickle
        >>> import unxt as u
        >>> import unxts.parametric as up

        >>> x = up.PQ([1, 2, 3], "m")
        >>> pickle.dumps(x)
        b'...'

        This is also what `copy.copy` and `copy.deepcopy` go through -- the copy
        protocol consults ``__reduce_ex__`` (and hence ``__reduce__``) too:

        >>> pycopy.copy(x)
        ParametricQuantity(Array([1, 2, 3], dtype=int32), unit='m')

        """
        args, kwargs = [], {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.kw_only:
                kwargs[f.name] = v
            else:
                args.append(v)

        return partial(type_unparametrized(self), **kwargs), tuple(args)

    def __pdoc__(
        self,
        *,
        include_params: bool = False,
        named_unit: bool = True,
        use_short_name: bool = False,
        **kwargs: Any,
    ) -> wl.AbstractDoc:
        """Return the Wadler-Lindig representation of this class.

        This is used for the `__repr__` and `__str__` methods or when using the
        `wadler_lindig` library.

        Parameters
        ----------
        include_params
            If `True`, the type parameter is included in the representation. If
            `False`, the type parameter is not included in the representation.
            For example, ``ParametricQuantity['length'][i32]`` versus
            ``ParametricQuantity[i32]``.
        named_unit
            If `True`, the unit is included in the representation as a named
            argument. If `False`, the unit is included as a positional argument.
            For example, ``ParametricQuantity(<array>, unit='m')`` versus
            ``ParametricQuantity(<array>, 'm')``.
        use_short_name
            If `True` and the class has a ``short_name`` class variable, use the
            short name instead of the full class name. For example, ``Q(...)``
            instead of ``ParametricQuantity(...)``.
        kwargs
            Additional keyword arguments ``wadler_lindig.pdoc`` method for
            formatting the value, stringified unit, and other fields.

        Examples
        --------
        >>> import unxt as u
        >>> import unxts.parametric as up
        >>> import wadler_lindig as wl

        >>> q = up.PQ([1, 2, 3], "m")

        The default pretty printing:

        >>> wl.pprint(q)
        ParametricQuantity(i32[3], unit='m')

        The type parameter can be included in the representation:

        >>> wl.pprint(q, include_params=True)
        ParametricQuantity['length'](i32[3], unit='m')

        The `str` method uses this as well:

        >>> print(q)
        ParametricQuantity['length']([1, 2, 3], unit='m')

        Arrays can be printed in full:

        >>> wl.pprint(q, short_arrays=False)
        ParametricQuantity(Array([1, 2, 3], dtype=int32), unit='m')

        The `repr` method uses this setting:

        >>> print(repr(q))
        ParametricQuantity(Array([1, 2, 3], dtype=int32), unit='m')

        The units can be turned from a named argument to a positional argument
        by setting `named_unit=False`:

        >>> wl.pprint(q, named_unit=False)
        ParametricQuantity(i32[3], 'm')

        The class can be printed with its short name:

        >>> wl.pprint(q, use_short_name=True)
        PQ(i32[3], unit='m')

        Short name with type parameter:

        >>> wl.pprint(q, use_short_name=True, include_params=True)
        PQ['length'](i32[3], unit='m')

        """
        pdoc = super().__pdoc__(
            include_params=include_params,
            named_unit=named_unit,
            use_short_name=use_short_name,
            **kwargs,
        )

        # Type Parameter
        if not include_params:
            param = wl.TextDoc("")
        else:
            param = wl.TextDoc(f"[{name_of(self._type_parameter)!r}]")

        return wl.ConcatDoc(pdoc.children[0], param, *pdoc.children[1:])

    def __repr__(self) -> str:
        return wl.pformat(
            self,
            include_params=parametric_config.quantity_repr.include_params,
            named_unit=config.quantity_repr.named_unit,
            short_arrays=config.quantity_repr.short_arrays,
            use_short_name=config.quantity_repr.use_short_name,
            indent=config.quantity_repr.indent,
        )

    def __str__(self) -> str:
        return wl.pformat(
            self,
            include_params=parametric_config.quantity_str.include_params,
            named_unit=config.quantity_str.named_unit,
            short_arrays=config.quantity_str.short_arrays,
            use_short_name=config.quantity_str.use_short_name,
            indent=config.quantity_str.indent,
        )


@wlp.render_options.dispatch  # type: ignore[misc]
def render_options(obj: AbstractParametricQuantity, /, *, spec: Any) -> dict[str, Any]:
    """Carry the type parameter into a ``call``-layout format spec.

    ``include_params`` is not a word of the spec grammar, so without this
    ``f"{q:compact}"`` rendered ``PQ(...)`` while ``f"{q}"`` rendered
    ``PQ['length'](...)``. A spec now follows ``str``, so it follows the
    ``quantity_str.include_params`` setting as well.

    Examples
    --------
    >>> import unxts.parametric as up
    >>> q = up.PQ([1, 2, 3], "m")

    >>> f"{q}"
    "ParametricQuantity['length']([1, 2, 3], unit='m')"
    >>> f"{q:compact}"
    "PQ['length']([1, 2, 3], unit='m')"
    >>> f"{q:call}"
    "ParametricQuantity['length']([1, 2, 3], unit='m')"

    """
    return {"include_params": parametric_config.quantity_str.include_params}
