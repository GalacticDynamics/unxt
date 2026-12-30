"""Static quantity class."""

# pylint: disable=import-error, no-member, unsubscriptable-object
#    b/c it doesn't understand dataclass fields

__all__ = ("StaticQuantity",)

from typing import Any, final

import equinox as eqx
import jax.core
import numpy as np
import unxts.api as uapi
import wadler_lindig as wl
from astropy.units import dimensionless_unscaled as one
from jaxtyping import ArrayLike
from plum import add_promotion_rule

from .base import AbstractQuantity, ArrayLikeSequence, same_unit_label
from .quantity import Quantity
from .register_ufuncs import _UFUNC_REGISTRY
from .value import TRACED_VALUE_MSG, StaticValue
from unxt.units import AbstractUnit

# What JAX cuts to 32 bits, unless ``jax_enable_x64`` is set
_WIDE = tuple(np.dtype(t) for t in ("int64", "uint64", "float64", "complex128"))

# NumPy functions of one quantity whose result has its unit
_KEEPS_UNIT = (np.sum, np.mean, np.max, np.min, np.amax, np.amin)


def _is_narrowed(x: Any, /) -> bool:
    """Whether `x` is a static quantity that JAX, as configured, cuts to 32 bits."""
    if not isinstance(x, StaticQuantity):
        return False
    dtype = x.value.array.dtype
    return dtype in _WIDE and jax.dtypes.canonicalize_dtype(dtype) != dtype


def _is_plain(x: Any, /) -> bool:
    """Whether `x` is a Python number, or a NumPy scalar or array of numbers."""
    # Exact types: an `astropy.units.Quantity` is an `ndarray` too.
    exact = (bool, int, float, complex, np.ndarray)
    dtype = getattr(x, "dtype", np.dtype(float))  # Python numbers have none
    return (
        (type(x) in exact or isinstance(x, np.generic))
        and dtype.kind in "biufc"
        and dtype.char not in "gG"  # JAX has no long double, so refuse it there
    )


def _arithmetic(func: np.ufunc, x: Any, y: Any, /) -> Any:
    """Return ``func(x, y)`` computed by NumPy, or None to leave it to JAX.

    NumPy computes it if one operand is a static quantity that JAX would narrow
    and the other is a plain number or array. JAX would round that other one to 32
    bits before a rule for quantities sees it.
    """
    if _is_narrowed(x) and _is_plain(y):
        q = x
    elif _is_narrowed(y) and _is_plain(x):
        q = y
    else:
        return None
    if func in (np.add, np.subtract):  # a plain number has no unit
        q = uapi.uconvert(one, q)
    value = q.value.array
    if _is_plain(y):
        return StaticQuantity(func(value, y), q.unit)
    return StaticQuantity(func(x, value), q.unit**-1 if func is np.divide else q.unit)


def _in_numpy(func: Any, args: Any, kwargs: Any, /) -> Any:
    """Evaluate a NumPy function in NumPy, or return None to leave it to JAX."""
    if func in _KEEPS_UNIT:
        if (
            len(args) in (1, 2)
            and _is_narrowed(args[0])
            and kwargs.keys() <= {"axis", "keepdims"}
        ):
            q, *axis = args
            return StaticQuantity(func(q.value.array, *axis, **kwargs), q.unit)
    elif func is np.concatenate and len(args) in (1, 2) and kwargs.keys() <= {"axis"}:
        qs, *axis = args
        if (
            isinstance(qs, (list, tuple))
            and all(isinstance(q, StaticQuantity) for q in qs)
            and any(map(_is_narrowed, qs))
        ):
            unit = qs[0].unit
            arrays = [uapi.ustrip(unit, q) for q in qs]
            return StaticQuantity(func(arrays, *axis, **kwargs), unit)
    return None


@final
class StaticQuantity(AbstractQuantity):
    """A non-parametric quantity whose value is always a static NumPy array.

    Unlike `~unxt.Quantity`, its value is stored as a static (hashable) NumPy
    array, which lets a `StaticQuantity` be passed as a static argument to a
    `jax.jit`-compiled function. It accepts Python scalars and array-like
    inputs convertible to NumPy arrays; a concrete (eager) JAX array is
    materialised back to NumPy, and only a *traced* value -- which cannot be
    static -- is rejected.

    Examples
    --------
    >>> import numpy as np
    >>> import unxt as u

    Basic construction:

    >>> q = u.StaticQuantity(np.array([1.0, 2.0]), "m")
    >>> q
    StaticQuantity(array([1., 2.]), unit='m')

    Values are static and hashable:

    >>> isinstance(hash(q), int)
    True

    A concrete JAX array is materialised back to NumPy (a static value is just
    data); only *traced* values (under ``jit``/``vmap``/``grad``) are rejected:

    >>> import jax.numpy as jnp
    >>> u.StaticQuantity(jnp.array([1.0, 2.0]), "m")
    StaticQuantity(array([1., 2.], dtype=float32), unit='m')

    A 64-bit value is kept as it is, also by comparisons between static
    quantities, and by ``+``, ``-``, ``*`` and ``/`` with static quantities of the
    same dtype, NumPy values and Python numbers. The same holds for `numpy.sum`,
    `numpy.mean`, `numpy.max`, `numpy.min` and `numpy.concatenate` of a list
    of static quantities, with no arguments other than ``axis`` and ``keepdims``.
    The dtype follows NumPy, so ``int64`` with a NumPy ``uint64`` gives ``float64``.

    JAX takes part in the rest: arithmetic between static quantities of two
    dtypes, the quotient of two static integers, floor division, remainder,
    powers that are not integers and other NumPy functions. It uses 32 bits
    unless ``jax_enable_x64`` is set, so the result can lose digits, or be wrong
    for a large integer.

    >>> -u.StaticQuantity(np.int64(2**40), "m")
    StaticQuantity(array(-1099511627776), unit='m')

    >>> q64 = u.StaticQuantity(np.array([1.0, 2.0]), "m")
    >>> (2 * q64).dtype, np.sum(q64).dtype
    (dtype('float64'), dtype('float64'))

    The Wadler-Lindig representation hides the internal static wrapper:

    >>> import wadler_lindig as wl
    >>> wl.pprint(q, short_arrays=False)
    StaticQuantity(array([1., 2.]), unit='m')

    """

    value: StaticValue = eqx.field(  # type: ignore[assignment]
        static=True, converter=StaticValue.from_
    )
    """The static value of the `AbstractQuantity`."""

    unit: AbstractUnit = eqx.field(static=True, converter=uapi.unit)
    """The unit associated with this value."""

    @classmethod
    def _mk(cls, *, value: Any, unit: AbstractUnit) -> "StaticQuantity":
        """Build a `StaticQuantity`, converting the value but not the unit.

        `AbstractQuantity._mk` writes the fields verbatim. That is unsound here
        for the *value*: primitive rules hand this class the output of a
        `jax.lax` operation like any other quantity, and that field is the one
        thing the whole class is built on being static, so a raw array must not
        reach it. The unit needs no such care -- ``_mk``'s contract is that
        callers pass an already-normalised unit, and both callers (`revalue`
        and ``enable_materialise``) take one straight off another quantity.

        Rather than route back through the checked constructor, which costs two
        `plum`-dispatched converters plus `equinox`'s ``__init__`` machinery
        (~29us on a NumPy value, ~114us on a JAX one), inline the type switch
        from `StaticValue.from_`. `StaticQuantity` is `~typing.final` and has
        exactly two fields, so the signature can name them rather than take
        ``**fields``, and the switch has only three arms. ~1-2us.

        Inlining is the one liberty taken here, so `StaticValue.from_` shares
        `TRACED_VALUE_MSG` with this method, and
        ``test_mk_matches_static_value_from_`` pins the two together over every
        arm.

        Examples
        --------
        >>> import jax, jax.numpy as jnp
        >>> import numpy as np
        >>> import unxt as u
        >>> from unxt._src.quantity.base import revalue

        A concrete value is materialised, not stored raw:

        >>> q = u.StaticQuantity(np.array([1.0, 2.0]), "m")
        >>> revalue(q, jnp.asarray([3.0, 4.0])).value
        StaticValue(array([3., 4.], dtype=float32))

        A traced value is still rejected:

        >>> try:
        ...     jax.jit(lambda v: revalue(q, v))(jnp.asarray([3.0, 4.0]))
        ... except TypeError as e:
        ...     print(e)
        StaticQuantity cannot hold a traced JAX value; use Quantity under jit/vmap/grad.

        """
        if not isinstance(value, StaticValue):
            if isinstance(value, jax.core.Tracer):
                raise TypeError(TRACED_VALUE_MSG)
            # `StaticValue.__init__` does the `np.asarray`, so this one arm
            # covers NumPy, array-likes, scalars and concrete `jax.Array`.
            value = StaticValue(value)
        return cls.__make__(value=value, unit=unit)

    def __hash__(self) -> int:
        """Return the hash of the quantity."""
        return hash((self.value, self.unit))

    def __eq__(self, other: Any, /) -> Any:  # type: ignore[override]
        """Return structural equality for static quantities.

        Non-static operands fall through to `AbstractQuantity.__eq__`, which is
        array-valued -- hence the `Any` return, matching the base method.
        """
        if isinstance(other, StaticQuantity):
            # Label, not physical, equality -- see `same_unit_label`.
            return same_unit_label(self.unit, other.unit) and self.value == other.value
        return super().__eq__(other)

    # ---------------------------------------------------------------
    # 64-bit values

    def __add__(self, other: Any) -> Any:
        out = _arithmetic(np.add, self, other)
        return super().__add__(other) if out is None else out

    def __radd__(self, other: Any) -> Any:
        out = _arithmetic(np.add, other, self)
        return super().__radd__(other) if out is None else out

    def __sub__(self, other: Any) -> Any:
        out = _arithmetic(np.subtract, self, other)
        return super().__sub__(other) if out is None else out

    def __rsub__(self, other: Any) -> Any:
        out = _arithmetic(np.subtract, other, self)
        return super().__rsub__(other) if out is None else out

    def __mul__(self, other: Any) -> Any:
        out = _arithmetic(np.multiply, self, other)
        return super().__mul__(other) if out is None else out

    def __rmul__(self, other: Any) -> Any:
        out = _arithmetic(np.multiply, other, self)
        return super().__rmul__(other) if out is None else out

    def __truediv__(self, other: Any) -> Any:
        out = _arithmetic(np.divide, self, other)
        return super().__truediv__(other) if out is None else out

    def __rtruediv__(self, other: Any) -> Any:
        out = _arithmetic(np.divide, other, self)
        return super().__rtruediv__(other) if out is None else out

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        """Dispatch to `quaxed.numpy`, or stay in NumPy to keep 64 bits."""
        out = _in_numpy(func, args, kwargs)
        if out is not None:
            return out
        return super().__array_function__(func, types, args, kwargs)

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        """Dispatch to `quaxed.numpy`, as the operators do."""
        binary = (np.add, np.subtract, np.multiply, np.divide)
        registered = ufunc in _UFUNC_REGISTRY  # that handler goes first
        if ufunc in binary and method == "__call__" and not kwargs and not registered:
            out = _arithmetic(ufunc, *inputs)
            if out is not None:
                return out
        return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)

    def __pdoc__(self, *, show_wrapper: bool = False, **kwargs: Any) -> wl.AbstractDoc:
        """Return the Wadler-Lindig representation of this class."""
        return super().__pdoc__(show_wrapper=False, **kwargs)


add_promotion_rule(StaticQuantity, StaticQuantity, StaticQuantity)
add_promotion_rule(StaticQuantity, Quantity, Quantity)


@AbstractQuantity.from_.dispatch
def from_(
    cls: type[StaticQuantity],
    value: ArrayLike | ArrayLikeSequence,
    unit: Any,
    /,
    *,
    dtype: Any = None,
) -> StaticQuantity:
    """Construct a `StaticQuantity`, keeping the value on NumPy dtypes.

    The generic ``AbstractQuantity.from_`` routes the value through
    ``jnp.asarray``, which applies JAX's x64-disabled dtype rules and silently
    downcasts int64 / float64 to int32 / float32. A `StaticQuantity` stores its
    value verbatim, so hand the value straight to ``__init__`` and let the
    ``StaticValue.from_`` converter convert it -- that preserves the NumPy
    dtype. Delegating (rather than calling ``np.asarray`` here) also keeps
    ``.from_`` and ``__init__`` under the *same* policy for JAX inputs, instead
    of materialising an array the constructor would reject.
    (The keyword-``unit`` overload delegates here, so it is covered too.)

    Examples
    --------
    >>> import numpy as np
    >>> import unxt as u

    >>> u.StaticQuantity.from_(
    ...     np.array([1, 2, 3], dtype=np.int64), "m"
    ... ).value.array.dtype
    dtype('int64')

    ``.from_`` applies the *same* JAX-input policy as ``__init__`` -- it
    delegates rather than converting first, so the two cannot drift:

    >>> import jax.numpy as jnp
    >>> u.StaticQuantity.from_(jnp.array([1.0, 2.0]), "m")
    StaticQuantity(array([1., 2.], dtype=float32), unit='m')

    """
    # ``dtype=None`` means "keep the value's own dtype"; only re-cast when the
    # caller explicitly asks. The converter does the array conversion.
    if dtype is not None:
        value = np.asarray(value, dtype=dtype)
    return cls(value, unit)
