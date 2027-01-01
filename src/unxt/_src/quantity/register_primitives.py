"""Register JAX primitive support for the unxt quantity classes."""
# pylint: disable=import-error, too-many-lines

__all__: tuple[str, ...] = ()

from functools import partial
from math import prod
from typing import Any, Literal, SupportsIndex, TypeAlias, overload

import jax
import jax.tree as jt
import numpy as np
import quax
from astropy.units import (  # pylint: disable=no-name-in-module
    CompositeUnit,
    FunctionUnitBase,
    UnitConversionError,
    dimensionless_unscaled as one,
    radian,
)
from jax import lax, numpy as jnp
from jax._src.lax import linalg as lax_linalg
from jax.extend.core.primitives import add_jaxvals_p
from jaxtyping import Array, ArrayLike, DTypeLike, Int
from plum import convert, promote, type_unparametrized as type_np
from quax._compat import jit_p
from quax._primitives import jit_quax
from unxts.api import (
    is_unit_convertible,
    uconvert,
    uconvert_value,
    unit,
    unit_of,
    ustrip,
)

import quaxed.lax as qlax

from .base import AbstractQuantity as ABCQ, revalue, update_value  # noqa: N814
from .base_angle import AbstractAngle
from .flag import AllowValue
from .quantity import Q, Quantity
from .static_quantity import StaticQuantity
from .value import StaticValue
from unxt._src.units import AbstractUnit
from unxt._src.utils import (
    error_if_else_nan,
    known_value,
    promote_dtypes,
    promote_dtypes_if_needed,
)

# JAX can bind axis params as NumPy integers (e.g. ``(np.int64(1),)``), not only
# ``int``; ``SupportsIndex`` admits both.
Axes: TypeAlias = tuple[SupportsIndex, ...]

#: The running JAX release, e.g. ``(0, 11, 2)``.
JAX_VERSION: tuple[int, ...] = jax.version.__version_info__

# Every JAX version guard below compares against `JAX_VERSION`, naming the
# release that introduced the primitive it guards. Never probe with `hasattr`:
# that hides *which* release changed, so the shim can never confidently be
# deleted. When `pyproject.toml`'s `jax>=` floor rises past one of these, the
# guard is a constant and should go -- `test_version_guards.py` fails to say so.

mul_qbind = quax.quaxify(lax.mul_p.bind)


def _to_val_rad_or_one(q: ABCQ) -> ArrayLike:
    return ustrip(radian if is_unit_convertible(q.unit, radian) else one, q)


def _exact(np_func: Any, jax_func: Any, /, *values: ArrayLike) -> ArrayLike:
    """``jax_func(*values)``, or ``np_func`` where JAX would narrow a value.

    A `StaticQuantity` holds NumPy values, 64-bit ones included. Without
    ``jax_enable_x64`` JAX cuts those to 32 bits, which turns ``2**40`` into 0.

    A traced value needs JAX, and a JAX float is already rounded, so an operation
    with either of those is left to JAX.
    """
    is_np = [isinstance(v, (np.ndarray, np.generic)) for v in values]
    narrows = any(
        n and jax.dtypes.canonicalize_dtype(v.dtype) != v.dtype
        for n, v in zip(is_np, values, strict=True)
    )
    if narrows and all(
        n or (not isinstance(v, jax.core.Tracer) and np.asarray(v).dtype.kind in "iub")
        for n, v in zip(is_np, values, strict=True)
    ):
        return np_func(*map(np.asarray, values))
    return jax_func(*values)


def _as_traceable(q: ABCQ, /) -> ABCQ:
    """``q``, or a `Quantity` if ``q`` is a `StaticQuantity`.

    A rule's result may be traced, which a `StaticQuantity` cannot hold.
    """
    return Q(ustrip(q), unit=q.unit) if isinstance(q, StaticQuantity) else q


def _require_one_unit(op_name: str, /, *operands: ABCQ) -> None:
    """Refuse a quantity with a unit per entry, such as `unxts.linalg`'s matrices.

    Writing one into another array moves its entries, and their units would not
    follow.
    """
    if not all(isinstance(q.unit, AbstractUnit) for q in operands):
        msg = f"{op_name} does not support a quantity with a unit for each entry."
        raise NotImplementedError(msg)


def _has_reference(x: Any, /) -> bool:
    """Whether unit ``x`` is logarithmic with a reference level, like ``mag(AB)``.

    Plain ``mag`` and ``dex`` have none: they measure a ratio.
    """
    return isinstance(x, FunctionUnitBase) and not is_unit_convertible(
        x.physical_unit, one
    )


def _sum_units(x: Any, y: Any, /, *, subtract: bool) -> tuple[Any, Any, Any]:
    """Units to read ``x`` and ``y`` in for ``x + y`` or ``x - y``, and the result's.

    For most units these are all ``x``. A logarithmic unit with a reference level,
    like ``mag(AB)``, is different: its values are positions on a scale, and the
    difference of two positions has no reference level. So:

    - ``mag(AB) - mag(AB)`` is ``mag``
    - ``mag(AB) +/- mag`` and ``mag + mag(AB)`` are ``mag(AB)``
    - ``mag(AB) + mag(AB)`` stays ``mag(AB)``, so that an average such as
      ``(m1 + m2) / 2`` or ``w * m1 + (1 - w) * m2`` has the right unit

    Astropy labels the last one ``mag(AB2)`` and the average ``mag(AB)``, by
    raising the reference to the scale factor. A traced factor has no known value,
    so that is not possible here.
    """
    x_ref, y_ref = _has_reference(x), _has_reference(y)
    if x_ref and y_ref:
        return x, x, (x.function_unit if subtract else x)
    if x_ref and is_unit_convertible(x.function_unit, y):
        return x, x.function_unit, x
    if y_ref and not subtract and is_unit_convertible(y.function_unit, x):
        return y.function_unit, y, y
    if x_ref or y_ref:
        op = "subtract" if subtract else "add"
        msg = (
            f"cannot {op} {str(x)!r} and {str(y)!r}: a logarithmic unit with a "
            "reference level only combines with another one, or with a difference "
            "on the same scale. Convert one operand first."
        )
        raise UnitConversionError(msg)
    return x, x, x


def _require_dimensionless_bitwise(op_name: str, /, *operands: Any) -> None:
    """Raise a clear error if a bitwise/logical op gets dimensionful operands.

    These ops require dimensionless operands. Without this check ``ustrip(one, x)``
    leaks astropy's confusing "<unit> and '' are not convertible" message -- which,
    for ``Q(bool, "m") + Q(bool, "m")`` (JAX lowers a bool ``+`` to ``or_p``),
    wrongly implies a dimensionless operand the user never wrote.

    Guards every bitwise/logical entry point -- the two-quantity, quantity/array,
    and unary overloads -- so the error is consistently clear regardless of which
    operand carries the unit. A plain array operand (``unit_of`` returns ``None``)
    is inherently dimensionless.

    A *scaled*-dimensionless unit (e.g. ``%``) is refused too: converting it to
    ``""`` rescales the integer bit pattern into a float, which is meaningless.
    """
    units = [unit_of(o) for o in operands]
    if all(u is None or (u.is_equivalent(one) and u.to(one) == 1) for u in units):
        return
    got = " and ".join(repr("" if u is None else str(u)) for u in units)
    msg = f"{op_name} requires unscaled dimensionless quantities, got units {got}"
    raise ValueError(msg)


def _value_vs_raw(q: ABCQ) -> ArrayLike:
    """``q``'s value for comparing against a raw (dimensionless) operand.

    A dimensionless ``q`` is taken in true units, so a scaled one (``%``,
    ``km / m``) compares by value, not by its stored number. A dimensionful ``q``
    may only be compared to 0 or +/-inf (see ``_unit_independent``); those values
    are unit-independent, so its own unit gets them right.
    """
    return ustrip(one if is_unit_convertible(one, q.unit) else q.unit, q)


def _unit_independent(v: ArrayLike) -> Array | np.bool:
    """Whether every element of raw ``v`` is 0 or +/-inf.

    Only these raw values mean the same in every unit (``0 m == 0 km``,
    ``inf m == inf km``), so only they can be compared with a dimensionful
    quantity.

    For a constant, such as the 0 in ``q > 0``, this is known even under
    `jax.jit`, so the comparison needs no run-time check.
    """
    if (known := known_value(v)) is not None:
        return np.all((known == 0) | np.isinf(known))
    v = jnp.asarray(v)
    return jnp.all((v == 0) | jnp.isinf(v))


def _reduce_ratio(x: ABCQ, /) -> ABCQ:
    """Convert ``x`` to unit one if its unit is a ratio like ``km / m``.

    Whole numbers of ``km / m`` are not whole numbers, so rounding in that unit is
    wrong: ``5 km / 300 m`` is 16.7, but is stored as 0.0167. A dimensionless unit
    with a name, such as ``%``, was chosen by someone and is kept.
    """
    is_ratio = isinstance(x.unit, CompositeUnit) and len(x.unit.bases) > 0
    if is_ratio and is_unit_convertible(x.unit, one):
        return type_np(x)(ustrip(one, x), unit=one)
    return x


def _as_dimensionless_like(q: ABCQ, value: ArrayLike) -> ABCQ:
    """Wrap a dimensionless-valued result as a dimensionless quantity like ``q``.

    Used by primitives whose result is genuinely dimensionless, for either of
    two reasons:

    - **comparisons**, whose boolean result is dimensionless however the
      operands were stripped (e.g. ``eq_p_qq`` strips to ``x``'s own unit via
      ``ustrip(x)`` / ``ustrip(x.unit, y)``, not to ``one``); or
    - **transcendental / bitwise** functions, whose operand *is* first stripped
      to true-dimensionless via ``ustrip(one, x)``.

    Either way the result must carry ``unit=one``. Returning it via
    ``replace(q, ...)`` would instead keep ``q``'s (possibly *scaled*, e.g.
    ``%`` or ``km / m``) unit label and silently re-apply that scale on
    read-back.

    The result shares the namespace of the quantity operand. The Array API does
    not require this, but code that infers one namespace from all of its inputs
    (``xarray``, ``array_api_compat``) rejects a mix of ``quaxed.numpy`` and
    ``jax.numpy`` arrays, so a mask must stay a quantity to be combined with the
    operands again.
    Some subtypes cannot represent the result, though, and for those we fall
    back to a plain dimensionless :class:`Quantity` -- which is why the
    construction below catches both exception types:

    - :class:`Angle` constrains its *unit* (it must be angular), so building one
      with ``unit=one`` raises :exc:`ValueError`.
    - :class:`StaticQuantity` constrains its *value* (a static NumPy array, not
      a tracer) -- it is perfectly happy being dimensionless. It only reaches
      the fallback under ``jit``/``vmap``, where the traced value raises
      :exc:`TypeError`.
    """
    try:
        return type_np(q)(value, unit=one)
    except (ValueError, TypeError):
        return Q(value, unit=one)


################################################################################
# Registering Primitives

# ==============================================================================


@quax.register(lax.abs_p)
def abs_p(x: ABCQ, /) -> ABCQ:
    """Absolute value of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q(-1, "m")
    >>> jnp.abs(q)
    Quantity(Array(1, dtype=int32...), unit='m')
    >>> abs(q)
    Quantity(Array(1, dtype=int32...), unit='m')

    >>> q = u.quantity.Quantity(-1, "m")
    >>> jnp.abs(q)
    Quantity(Array(1, dtype=int32...), unit='m')
    >>> abs(q)
    Quantity(Array(1, dtype=int32...), unit='m')

    """
    return revalue(x, _exact(np.abs, lax.abs, ustrip(x)))


# ==============================================================================


@quax.register(lax.acos_p)
def acos_p_aq(x: ABCQ, /) -> ABCQ:
    """Inverse cosine of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as xp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(-1, "")
    >>> jnp.acos(q).round(4)
    Quantity(Array(3.1416, dtype=float32...), unit='rad')

    >>> q = u.Q(-1, "")
    >>> jnp.acos(q).round(4)
    Quantity(Array(3.1416, dtype=float32...), unit='rad')

    """
    x_ = ustrip(one, x)
    return type_np(x)(value=lax.acos(x_), unit=radian)


# ==============================================================================


@quax.register(lax.acosh_p)
def acosh_p_aq(x: ABCQ, /) -> ABCQ:
    """Inverse hyperbolic cosine of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(2.0, "")
    >>> jnp.acosh(q)
    Quantity(Array(1.316958, dtype=float32...), unit='rad')

    >>> q = u.Q(2.0, "")
    >>> jnp.acosh(q)
    Quantity(Array(1.316958, dtype=float32...), unit='rad')

    """
    x_ = ustrip(one, x)
    return type_np(x)(value=lax.acosh(x_), unit=radian)


# ==============================================================================
# Addition


@quax.register(lax.add_p)
def add_p_aqaq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Add two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1, "km")
    >>> q2 = u.quantity.Quantity(500.0, "m")
    >>> jnp.add(q1, q2)
    Quantity(Array(1.5, dtype=float32...), unit='km')
    >>> q1 + q2
    Quantity(Array(1.5, dtype=float32...), unit='km')

    >>> q1 = u.Q(1, "km")
    >>> q2 = u.Q(500.0, "m")
    >>> jnp.add(q1, q2)
    Quantity(Array(1.5, dtype=float32...), unit='km')
    >>> q1 + q2
    Quantity(Array(1.5, dtype=float32...), unit='km')

    >>> q1 = u.quantity.Quantity(1, "km")
    >>> q2 = u.Q(500.0, "m")
    >>> jnp.add(q1, q2)
    Quantity(Array(1.5, dtype=float32...), unit='km')
    >>> q1 + q2
    Quantity(Array(1.5, dtype=float32...), unit='km')

    A magnitude plus a magnitude difference is a magnitude:

    >>> u.Q(19.0, "mag(AB)") + u.Q(1.0, "mag")
    Quantity(Array(20., dtype=float32...), unit='mag(AB)')

    """
    x, y = promote(x, y)
    x_unit, y_unit, out_unit = _sum_units(x.unit, y.unit, subtract=False)

    # Strip the units to add the values.
    xv = ustrip(x_unit, x)
    yv = ustrip(y_unit, y)  # this can change the dtype
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)

    if out_unit is x.unit:
        return revalue(x, xv + yv)
    return type_np(x)(xv + yv, unit=out_unit)


@quax.register(lax.add_p)
def add_p_vaq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Add a value and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.asarray(500)

    `unxt.Quantity`:

    >>> y = u.quantity.Quantity(1.0, "km")

    >>> try:
    ...     jnp.add(x, y)
    ... except Exception as e:
    ...     print(e)
    'km' (length) and '' (dimensionless) are not convertible

    >>> try:
    ...     x + y
    ... except Exception as e:
    ...     print(e)
    'km' (length) and '' (dimensionless) are not convertible

    >>> y = u.quantity.Quantity(100.0, "")
    >>> jnp.add(x, y)
    Quantity(Array(600., dtype=float32...), unit='')

    >>> x + y
    Quantity(Array(600., dtype=float32...), unit='')

    >>> q2 = u.quantity.Quantity(1.0, "km")
    >>> q3 = u.quantity.Quantity(1_000.0, "m")
    >>> jnp.add(x, q2 / q3)
    Quantity(Array(501., dtype=float32...), unit='')

    `unxt.Quantity` (via ``u.Q``):

    >>> x = jnp.asarray(500.0)
    >>> q2 = u.Q(1.0, "km")
    >>> try:
    ...     x + q2
    ... except Exception as e:
    ...     print(e)
    'km' (length) and '' (dimensionless) are not convertible

    >>> q2 = u.Q(100.0, "")
    >>> jnp.add(x, q2)
    Quantity(Array(600., dtype=float32...), unit='')

    >>> x + q2
    Quantity(Array(600., dtype=float32...), unit='')

    >>> q2 = u.Q(1.0, "km")
    >>> q3 = u.Q(1_000.0, "m")
    >>> jnp.add(x, q2 / q3)
    Quantity(Array(501., dtype=float32...), unit='')

    """
    y = uconvert(one, y)
    return revalue(y, _exact(np.add, jnp.add, x, ustrip(y)))


@quax.register(lax.add_p)
def add_p_aqv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Add a quantity and a value.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> y = jnp.asarray(500)

    `unxt.Quantity`:

    >>> q1 = u.quantity.Quantity(1.0, "km")

    >>> try:
    ...     jnp.add(q1, y)
    ... except Exception as e:
    ...     print(e)
    'km' (length) and '' (dimensionless) are not convertible

    >>> try:
    ...     q1 + y
    ... except Exception as e:
    ...     print(e)
    'km' (length) and '' (dimensionless) are not convertible

    >>> q1 = u.quantity.Quantity(100.0, "")
    >>> jnp.add(q1, y)
    Quantity(Array(600., dtype=float32...), unit='')

    >>> q1 + y
    Quantity(Array(600., dtype=float32...), unit='')

    >>> q2 = u.quantity.Quantity(1.0, "km")
    >>> q3 = u.quantity.Quantity(1_000.0, "m")
    >>> jnp.add(q2 / q3, y)
    Quantity(Array(501., dtype=float32...), unit='')

    `unxt.Quantity` (via ``u.Q``):

    >>> q1 = u.Q(1.0, "km")

    >>> try:
    ...     jnp.add(q1, y)
    ... except Exception as e:
    ...     print(e)
    'km' (length) and '' (dimensionless) are not convertible

    >>> try:
    ...     q1 + y
    ... except Exception as e:
    ...     print(e)
    'km' (length) and '' (dimensionless) are not convertible

    >>> q1 = u.Q(100.0, "")
    >>> jnp.add(q1, y)
    Quantity(Array(600., dtype=float32...), unit='')

    >>> q1 + y
    Quantity(Array(600., dtype=float32...), unit='')

    >>> q2 = u.Q(1.0, "km")
    >>> q3 = u.Q(1_000.0, "m")
    >>> jnp.add(q2 / q3, y)
    Quantity(Array(501., dtype=float32...), unit='')

    """
    x = uconvert(one, x)
    return revalue(x, _exact(np.add, jnp.add, ustrip(x), y))


# ==============================================================================


@quax.register(add_jaxvals_p)
def add_jaxvals_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Add two quantities using the ``jax.interpreters.ad.add_jaxvals_p``.

    Examples
    --------
    >>> import jax
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.Q(1, "km")
    >>> q2 = u.Q(500.0, "m")

    >>> @jax.jit
    ... def f(x, y):
    ...     return add_jaxvals_p_qq(x, y)

    >>> f(q1, q2)
    Quantity(Array(1.5, dtype=float32), unit='km')

    """
    xv, yv = ustrip(x), ustrip(x.unit, y)
    xv, yv = promote_dtypes(xv, yv)
    return revalue(x, add_jaxvals_p.bind(xv, yv))  # type: ignore[no-untyped-call]


# ==============================================================================


@quax.register(lax.and_p)
def and_p_aq(x1: ABCQ, x2: ABCQ, /) -> ABCQ:
    """Bitwise AND of two quantities.

    The result is a dimensionless quantity sharing the namespace of the inputs.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x1 = u.quantity.Quantity(1, "")
    >>> x2 = u.quantity.Quantity(2, "")
    >>> jnp.bitwise_and(x1, x2)
    Quantity(Array(0, dtype=int32...), unit='')

    >>> x1 = u.Q(1, "")
    >>> x2 = u.Q(2, "")
    >>> jnp.bitwise_and(x1, x2)
    Quantity(Array(0, dtype=int32...), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical and", x1, x2)
    return _as_dimensionless_like(x1, lax.and_p.bind(ustrip(one, x1), ustrip(one, x2)))


@quax.register(lax.and_p)
def and_p_qv(x1: ABCQ, x2: ArrayLike, /) -> ABCQ:
    """Bitwise AND of a dimensionless quantity and an array.

    A quantity operand keeps the result in the same quantity namespace:
    the result is a dimensionless quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q([True, False, True], "")
    >>> arr = jnp.asarray([True, True, False])
    >>> jnp.logical_and(q, arr)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical and", x1, x2)
    return _as_dimensionless_like(x1, lax.and_p.bind(ustrip(one, x1), x2))


@quax.register(lax.and_p)
def and_p_vq(x1: ArrayLike, x2: ABCQ, /) -> ABCQ:
    """Bitwise AND of an array and a dimensionless quantity.

    See :func:`and_p_qv`: a quantity operand keeps the result dimensionless.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> arr = jnp.asarray([True, True, False])
    >>> q = u.Q([True, False, True], "")
    >>> jnp.logical_and(arr, q)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical and", x1, x2)
    return _as_dimensionless_like(x2, lax.and_p.bind(x1, ustrip(one, x2)))


# ==============================================================================


@quax.register(lax.approx_top_k_p)
def approx_top_k_p(x: ABCQ, /, **kwargs: Any) -> list[ABCQ | Array]:
    """Approximate top-k of a quantity.

    ``approx_top_k_p`` has ``multiple_results=True``: it returns
    ``[values, indices]``. Only the values carry the operand's unit; the indices
    are a raw ``int`` array (dimensionless), like plain JAX.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> x = u.quantity.Quantity([1.0, 2, 3], "m")
    >>> qlax.approx_max_k(x, k=2)
    [Quantity(Array([3., 2.], dtype=float32), unit='m'),
     Array([2, 1], dtype=int32)]

    """
    vals, idx = lax.approx_top_k_p.bind(ustrip(x), **kwargs)  # type: ignore[no-untyped-call]
    return [revalue(x, vals), idx]


# ==============================================================================


@quax.register(lax.argmax_p)
def argmax_p(
    operand: ABCQ, /, *, axes: SupportsIndex | Axes, index_dtype: DTypeLike
) -> Array:
    """Argmax of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = u.Q([1, 2, 3], "m")
    >>> jnp.argmax(x)
    Array(2, dtype=int32)

    >>> x = u.quantity.Quantity([1, 2, 3], "m")
    >>> jnp.argmax(x)
    Array(2, dtype=int32)

    """
    return lax.argmax_p.bind(ustrip(operand), axes=axes, index_dtype=index_dtype)


# ==============================================================================


@quax.register(lax.argmin_p)
def argmin_p(
    operand: ABCQ, *, axes: SupportsIndex | Axes, index_dtype: DTypeLike
) -> Array:
    """Argmin of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = u.Q([1, 2, 3], "m")
    >>> jnp.argmin(x)
    Array(0, dtype=int32)

    >>> x = u.quantity.Quantity([1, 2, 3], "m")
    >>> jnp.argmin(x)
    Array(0, dtype=int32)

    """
    return lax.argmin_p.bind(ustrip(operand), axes=axes, index_dtype=index_dtype)


# ==============================================================================


@quax.register(lax.asin_p)
def asin_p_aq(x: ABCQ) -> ABCQ:
    """Inverse sine of a quantity.

    The result shares the input's namespace (a parametric-quantity input
    yields a parametric quantity), so a separate parametric registration is
    unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "")
    >>> jnp.asin(q)
    Quantity(Array(1.5707964, dtype=float32...), unit='rad')

    >>> q = u.Q(1, "")
    >>> jnp.asin(q)
    Quantity(Array(1.5707964, dtype=float32...), unit='rad')

    """
    return type_np(x)(lax.asin(ustrip(one, x)), unit=radian)


# ==============================================================================


@quax.register(lax.asinh_p)
def asinh_p_aq(x: ABCQ) -> ABCQ:
    """Inverse hyperbolic sine of a quantity.

    The result shares the input's namespace, so a separate parametric
    parametric-quantity registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(2, "")
    >>> jnp.asinh(q)
    Quantity(Array(1.4436355, dtype=float32...), unit='rad')

    >>> q = u.Q(2, "")
    >>> jnp.asinh(q)
    Quantity(Array(1.4436355, dtype=float32...), unit='rad')

    """
    return type_np(x)(lax.asinh(ustrip(one, x)), unit=radian)


# ==============================================================================


@quax.register(lax.atan2_p)
def atan2_p_aqaq(x: ABCQ, y: ABCQ) -> ABCQ:
    """Arctangent2 of two quantities.

    The result shares the (promoted) first operand's namespace; a
    parametric-quantity input yields a parametric quantity, so a separate
    parametric registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1, "m")
    >>> q2 = u.quantity.Quantity(3.0, "m")
    >>> jnp.atan2(q1, q2)
    Quantity(Array(0.32175055, dtype=float32...), unit='rad')

    >>> q1 = u.Q(1, "m")
    >>> q2 = u.Q(3.0, "m")
    >>> jnp.atan2(q1, q2)
    Quantity(Array(0.32175055, dtype=float32...), unit='rad')

    """
    x, y = promote(x, y)  # e.g. Distance -> Quantity
    yv = ustrip(x.unit, y)
    return type_np(x)(lax.atan2(ustrip(x), yv), unit=radian)


# ---------------------------


@quax.register(lax.atan2_p)
def atan2_p_vaq(x: ArrayLike, y: ABCQ) -> ABCQ:
    """Arctangent2 of a value and a (dimensionless) quantity.

    The result shares ``y``'s namespace, so a separate parametric-quantity
    registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> x1 = jnp.asarray(1.0)

    >>> q2 = u.quantity.Quantity(3, "")
    >>> jnp.atan2(x1, q2)
    Quantity(Array(0.32175055, dtype=float32...), unit='rad')

    >>> q2 = u.Q(3, "")
    >>> jnp.atan2(x1, q2)
    Quantity(Array(0.32175055, dtype=float32...), unit='rad')

    """
    yv = ustrip(one, y)
    return type_np(y)(lax.atan2(x, yv), unit=radian)


# ---------------------------


@quax.register(lax.atan2_p)
def atan2_p_aqv(x: ABCQ, y: ArrayLike) -> ABCQ:
    """Arctangent2 of a (dimensionless) quantity and a value.

    The result shares ``x``'s namespace, so a separate parametric-quantity
    registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> x2 = jnp.asarray(3)

    >>> q1 = u.quantity.Quantity(1.0, "")
    >>> jnp.atan2(q1, x2)
    Quantity(Array(0.32175055, dtype=float32...), unit='rad')

    >>> q1 = u.Q(1.0, "")
    >>> jnp.atan2(q1, x2)
    Quantity(Array(0.32175055, dtype=float32...), unit='rad')

    """
    xv = ustrip(one, x)
    return type_np(x)(lax.atan2(xv, y), unit=radian)


# ==============================================================================


@quax.register(lax.atan_p)
def atan_p_aq(x: ABCQ) -> ABCQ:
    """Arctangent of a quantity.

    The result shares the input's namespace, so a separate parametric
    parametric-quantity registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(1, "")
    >>> jnp.atan(q)
    Quantity(Array(0.7853982, dtype=float32...), unit='rad')

    >>> q = u.Q(1, "")
    >>> jnp.atan(q)
    Quantity(Array(0.7853982, dtype=float32...), unit='rad')

    """
    return type_np(x)(lax.atan(ustrip(one, x)), unit=radian)


# ==============================================================================


@quax.register(lax.atanh_p)
def atanh_p_aq(x: ABCQ) -> ABCQ:
    """Inverse hyperbolic tangent of a quantity.

    The result shares the input's namespace, so a separate parametric
    parametric-quantity registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(2, "")
    >>> jnp.atanh(q)
    Quantity(Array(nan, dtype=float32...), unit='rad')

    >>> q = u.Q(2, "")
    >>> jnp.atanh(q)
    Quantity(Array(nan, dtype=float32...), unit='rad')

    """
    return type_np(x)(lax.atanh(ustrip(one, x)), unit=radian)


# ==============================================================================


@quax.register(lax.bessel_i0e_p)
def bessel_i0e_p(x: ABCQ, /, **kwargs: Any) -> ABCQ:
    r"""Return modified Bessel function of the first kind of order zero.

    Examples
    --------
    >>> import quaxed.lax as qlax

    >>> x = u.quantity.Quantity(1.0, "")
    >>> qlax.bessel_i0e(x)
    Quantity(Array(0.465759..., dtype=float32...), unit='')

    >>> x = u.Q(1.0, "")
    >>> qlax.bessel_i0e(x)
    Quantity(Array(0.465759..., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.bessel_i0e_p.bind(ustrip(one, x), **kwargs))


@quax.register(lax.bessel_i1e_p)
def bessel_i1e_p(x: ABCQ, /, **kwargs: Any) -> ABCQ:
    r"""Return modified Bessel function of the first kind of order one.

    Examples
    --------
    >>> import quaxed.lax as qlax

    >>> x = u.quantity.Quantity(1.0, "")
    >>> qlax.bessel_i1e(x)
    Quantity(Array(0.20791042, dtype=float32...), unit='')

    >>> x = u.Q(1.0, "")
    >>> qlax.bessel_i1e(x)
    Quantity(Array(0.20791042, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.bessel_i1e_p.bind(ustrip(one, x), **kwargs))


# ==============================================================================


@quax.register(lax.bitcast_convert_type_p)
def bitcast_convert_type_p(x: ABCQ, /, *, new_dtype: DTypeLike) -> ABCQ:
    """Bitcast convert type of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax

    >>> x = u.quantity.Quantity(1.0, "")
    >>> qlax.bitcast_convert_type(x, jnp.int16)
    Quantity(Array([    0, 16256], dtype=int16), unit='')

    >>> x = u.Q(1.0, "")
    >>> qlax.bitcast_convert_type(x, jnp.int16)
    Quantity(Array([    0, 16256], dtype=int16), unit='')

    A scaled-dimensionless quantity is bitcast in true units, so equal values
    give equal bits:

    >>> qlax.bitcast_convert_type(u.Q(100.0, "%"), jnp.int16)
    Quantity(Array([    0, 16256], dtype=int16), unit='')

    """
    # Bits are only comparable across quantities if taken in one fixed unit, and
    # a bit pattern must not carry a scale that later ops would re-apply.
    if x.unit.is_equivalent(one):
        value = lax.bitcast_convert_type_p.bind(ustrip(one, x), new_dtype=new_dtype)
        return _as_dimensionless_like(x, value)
    return revalue(x, lax.bitcast_convert_type_p.bind(ustrip(x), new_dtype=new_dtype))


# ==============================================================================


@quax.register(lax.broadcast_in_dim_p)
def broadcast_in_dim_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    """Broadcast a quantity in a specific dimension."""
    value = lax.broadcast_in_dim_p.bind(ustrip(operand), **kw)  # type: ignore[no-untyped-call,unused-ignore]
    return revalue(operand, value)


# ==============================================================================


@quax.register(lax.cbrt_p)
def cbrt_p_q(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Cube root of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(8, "m3")
    >>> jnp.cbrt(q)
    Quantity(Array(2., dtype=float32...), unit='m')

    >>> q = u.Q(8, "m3")
    >>> jnp.cbrt(q)
    Quantity(Array(2., dtype=float32...), unit='m')

    """
    return type_np(x)(lax.cbrt_p.bind(ustrip(x), **kw), unit=x.unit ** (1 / 3))


# TODO: can this be done with promotion/conversion/default rule instead?
@quax.register(lax.cbrt_p)
def cbrt_p_abstractangle(x: AbstractAngle, /, **kw: Any) -> ABCQ:
    """Cube root of an angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Angle(8, "rad")
    >>> jnp.cbrt(q)
    Quantity(Array(2., dtype=float32...), unit='rad(1/3)')

    """
    return cbrt_p_q(convert(x, Quantity), **kw)


# ==============================================================================


@quax.register(lax.ceil_p)
def ceil_p(x: ABCQ, /) -> ABCQ:
    """Ceiling of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(1.5, "m")
    >>> jnp.ceil(q)
    Quantity(Array(2., dtype=float32...), unit='m')

    >>> q = u.Q(1.5, "m")
    >>> jnp.ceil(q)
    Quantity(Array(2., dtype=float32...), unit='m')

    """
    x = _reduce_ratio(x)
    return revalue(x, lax.ceil(ustrip(x)))


# ==============================================================================


@quax.register(lax.clamp_p)
def clamp_p(min: ABCQ, x: ABCQ, max: ABCQ) -> ABCQ:
    """Clamp a quantity between two other quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import quaxed.lax as lax
    >>> import unxt as u

    >>> min = u.quantity.Quantity(0, "m")
    >>> max = u.quantity.Quantity(2, "m")
    >>> q = u.quantity.Quantity([-1, 1, 3], "m")
    >>> lax.clamp(min, q, max)
    Quantity(Array([0, 1, 2], dtype=int32), unit='m')

    >>> jnp.clip(q.astype(float), min, max)
    Quantity(Array([0., 1., 2.], dtype=float32), unit='m')

    >>> min = u.Q(0, "m")
    >>> max = u.Q(2, "m")
    >>> q = u.Q([-1, 1, 3], "m")
    >>> lax.clamp(min, q, max)
    Quantity(Array([0, 1, 2], dtype=int32), unit='m')

    >>> jnp.clip(q.astype(float), min, max)
    Quantity(Array([0., 1., 2.], dtype=float32), unit='m')

    """
    # Converting integers gives floats, which the primitive would refuse to mix.
    minv, xv, maxv = promote_dtypes_if_needed(
        (min.dtype, x.dtype, max.dtype),
        ustrip(x.unit, min),
        ustrip(x),
        ustrip(x.unit, max),
    )
    return revalue(x, lax.clamp(minv, xv, maxv))


# ---------------------------


@quax.register(lax.clamp_p)
def clamp_p_vaqaq(min: ArrayLike, x: ABCQ, max: ABCQ) -> ABCQ:
    """Clamp a quantity between a value and another quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import quaxed.lax as lax
    >>> import unxt as u

    >>> min = jnp.asarray(0)
    >>> max = u.quantity.Quantity(2, "")
    >>> q = u.quantity.Quantity([-1, 1, 3], "")
    >>> lax.clamp(min, q, max)
    Quantity(Array([0, 1, 2], dtype=int32), unit='')

    >>> min = jnp.asarray(0)
    >>> max = u.Q(2, "")
    >>> q = u.Q([-1, 1, 3], "")
    >>> lax.clamp(min, q, max)
    Quantity(Array([0, 1, 2], dtype=int32), unit='')

    A scaled-dimensionless quantity is clamped in true units, not its own:

    >>> lax.clamp(jnp.asarray(0.0), u.Q(100.0, "percent"), u.Q(0.5, ""))
    Quantity(Array(0.5, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.clamp(min, ustrip(one, x), ustrip(one, max)))


# ---------------------------


@quax.register(lax.clamp_p)
def clamp_p_aqvaq(min: ABCQ, x: ArrayLike, max: ABCQ) -> ArrayLike:
    """Clamp a value between two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import quaxed.lax as lax
    >>> import unxt as u

    >>> min = u.quantity.Quantity(0, "")
    >>> max = u.quantity.Quantity(2, "")
    >>> x = jnp.asarray([-1, 1, 3])
    >>> lax.clamp(min, x, max)
    Array([0, 1, 2], dtype=int32)

    """
    return lax.clamp(ustrip(one, min), x, ustrip(one, max))


@quax.register(lax.clamp_p)
def clamp_p_aqaqv(min: ABCQ, x: ABCQ, max: ArrayLike) -> ABCQ:
    """Clamp a quantity between a quantity and a value.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import quaxed.lax as lax
    >>> import unxt as u

    >>> min = u.quantity.Quantity(0, "")
    >>> max = jnp.asarray(2)
    >>> q = u.quantity.Quantity([-1, 1, 3], "")
    >>> lax.clamp(min, q, max)
    Quantity(Array([0, 1, 2], dtype=int32), unit='')

    A scaled-dimensionless quantity is clamped in true units, not its own:

    >>> lax.clamp(u.Q(0.0, ""), u.Q(100.0, "percent"), jnp.asarray(0.5))
    Quantity(Array(0.5, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.clamp(ustrip(one, min), ustrip(one, x), max))


@quax.register(lax.clamp_p)
def clamp_p_vqv(min: ArrayLike, x: ABCQ, max: ArrayLike) -> ABCQ:
    """Clamp a dimensionless quantity between two values.

    ``lax.switch`` clamps its index this way, so a dimensionless integer
    quantity can be the index. A dimensionful quantity is refused.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import quaxed.lax as lax
    >>> import unxt as u

    >>> q = u.Q([-1, 1, 3], "")
    >>> lax.clamp(jnp.asarray(0), q, jnp.asarray(2))
    Quantity(Array([0, 1, 2], dtype=int32), unit='')

    >>> lax.switch(u.Q(1, ""), [lambda v: v, lambda v: 3 * v], u.Q(2.0, "m"))
    Quantity(Array(6., dtype=float32, weak_type=True), unit='m')

    """
    return _as_dimensionless_like(x, lax.clamp(min, ustrip(one, x), max))


# ==============================================================================


@quax.register(lax.clz_p)
def clz_p(x: ABCQ, /) -> ABCQ:
    """Count leading zeros of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "")
    >>> qlax.clz(q)
    Quantity(Array(31, dtype=int32...), unit='')

    >>> q = u.Q(1, "")
    >>> qlax.clz(q)
    Quantity(Array(31, dtype=int32...), unit='')

    """
    return revalue(x, lax.clz_p.bind(ustrip(x)))


# ==============================================================================


@quax.register(lax.complex_p)
def complex_p(x: ABCQ, y: ABCQ) -> ABCQ:
    """Complex number from two quantities.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> x = u.quantity.Quantity(1.0, "m")
    >>> y = u.quantity.Quantity(2.0, "m")
    >>> lax.complex(x, y)
    Quantity(Array(1.+2.j, dtype=complex64...), unit='m')

    >>> x = u.Q(1.0, "m")
    >>> y = u.Q(2.0, "m")
    >>> lax.complex(x, y)
    Quantity(Array(1.+2.j, dtype=complex64...), unit='m')

    """
    x, y = promote(x, y)  # e.g. Distance -> Quantity
    y_ = ustrip(x.unit, y)
    return revalue(x, lax.complex(ustrip(x), y_))


# Since JAX 0.12.1, arithmetic between a real and a complex array works on the
# parts and rebuilds the result with `complex_p`, so ``q + 1j`` has a quantity
# for one part and a plain array for the other. As in `add_p`, the plain array is
# dimensionless.


@quax.register(lax.complex_p)
def complex_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Complex number from a dimensionless quantity and an array.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> lax.complex(u.Q(50.0, "%"), 2.0)
    Quantity(Array(0.5+2.j, dtype=complex64...), unit='')

    """
    x = uconvert(one, x)
    return revalue(x, lax.complex(ustrip(x), y))


@quax.register(lax.complex_p)
def complex_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Complex number from an array and a dimensionless quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> lax.complex(1.0, u.Q(50.0, "%"))
    Quantity(Array(1.+0.5j, dtype=complex64...), unit='')

    """
    y = uconvert(one, y)
    return revalue(y, lax.complex(x, ustrip(y)))


# ==============================================================================
# Concatenation


def _combine_quantities(operands: tuple[Any, ...], combine: Any) -> ABCQ:
    """Shared ``concatenate``/``stack`` logic over a list of operands.

    ``combine`` maps a list of raw arrays to the combined raw array. At least
    one operand is a quantity (the registrations guarantee this -- they never
    match an all-array call, which would be type piracy). Two regimes, by unit:

    - **All quantities:** the result is in the first operand's unit (and shares
      its namespace), converting the others to it.
    - **Mixed with raw arrays:** the quantities must be dimensionless (raw
      arrays carry no unit), and the result is a dimensionless quantity sharing
      the first quantity operand's namespace (or a plain ``Quantity`` when the
      sequence starts with a raw array).
    """
    if all(isinstance(op, ABCQ) for op in operands):
        target = operands[0]
        arrs = promote_dtypes_if_needed(
            tuple(op.dtype for op in operands),
            *(ustrip(target.unit, op) for op in operands),
        )
        return revalue(target, combine(arrs))

    arrs = [ustrip(one, op) if isinstance(op, ABCQ) else op for op in operands]
    out = combine(arrs)
    first = operands[0]
    if isinstance(first, ABCQ):
        return _as_dimensionless_like(first, out)
    return Quantity(out, unit=one)


@quax.register(lax.concatenate_p)
def concatenate_p(operand0: ABCQ, *operands: ABCQ | ArrayLike, dimension: Any) -> ABCQ:
    """Concatenate operands, the first of which is a quantity.

    See :func:`_combine_quantities` for the unit semantics.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    Concatenating quantities converts to the first operand's unit:

    >>> q1 = u.quantity.Quantity([1.0], "km")
    >>> q2 = u.quantity.Quantity([2_000.0], "m")
    >>> jnp.concat([q1, q2])
    Quantity(Array([1., 2.], dtype=float32), unit='km')

    >>> q1 = u.Q([1.0], "km")
    >>> q2 = u.Q([2_000.0], "m")
    >>> jnp.concat([q1, q2])
    Quantity(Array([1., 2.], dtype=float32), unit='km')

    Mixing dimensionless quantities and raw arrays yields a dimensionless
    quantity -- e.g. when building a rotation matrix:

    >>> theta = u.Q(45, "deg")
    >>> Rz = jnp.asarray(
    ...     [
    ...         [jnp.cos(theta), -jnp.sin(theta), 0],
    ...         [jnp.sin(theta), jnp.cos(theta), 0],
    ...         [0, 0, 1],
    ...     ]
    ... )
    >>> Rz
    Quantity(Array([[ 0.70710677, -0.70710677,  0.        ],
                         [ 0.70710677,  0.70710677,  0.        ],
                         [ 0.        ,  0.        ,  1.        ]], dtype=float32),
                  unit='')

    """
    return _combine_quantities(
        (operand0, *operands), lambda arrs: lax.concatenate(arrs, dimension=dimension)
    )


@quax.register(lax.concatenate_p)
def concatenate_p_v(
    operand0: ArrayLike, operand1: ABCQ, *operands: ABCQ | ArrayLike, dimension: Any
) -> ABCQ:
    """Concatenate operands starting with a raw array followed by a quantity.

    The leading raw array forces the dimensionless regime (see
    :func:`_combine_quantities`); e.g. building a rotation matrix whose first
    row entry is a plain number.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> theta = u.Q(45, "deg")
    >>> Rx = jnp.asarray(
    ...     [
    ...         [1.0, 0.0, 0.0],
    ...         [0.0, jnp.cos(theta), -jnp.sin(theta)],
    ...         [0.0, jnp.sin(theta), jnp.cos(theta)],
    ...     ]
    ... )
    >>> Rx
    Quantity(Array([[ 1.        ,  0.        ,  0.        ],
                    [ 0.        ,  0.70710677, -0.70710677],
                    [ 0.        ,  0.70710677,  0.70710677]], dtype=float32), unit='')

    """
    return _combine_quantities(
        (operand0, operand1, *operands),
        lambda arrs: lax.concatenate(arrs, dimension=dimension),
    )


# ==============================================================================
# Stack

if JAX_VERSION >= (0, 10, 1):  # pragma: no branch -- `stack_p`: JAX 0.10.1

    @quax.register(lax.stack_p)
    def stack_p(
        operand0: ABCQ, *operands: ABCQ | ArrayLike, axis: SupportsIndex
    ) -> ABCQ:
        """Stack operands along a new axis, the first being a quantity.

        Like :func:`concatenate_p`, there are two regimes (see
        :func:`_combine_quantities`): all quantities keep the first operand's
        unit and namespace, while mixing dimensionless quantities and raw arrays
        yields a dimensionless quantity.

        Examples
        --------
        >>> import quaxed.numpy as jnp
        >>> import unxt as u

        Stacking quantities converts to the first operand's unit:

        >>> q1 = u.quantity.Quantity([1.0, 2.0], "km")
        >>> q2 = u.quantity.Quantity([3_000.0, 4_000.0], "m")
        >>> jnp.stack([q1, q2]).round(2)
        Quantity(Array([[1., 2.],
                            [3., 4.]], dtype=float32), unit='km')

        >>> q1 = u.Q([1.0, 2.0], "km")
        >>> q2 = u.Q([3_000.0, 4_000.0], "m")
        >>> jnp.stack([q1, q2]).round(2)
        Quantity(Array([[1., 2.],
                        [3., 4.]], dtype=float32), unit='km')

        Mixing a leading dimensionless quantity with raw arrays yields a
        dimensionless quantity:

        >>> q1 = u.Q([0.5, 0.5], "")
        >>> arr = jnp.asarray([1.0, 2.0])
        >>> jnp.stack([q1, arr])
        Quantity(Array([[0.5, 0.5],
                        [1. , 2. ]], dtype=float32), unit='')

        """
        return _combine_quantities(
            (operand0, *operands), lambda arrs: lax.stack(arrs, axis=axis)
        )

    @quax.register(lax.stack_p)
    def stack_p_v(
        operand0: ArrayLike,
        operand1: ABCQ,
        *operands: ABCQ | ArrayLike,
        axis: SupportsIndex,
    ) -> ABCQ:
        """Stack a leading raw array followed by a quantity along a new axis.

        Examples
        --------
        >>> import quaxed.numpy as jnp
        >>> import unxt as u
        >>> arr = jnp.asarray([1.0, 2.0])
        >>> q = u.Q([0.5, 0.5], "")
        >>> jnp.stack([arr, q])
        Quantity(Array([[1. , 2. ],
                        [0.5, 0.5]], dtype=float32), unit='')

        """
        return _combine_quantities(
            (operand0, operand1, *operands), lambda arrs: lax.stack(arrs, axis=axis)
        )


# ==============================================================================


@quax.register(lax.cond_p)
def cond_p_q(index: ABCQ, /, *operands: ABCQ | ArrayLike, **kw: Any) -> Any:
    """``lax.cond`` with a quantity predicate.

    A comparison of quantities returns a dimensionless boolean quantity, which
    ``lax.cond`` converts to a dimensionless integer index. Strip the index and
    re-bind, so quax's own ``cond`` rule handles the operands and keeps their
    units. A dimensionful index is refused.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> x = u.Q(2.0, "m")
    >>> qlax.cond(x > u.Q(1.0, "m"), lambda v: 2 * v, lambda v: v, x)
    Quantity(Array(4., dtype=float32, weak_type=True), unit='m')

    """
    return quax.quaxify(partial(lax.cond_p.bind, **kw))(ustrip(one, index), *operands)


# ==============================================================================


@quax.register(lax.conj_p)
def conj_p(x: ABCQ, *, input_dtype: Any) -> ABCQ:
    """Conjugate of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1 + 2j, "m")
    >>> jnp.conj(q)
    Quantity(Array(1.-2.j, dtype=complex64...), unit='m')

    >>> q = u.Q(1 + 2j, "m")
    >>> jnp.conj(q)
    Quantity(Array(1.-2.j, dtype=complex64...), unit='m')

    """
    del input_dtype  # TODO: use this?
    return revalue(x, lax.conj(ustrip(x)))


# ==============================================================================


@quax.register(lax.convert_element_type_p)
def convert_element_type_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    """Convert the element type of a quantity."""
    # TODO: examples
    # The truthiness of integer bits (e.g. the sign bit in ``signbit``) is
    # unit-independent (#973).
    if (
        jnp.dtype(kw["new_dtype"]) == jnp.bool_
        and jnp.issubdtype(operand.dtype, jnp.integer)
        and not operand.unit.is_equivalent(one)
    ):
        value = lax.convert_element_type_p.bind(ustrip(operand), **kw)
        return _as_dimensionless_like(operand, value)

    # For StaticQuantity, use numpy's astype to avoid converting to JAX array
    if isinstance(operand, StaticQuantity):
        new_dtype = kw.get("new_dtype")
        value = StaticValue(operand.value.array.astype(new_dtype))
    else:
        value = lax.convert_element_type_p.bind(ustrip(operand), **kw)

    return revalue(operand, value)


# ==============================================================================


@quax.register(lax.copy_p)
def copy_p(x: ABCQ) -> ABCQ:
    """Copy a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "m")
    >>> jnp.copy(q)
    Quantity(Array(1, dtype=int32...), unit='m')

    >>> q = u.Q(1, "m")
    >>> jnp.copy(q)
    Quantity(Array(1, dtype=int32...), unit='m')

    """
    return revalue(x, lax.copy_p.bind(ustrip(x)))  # type: ignore[no-untyped-call]


# ==============================================================================


@quax.register(lax.cos_p)
def cos_p_aq(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Cosine of a quantity.

    The result shares the input's namespace, so a separate parametric
    parametric-quantity registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "rad")
    >>> jnp.cos(q)
    Quantity(Array(0.5403023, dtype=float32...), unit='')

    >>> q = u.Q(1, "rad")
    >>> jnp.cos(q)
    Quantity(Array(0.5403023, dtype=float32...), unit='')

    >>> q = u.Q(1, "")
    >>> jnp.cos(q)
    Quantity(Array(0.5403023, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.cos_p.bind(_to_val_rad_or_one(x), **kw))


@quax.register(lax.cos_p)
def cos_p_abstractangle(x: AbstractAngle, /, **kw: Any) -> ABCQ:
    """Cosine of an Angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Angle(0, "deg")
    >>> jnp.cos(q)
    Quantity(Array(1., dtype=float32...), unit='')

    """
    return cos_p_aq(convert(x, Quantity), **kw)


# ==============================================================================


@quax.register(lax.cosh_p)
def cosh_p_aq(x: ABCQ) -> ABCQ:
    """Hyperbolic cosine of a quantity.

    The result shares the input's namespace, so a separate parametric
    parametric-quantity registration is unnecessary.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "rad")
    >>> jnp.cosh(q)
    Quantity(Array(1.54308..., dtype=float32...), unit='')

    >>> q = u.Q(1, "")
    >>> jnp.cosh(q)
    Quantity(Array(1.54308..., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.cosh(_to_val_rad_or_one(x)))


# ==============================================================================


@quax.register(lax.cumlogsumexp_p)
def cumlogsumexp_p(operand: ABCQ, *, axis: Any, reverse: Any) -> ABCQ:
    """Cumulative log sum exp of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity([-1.0, -2, -3], "")
    >>> lax.cumlogsumexp(q)
    Quantity(Array([-1. , -0.6867383 , -0.59239405], dtype=float32), unit='')

    >>> q = u.Q([-1.0, -2, -3], "")
    >>> lax.cumlogsumexp(q)
    Quantity(Array([-1. , -0.6867383 , -0.59239405], dtype=float32),
                              unit='')

    """
    # `exp` and `log` need a dimensionless operand, so this does too.
    return _as_dimensionless_like(
        operand, lax.cumlogsumexp(ustrip(one, operand), axis=axis, reverse=reverse)
    )


# ==============================================================================


@quax.register(lax.cummax_p)
def cummax_p(operand: ABCQ, *, axis: Any, reverse: Any) -> ABCQ:
    """Cumulative maximum of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity([1, 2, 1], "m")
    >>> lax.cummax(q)
    Quantity(Array([1, 2, 2], dtype=int32), unit='m')

    >>> q = u.Q([1, 2, 1], "m")
    >>> lax.cummax(q)
    Quantity(Array([1, 2, 2], dtype=int32), unit='m')

    """
    return revalue(operand, lax.cummax(ustrip(operand), axis=axis, reverse=reverse))


# ==============================================================================


@quax.register(lax.cummin_p)
def cummin_p(operand: ABCQ, *, axis: Any, reverse: Any) -> ABCQ:
    """Cumulative maximum of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity([2, 1, 3], "m")
    >>> lax.cummin(q)
    Quantity(Array([2, 1, 1], dtype=int32), unit='m')

    >>> q = u.Q([2, 1, 3], "m")
    >>> lax.cummin(q)
    Quantity(Array([2, 1, 1], dtype=int32), unit='m')

    """
    return revalue(operand, lax.cummin(ustrip(operand), axis=axis, reverse=reverse))


# ==============================================================================


@quax.register(lax.cumprod_p)
def cumprod_p(operand: ABCQ, *, axis: Any, reverse: Any) -> ABCQ:
    """Cumulative product of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity([1, 2, 3], "")
    >>> lax.cumprod(q)
    Quantity(Array([1, 2, 6], dtype=int32), unit='')

    >>> q = u.Q([1, 2, 3], "")
    >>> lax.cumprod(q)
    Quantity(Array([1, 2, 6], dtype=int32), unit='')

    """
    return _as_dimensionless_like(
        operand, lax.cumprod(ustrip(one, operand), axis=axis, reverse=reverse)
    )


# ==============================================================================


@quax.register(lax.cumsum_p)
def cumsum_p(operand: ABCQ, *, axis: Any, reverse: Any) -> ABCQ:
    """Cumulative sum of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity([1, 2, 3], "m")
    >>> lax.cumsum(q)
    Quantity(Array([1, 3, 6], dtype=int32), unit='m')

    >>> q = u.Q([1, 2, 3], "m")
    >>> lax.cumsum(q)
    Quantity(Array([1, 3, 6], dtype=int32), unit='m')

    """
    return revalue(operand, lax.cumsum(ustrip(operand), axis=axis, reverse=reverse))


# ==============================================================================


@quax.register(lax.linear_solve_p)
def custom_linear_solve_q(
    x0: ABCQ, x1: ABCQ, x2: ABCQ, x3: Array, x4: ABCQ, x5: Array, x6: ABCQ, /, **kw: Any
) -> Any:
    """Handle linear solve Ax = b where A and b are Quantities.

    Returns a list [result] to match JAX primitive conventions.
    This prevents Quax from trying to iterate over the quantity result
    (which would cause tracer leaks in vectorized/JIT contexts).

    For linear solve Ax = b, the result x has units b/A.
    x0-x4 are related to the matrix A, x6 is the RHS b.
    """
    # For linear solve Ax = b, the result x has units b/A
    # x0-x4 are related to the matrix A
    # x6 is the right-hand side b
    u0 = unit_of(x0)
    u6 = unit_of(x6)
    result_unit = unit(u6 / u0)

    result_value = lax.linear_solve_p.bind(  # type: ignore[no-untyped-call]
        ustrip(u0, x0),
        ustrip(u0, x1),
        ustrip(u0, x2),
        x3,
        ustrip(u0, x4),
        x5,
        ustrip(u6, x6),
        **kw,
    )

    # ``linear_solve_p`` has ``multiple_results=True`` and returns a
    # single-element list ``[solution]``. Passing that list straight to the
    # quantity constructor made ``jnp.asarray([arr])`` add a spurious leading
    # axis (e.g. ``(1, n)`` for a 1-D ``b``); unwrap it so the solution keeps
    # the RHS shape.
    if isinstance(
        result_value, (list, tuple)
    ):  # pragma: no branch -- multiple_results, always a list
        (result_value,) = result_value

    # Cannot use replace() because physical type may change (e.g., m*s -> s when
    # dividing by m) Use type_np to get the unparametrized quantity constructor
    # Return as list to match JAX primitive conventions
    return [type_np(x6)(result_value, unit=result_unit)]


@quax.register(lax.linear_solve_p)
def custom_linear_solve_q_array_arg6(
    x0: ABCQ,
    x1: ABCQ,
    x2: ABCQ,
    x3: Array,
    x4: ABCQ,
    x5: Array,
    x6: Array,
    /,
    **kw: Any,
) -> Any:
    """Handle case where x6 is a plain Array instead of a quantity.

    If x6 (the RHS) is a plain array, treat it as dimensionless.
    Returns a list [result] to match JAX primitive conventions.
    """
    u0 = unit_of(x0)
    # x6 is dimensionless, so result has units 1/matrix_unit
    result_unit = unit(one / u0)

    result_value = lax.linear_solve_p.bind(  # type: ignore[no-untyped-call]
        ustrip(u0, x0), ustrip(u0, x1), ustrip(u0, x2), x3, ustrip(u0, x4), x5, x6, **kw
    )

    # ``linear_solve_p`` returns a single-element list ``[solution]``; unwrap it
    # so wrapping into a quantity does not add a spurious leading axis.
    if isinstance(
        result_value, (list, tuple)
    ):  # pragma: no branch -- multiple_results, always a list
        (result_value,) = result_value

    # Cannot use replace() because physical type changes (m -> 1/m)
    # Use type_np to get the unparametrized quantity constructor
    # Return as list to match JAX primitive conventions
    return [type_np(x0)(result_value, unit=result_unit)]


# ==============================================================================


@overload
def svd_p_q(
    x: ABCQ, /, *, compute_uv: Literal[False], **params: Any
) -> tuple[ABCQ]: ...


@overload
def svd_p_q(
    x: ABCQ, /, *, compute_uv: Literal[True] = ..., **params: Any
) -> tuple[ABCQ, ArrayLike, ArrayLike]: ...


@quax.register(lax_linalg.svd_p)
def svd_p_q(
    x: ABCQ, /, *, compute_uv: Literal[True, False] = True, **params: Any
) -> tuple[ABCQ] | tuple[ABCQ, ArrayLike, ArrayLike]:
    """SVD decomposition of a quantity matrix.

    For a matrix with units (e.g., 'm'), SVD returns:

    - When compute_uv=True: [U, S, VT] where S has input units
    - When compute_uv=False: [S] (singular values with input units)

    Note: The SVD primitive always returns a list, even when compute_uv=False.
    The high-level jnp.linalg.svd unpacks this appropriately.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = u.Q([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], "m")
    >>> u, s, vt = jnp.linalg.svd(x, full_matrices=False)
    >>> isinstance(s, Quantity)
    True
    >>> s.unit
    Unit("m")

    """
    u_in = unit_of(x)

    # Perform SVD on the unitless values
    # Result is always a list: [U, S, VT] or [S]
    result = lax_linalg.svd_p.bind(ustrip(u_in, x), compute_uv=compute_uv, **params)

    if compute_uv:
        # result is [S, U, VT]
        # U and VT are orthonormal matrices (dimensionless)
        # S contains singular values (same units as input)
        s, u_mat, vt = result
        # Return list of Quantities for all three, with U and VT dimensionless
        return (type_np(x)(s, unit=u_in), u_mat, vt)
    # result is [S] (list with single element)
    (s,) = result
    return (type_np(x)(s, unit=u_in),)


# ==============================================================================


@quax.register(lax_linalg.cholesky_p)
def cholesky_p_q(x: ABCQ, /, **params: Any) -> ABCQ:
    """Cholesky decomposition of a quantity matrix.

    For a positive definite matrix A = L·L^T, if A has units u^2,
    then L has units u (square root of input units).

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = u.Q([[4.0, 2.0], [2.0, 3.0]], "m2")
    >>> L = jnp.linalg.cholesky(x)
    >>> isinstance(L, Quantity)
    True
    >>> L.unit
    Unit("m")

    """
    u_in = unit_of(x)
    # Cholesky: A = L·L^T, so if A has units u^2, L has units u
    u_out = unit(u_in**0.5)

    # Perform Cholesky decomposition on unitless values
    result = lax_linalg.cholesky_p.bind(ustrip(x), **params)

    # Use type_np to avoid physical type constraints
    return type_np(x)(result, unit=u_out)


# ==============================================================================


@quax.register(lax_linalg.qr_p)
def qr_p_q(x: ABCQ, /, **params: Any) -> Any:
    """QR decomposition of a quantity matrix.

    For QR decomposition A = Q·R:

    - Q is orthonormal (dimensionless)
    - R is upper triangular with the same units as the input

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = u.Q([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], "m")
    >>> q, r = jnp.linalg.qr(x)
    >>> isinstance(q, Quantity)
    True
    >>> q.unit
    Unit(dimensionless)
    >>> r.unit
    Unit("m")

    """
    u_in = unit_of(x)

    # Perform QR decomposition on unitless values
    # Result is a list [Q, R]
    result = lax_linalg.qr_p.bind(ustrip(x), **params)

    q_mat, r_mat = result
    # Q is orthonormal (dimensionless), R has input units
    # Return as list to match JAX primitive conventions
    return [
        _as_dimensionless_like(x, q_mat),
        type_np(x)(r_mat, unit=u_in),
    ]


# ==============================================================================


@quax.register(lax.device_put_p)
def device_put_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Put a quantity on a device.

    Examples
    --------
    >>> from quaxed import device_put
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "m")
    >>> device_put(q)
    Quantity(Array(1, dtype=int32...), unit='m')

    >>> q = u.Q(1, "m")
    >>> device_put(q)
    Quantity(Array(1, dtype=int32...), unit='m')

    """
    return jt.map(lambda y: lax.device_put_p.bind(y, **kw), x)  # type: ignore[no-untyped-call]


# ==============================================================================


@quax.register(lax.digamma_p)
def digamma_p(x: ABCQ, /) -> ABCQ:
    """Digamma function of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1.0, "")
    >>> lax.digamma(q)
    Quantity(Array(-0.57721..., dtype=float32...), unit='')

    >>> q = u.Q(1.0, "")
    >>> lax.digamma(q)
    Quantity(Array(-0.57721..., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.digamma(ustrip(one, x)))


# ==============================================================================
# Division


def _integer_ratio(x: ABCQ, y: ABCQ, xp: Any, /) -> ArrayLike | None:
    """``x / y``, truncated, for integers in different units of one dimension.

    Dividing the stored integers rounds too early: ``1 km // 5 m`` would be
    ``1 // 5 = 0``, not 200. So these are first converted to the smaller unit,
    where the conversion factor is usually a whole number and hence exact.

    Returns `None` for any other operands.
    """
    if not (
        jnp.issubdtype(x.dtype, jnp.integer)
        and jnp.issubdtype(y.dtype, jnp.integer)
        and isinstance(x.unit, AbstractUnit)
        and x.unit != y.unit
        and is_unit_convertible(x.unit, y.unit)
    ):
        return None
    common = y.unit if uconvert_value(y.unit, x.unit, 1.0) > 1 else x.unit
    return xp.trunc(ustrip(common, x) / ustrip(common, y)).astype(x.dtype)


@quax.register(lax.div_p)
def div_p_sqsq(x: StaticQuantity, y: StaticQuantity, /) -> StaticQuantity:
    """Division of two StaticQuantities.

    Examples
    --------
    >>> import unxt as u
    >>> import quaxed.lax as qlax

    Integer division for integer dtypes, truncating toward zero (like
    ``lax.div``, so a negative operand does not floor):

    >>> q1 = u.StaticQuantity(6, "m")
    >>> q2 = u.StaticQuantity(2, "s")
    >>> qlax.div(q1, q2)
    StaticQuantity(array(3), unit='m / s')

    >>> qlax.div(u.StaticQuantity(-7, "m"), u.StaticQuantity(2, "s"))
    StaticQuantity(array(-3), unit='m / s')

    True division for float dtypes:

    >>> q1 = u.StaticQuantity(6.0, "m")
    >>> q2 = u.StaticQuantity(2.0, "s")
    >>> qlax.div(q1, q2)
    StaticQuantity(array(3.), unit='m / s')

    """
    if (ratio := _integer_ratio(x, y, np)) is not None:
        return StaticQuantity(ratio, unit=one)
    u = unit(x.unit / y.unit)
    xv, yv = ustrip(x), ustrip(y)
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    # Integer division must *truncate toward zero* to match ``lax.div_p`` (and so
    # the plain-``Quantity`` rule); plain floor division rounds toward -inf, which
    # disagrees for negative operands. ``xv - np.fmod(xv, yv)`` is exactly
    # divisible by ``yv``, so ``np.floor_divide`` there (floor == truncate on an
    # exact quotient) gives the truncated result without a float round-trip.
    # Float dtypes use true division.
    result = (
        np.floor_divide(xv - np.fmod(xv, yv), yv)
        if jnp.issubdtype(xv.dtype, jnp.integer)
        else np.divide(xv, yv)
    )
    return StaticQuantity(result, unit=u)


@quax.register(lax.div_p)
def div_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Division of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1, "m")
    >>> q2 = u.quantity.Quantity(2, "s")
    >>> jnp.divide(q1, q2)
    Quantity(Array(0.5, dtype=float32...), unit='m / s')
    >>> q1 / q2
    Quantity(Array(0.5, dtype=float32...), unit='m / s')

    >>> q1 = u.Q(1, "m")
    >>> q2 = u.Q(2, "s")
    >>> jnp.divide(q1, q2)
    Quantity(Array(0.5, dtype=float32...), unit='m / s')
    >>> q1 / q2
    Quantity(Array(0.5, dtype=float32...), unit='m / s')

    """
    x, y = promote(x, y)
    if (ratio := _integer_ratio(x, y, jnp)) is not None:
        return type_np(x)(ratio, unit=one)
    u = unit(x.unit / y.unit)
    xv, yv = ustrip(x), ustrip(y)
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return type_np(x)(lax.div(xv, yv), unit=u)


@quax.register(lax.div_p)
def div_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Division of an array by a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.asarray([1.0, 2, 3])

    >>> q = u.quantity.Quantity(2.0, "m")
    >>> jnp.divide(x, q)
    Quantity(Array([0.5, 1. , 1.5], dtype=float32), unit='1 / m')
    >>> x / q
    Quantity(Array([0.5, 1. , 1.5], dtype=float32), unit='1 / m')

    >>> q = u.Q(2.0, "m")
    >>> jnp.divide(x, q)
    Quantity(Array([0.5, 1. , 1.5], dtype=float32), unit='1 / m')
    >>> x / q
    Quantity(Array([0.5, 1. , 1.5], dtype=float32), unit='1 / m')

    """
    u = (1 / y.unit).unit  # TODO: better construction of the unit
    return type_np(y)(lax.div(x, ustrip(y)), unit=u)


@quax.register(lax.div_p)
def div_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Division of a quantity by an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> y = jnp.asarray([1, 2, 3])

    >>> q = u.quantity.Quantity(6.0, "m")
    >>> jnp.divide(q, y)
    Quantity(Array([6., 3., 2.], dtype=float32...), unit='m')
    >>> q / y
    Quantity(Array([6., 3., 2.], dtype=float32...), unit='m')

    >>> q = u.Q(6.0, "m")
    >>> jnp.divide(q, y)
    Quantity(Array([6., 3., 2.], dtype=float32...), unit='m')
    >>> q / y
    Quantity(Array([6., 3., 2.], dtype=float32...), unit='m')

    """
    return revalue(x, ustrip(x) / y)


# TODO: can this be done with promotion/conversion/default rule instead?
@quax.register(lax.div_p)
def div_p_a(x: AbstractAngle, y: AbstractAngle, /) -> ABCQ:
    """Division of an Angle by an Angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> angle = u.Angle(1, "deg")
    >>> q = u.Q(2, "km")
    >>> jnp.divide(q, angle)
    Quantity(Array(2., dtype=float32...), unit='km / deg')

    """
    x, y = promote(x, y)
    return div_p_qq(convert(x, Quantity), convert(y, Quantity))


@quax.register(lax.div_p)
def div_p_va(x: ArrayLike, y: AbstractAngle, /) -> ABCQ:
    """Division of an array by an Angle.

    The quotient is not angular (``1 / rad``), so it degrades to a plain
    `Quantity`, mirroring ``Angle / Angle``.

    Examples
    --------
    >>> import unxt as u

    >>> 1.0 / u.Angle(2.0, "rad")
    Quantity(Array(0.5, dtype=float32...), unit='1 / rad')

    """
    return div_p_vq(x, convert(y, Quantity))


# ==============================================================================


@quax.register(lax.dot_general_p)
def dot_general_jq(lhs: ArrayLike, rhs: ABCQ, /, **kw: Any) -> ABCQ:
    """Dot product of an array and a quantity.

    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> theta = jnp.pi / 4  # 45 degrees
    >>> Rz = jnp.asarray(
    ...     [
    ...         [jnp.cos(theta), -jnp.sin(theta), 0],
    ...         [jnp.sin(theta), jnp.cos(theta), 0],
    ...         [0, 0, 1],
    ...     ]
    ... )

    >>> q = u.quantity.Quantity([1, 0, 0], "m")
    >>> jnp.linalg.matmul(Rz, q)
    Quantity(Array([0.70710677, 0.70710677, 0. ], dtype=float32), unit='m')
    >>> Rz @ q
    Quantity(Array([0.70710677, 0.70710677, 0. ], dtype=float32), unit='m')

    >>> q = u.Q([1, 0, 0], "m")
    >>> jnp.linalg.matmul(Rz, q)
    Quantity(Array([0.70710677, 0.70710677, 0. ], dtype=float32), unit='m')
    >>> Rz @ q
    Quantity(Array([0.70710677, 0.70710677, 0. ], dtype=float32), unit='m')

    """
    return type_np(rhs)(lax.dot_general_p.bind(lhs, ustrip(rhs), **kw), unit=rhs.unit)


@quax.register(lax.dot_general_p)
def dot_general_qj(lhs: ABCQ, rhs: ArrayLike, /, **kw: Any) -> ABCQ:
    """Dot product of a quantity and an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> theta = jnp.pi / 2  # 90 degrees
    >>> Rz = u.Q(
    ...     [
    ...         [jnp.cos(theta), -jnp.sin(theta), 0],
    ...         [jnp.sin(theta), jnp.cos(theta), 0],
    ...         [0, 0, 1],
    ...     ],
    ...     "km",
    ... )

    >>> q = jnp.asarray([1, 2, 3])
    >>> jnp.linalg.matmul(Rz, q).round(2)
    Quantity(Array([-2.,  1.,  3.], dtype=float32), unit='km')

    """
    return type_np(lhs)(lax.dot_general_p.bind(ustrip(lhs), rhs, **kw), unit=lhs.unit)


@quax.register(lax.dot_general_p)
def dot_general_qq(lhs: ABCQ, rhs: ABCQ, /, **kw: Any) -> ABCQ:
    """Dot product of two quantities.

    Examples
    --------
    This is a dot product of two quantities.

    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity([1, 2, 3], "m")
    >>> q2 = u.quantity.Quantity([4, 5, 6], "m")
    >>> jnp.vecdot(q1, q2)
    Quantity(Array(32, dtype=int32), unit='m2')
    >>> q1 @ q2
    Quantity(Array(32, dtype=int32), unit='m2')

    >>> q1 = u.Q([1, 2, 3], "m")
    >>> q2 = u.Q([4, 5, 6], "m")
    >>> jnp.vecdot(q1, q2)
    Quantity(Array(32, dtype=int32), unit='m2')
    >>> q1 @ q2
    Quantity(Array(32, dtype=int32), unit='m2')

    This rule is also used by `jnp.matmul` for quantities.

    >>> Rz = jnp.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    >>> q = u.Q([1, 0, 0], "m")
    >>> Rz @ q
    Quantity(Array([0, 1, 0], dtype=int32), unit='m')

    This uses `matmul` for quantities.

    >>> jnp.linalg.matmul(Rz, q)
    Quantity(Array([0, 1, 0], dtype=int32), unit='m')

    """
    lhs, rhs = promote(lhs, rhs)
    return type_np(lhs)(
        lax.dot_general_p.bind(ustrip(lhs), ustrip(rhs), **kw),
        unit=lhs.unit * rhs.unit,
    )


@quax.register(lax.dot_general_p)
def dot_general_abstractangle_abstractangle(
    lhs: AbstractAngle, rhs: AbstractAngle, /, **kwargs: Any
) -> Quantity:
    """Dot product of two Angles.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.Angle([1, 2, 3], "deg")
    >>> q2 = u.Angle([4, 5, 6], "deg")
    >>> jnp.vecdot(q1, q2)
    Quantity(Array(32, dtype=int32), unit='deg2')

    >>> q1 @ q2
    Quantity(Array(32, dtype=int32), unit='deg2')

    """
    value = lax.dot_general_p.bind(lhs.value, rhs.value, **kwargs)
    return Quantity(value, unit=lhs.unit * rhs.unit)


# ==============================================================================


@quax.register(lax.dynamic_slice_p)
def dynamic_slice_q(operand: ABCQ, /, *indices: ArrayLike | ABCQ, **kw: Any) -> ABCQ:
    """Dynamic slice of a quantity.

    The indices may be dimensionless quantities, as produced internally by e.g.
    jax's nan-aware quantile (``nanmedian``); they are stripped to their values.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.Q([1, 2, 3, 4, 5], "m")
    >>> lax.dynamic_slice(q, (1,), (3,))
    Quantity(Array([2, 3, 4], dtype=int32), unit='m')

    """
    idxs = [ustrip(AllowValue, i) for i in indices]
    return revalue(operand, lax.dynamic_slice_p.bind(ustrip(operand), *idxs, **kw))


# ==============================================================================


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_p_vq(
    operand: ArrayLike, update: ABCQ, /, *indices: ArrayLike, **kw: Any
) -> ABCQ:
    """Write a quantity into an array, which takes its unit (see `lift_jq`).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from quaxed import lax
    >>> import unxt as u

    >>> lax.dynamic_update_slice(jnp.zeros(4), u.Q([6.0, 7.0], "m"), (1,))
    Quantity(Array([0., 6., 7., 0.], dtype=float32), unit='m')

    """
    _require_one_unit("lax.dynamic_update_slice", update)
    operand = quax.lift(operand, _as_traceable(update))
    return dynamic_update_slice_p(operand, update, *indices, **kw)


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_p(
    operand: ABCQ,
    update: ABCQ,
    /,
    *indices: ArrayLike,
    **kw: Any,
) -> ABCQ:
    """Dynamic update slice of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.Q([1, 2, 3, 4, 5], "m")
    >>> update = u.Q([6, 7], "m")
    >>> lax.dynamic_update_slice(q, update, (1,))
    Quantity(Array([1, 6, 7, 4, 5], dtype=int32), unit='m')

    The update is converted to the operand's unit:

    >>> q = u.Q([1.0, 2.0, 3.0], "km")
    >>> lax.dynamic_update_slice(q, u.Q([500.0], "m"), (1,))
    Quantity(Array([1. , 0.5, 3. ], dtype=float32), unit='km')

    """
    # Converting integers gives floats, which the primitive would refuse to mix.
    operand_v, update_v = promote_dtypes_if_needed(
        (operand.dtype, update.dtype), ustrip(operand), ustrip(operand.unit, update)
    )
    return revalue(
        operand, lax.dynamic_update_slice_p.bind(operand_v, update_v, *indices, **kw)
    )


# ==============================================================================


@quax.register(lax.linalg.eigh_p)
def eigh_p(x: ABCQ, /, **kw: Any) -> tuple[Array, ABCQ]:
    """Eigenvalues and eigenvectors of a Hermitian matrix quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q([[2, -1], [1, 3]], "eV")
    >>> w, v = jnp.linalg.eigh(q)
    >>> w
    Quantity(Array([2., 3.], dtype=float32), unit='eV')
    >>> v
    Array([[1., 0.],
           [0., 1.]], dtype=float32)

    """
    v, w = lax.linalg.eigh_p.bind(ustrip(x), **kw)
    return v, revalue(x, w)


# ==============================================================================


@quax.register(lax.eq_p)
def eq_p_qq(x: ABCQ, y: ABCQ) -> ABCQ:
    """Equality of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1, "m")
    >>> q2 = u.quantity.Quantity(1, "m")
    >>> jnp.equal(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 == q2
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1, "m")
    >>> q2 = u.Q(1, "m")
    >>> jnp.equal(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 == q2
    Quantity(Array(True, dtype=bool...), unit='')

    """
    xv = ustrip(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(x.unit, y.unit),
        f"Cannot compare Q(x, {x.unit}) == Q(y, {y.unit}).",
    )
    yv = ustrip(x.unit, y)
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return _as_dimensionless_like(x, _exact(np.equal, lax.eq, xv, yv))


@quax.register(lax.eq_p)
def eq_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Equality of an array and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.asarray([1.0, 2, 3])

    >>> q = u.quantity.Quantity(2.0, "")
    >>> jnp.equal(x, q)
    Quantity(Array([False,  True, False], dtype=bool), unit='')

    >>> q = u.Q(2.0, "")
    >>> jnp.equal(x, q)
    Quantity(Array([False,  True, False], dtype=bool), unit='')

    >>> q = u.Q(2.0, "m")
    >>> try:
    ...     jnp.equal(x, q)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    yv = _value_vs_raw(y)
    yv = error_if_else_nan(  # TODO: customize Exception type
        yv,
        not is_unit_convertible(one, y.unit) and ~_unit_independent(x),
        f"Cannot compare x == Q(y, {y.unit}) (except for x=0 or +/-inf).",
    )
    return _as_dimensionless_like(y, _exact(np.equal, jnp.equal, x, yv))


@quax.register(lax.eq_p)
def eq_p_aqv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Equality of an array and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> y = jnp.asarray([1.0, 2, 3])

    >>> q = u.quantity.Quantity(2.0, "")
    >>> jnp.equal(q, y)
    Quantity(Array([False,  True, False], dtype=bool), unit='')

    >>> q = u.quantity.Quantity([3.0, 2, 1], "")
    >>> jnp.equal(q, y)
    Quantity(Array([False,  True, False], dtype=bool), unit='')

    >>> q = u.quantity.Quantity([3.0, 2, 1], "m")
    >>> try:
    ...     jnp.equal(q, y)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    >>> q = u.Q(2.0, "")
    >>> jnp.equal(q, y)
    Quantity(Array([False,  True, False], dtype=bool), unit='')

    >>> q = u.Q([3.0, 2, 1], "")
    >>> jnp.equal(q, y)
    Quantity(Array([False,  True, False], dtype=bool), unit='')

    >>> q = u.Q([3.0, 2, 1], "m")
    >>> try:
    ...     jnp.equal(q, y)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    Check against the special cases:

    >>> q == 0
    Quantity(Array([False, False, False], dtype=bool), unit='')

    >>> q == jnp.inf
    Quantity(Array([False, False, False], dtype=bool), unit='')

    """
    xv = _value_vs_raw(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(one, x.unit) and ~_unit_independent(y),
        f"Cannot compare Q(x, {x.unit}) == y (except for y=0 or +/-inf).",
    )
    return _as_dimensionless_like(x, _exact(np.equal, jnp.equal, xv, y))


# ==============================================================================


@quax.register(lax.erf_inv_p)
def erf_inv_p(x: ABCQ) -> ABCQ:
    """Inverse error function of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(0.5, "")
    >>> lax.erf_inv(q)
    Quantity(Array(0.47693628, dtype=float32...), unit='')

    >>> q = u.Q(0.5, "")
    >>> lax.erf_inv(q)
    Quantity(Array(0.47693628, dtype=float32...), unit='')

    """
    # TODO: can this support non-dimensionless quantities?
    return _as_dimensionless_like(x, lax.erf_inv(ustrip(one, x)))


# ==============================================================================


@quax.register(lax.erf_p)
def erf_p(x: ABCQ) -> ABCQ:
    """Error function of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(0.5, "")
    >>> lax.erf(q)
    Quantity(Array(0.5204999, dtype=float32...), unit='')

    >>> q = u.Q(0.5, "")
    >>> lax.erf(q)
    Quantity(Array(0.5204999, dtype=float32...), unit='')

    """
    # TODO: can this support non-dimensionless quantities?
    return _as_dimensionless_like(x, lax.erf(ustrip(one, x)))


# ==============================================================================


@quax.register(lax.erfc_p)
def erfc_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Complementary error function of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(0.5, "")
    >>> lax.erfc(q)
    Quantity(Array(0.47950017, dtype=float32...), unit='')

    >>> q = u.Q(0.5, "")
    >>> lax.erfc(q)
    Quantity(Array(0.47950017, dtype=float32...), unit='')

    """
    # TODO: can this support non-dimensionless quantities?
    # `**kw`: JAX 0.12 added an `accuracy` parameter to `erfc_p`.
    return _as_dimensionless_like(x, lax.erfc_p.bind(ustrip(one, x), **kw))


# ==============================================================================


@quax.register(lax.exp2_p)
def exp2_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """2^x of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(3, "")
    >>> jnp.exp2(q)
    Quantity(Array(8., dtype=float32...), unit='')

    >>> q = u.Q(3, "")
    >>> jnp.exp2(q)
    Quantity(Array(8., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.exp2_p.bind(ustrip(one, x), **kw))


# ==============================================================================


@quax.register(lax.exp_p)
def exp_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Exponential of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "")
    >>> jnp.exp(q)
    Quantity(Array(2.7182817, dtype=float32...), unit='')

    >>> q = u.Q(1, "")
    >>> jnp.exp(q)
    Quantity(Array(2.7182817, dtype=float32...), unit='')

    Euler's crown jewel:

    >>> jnp.exp(u.Q(jnp.pi * 1j, "")) + 1
    Quantity(Array(0.-8.742278e-08j, dtype=complex64...), unit='')

    Pretty close to zero!

    """
    # TODO: more meaningful error message.
    return _as_dimensionless_like(x, lax.exp_p.bind(ustrip(one, x), **kw))


# ==============================================================================


@quax.register(lax.expm1_p)
def expm1_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Exponential of a quantity minus 1.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(0, "")
    >>> jnp.expm1(q)
    Quantity(Array(0., dtype=float32...), unit='')

    >>> q = u.Q(0, "")
    >>> jnp.expm1(q)
    Quantity(Array(0., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.expm1_p.bind(ustrip(one, x), **kw))


# ==============================================================================


@quax.register(lax.fft_p)
def fft_p(x: ABCQ, *, fft_type: Any, fft_lengths: Any) -> ABCQ:
    """Fast Fourier transform of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity([1, 2, 3], "")
    >>> jnp.fft.fft(q)
    Quantity(
        Array([ 6. +0.j , -1.5+0.8660254j, -1.5-0.8660254j], dtype=complex64), unit=''
    )

    >>> q = u.Q([1, 2, 3], "")
    >>> jnp.fft.fft(q)
    Quantity(
        Array([ 6. +0.j , -1.5+0.8660254j, -1.5-0.8660254j], dtype=complex64), unit=''
    )

    """
    # Each output is a weighted sum of the inputs, so it has their unit. It is the
    # frequency axis (`jnp.fft.fftfreq`) that has the inverse unit of the samples.
    return revalue(x, lax.fft(ustrip(x), fft_type, fft_lengths))


# ==============================================================================


@quax.register(lax.floor_p)
def floor_p(x: ABCQ) -> ABCQ:
    """Floor of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(1.5, "")
    >>> jnp.floor(q)
    Quantity(Array(1., dtype=float32...), unit='')

    >>> q = u.Q(1.5, "")
    >>> jnp.floor(q)
    Quantity(Array(1., dtype=float32...), unit='')

    A ratio of units is reduced first:

    >>> jnp.floor(u.Q(5.0, "km") / u.Q(300.0, "m"))
    Quantity(Array(16., dtype=float32...), unit='')

    """
    x = _reduce_ratio(x)
    return revalue(x, lax.floor(ustrip(x)))


# ==============================================================================


# used in `jnp.cross`
@quax.register(lax.gather_p)
def gather_p(operand: ABCQ, start_indices: ArrayLike | ABCQ, /, **kw: Any) -> ABCQ:
    """Gather from a quantity.

    ``start_indices`` may be a dimensionless quantity, as produced internally by
    e.g. jax's nan-aware quantile (``nanmedian``); it is stripped in true
    dimensionless units.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> u.Q([10.0, 20.0, 30.0], "m")[u.Q(jnp.array([1, 2]), "")]
    Quantity(Array([20., 30.], dtype=float32), unit='m')

    """
    idx = ustrip(AllowValue, one, start_indices)
    return revalue(operand, lax.gather_p.bind(ustrip(operand), idx, **kw))


@quax.register(lax.gather_p)
def gather_p_vq(operand: ArrayLike, start_indices: ABCQ, /, **kw: Any) -> Array:
    """Gather from an array with dimensionless-quantity indices.

    Examples
    --------
    >>> import quax
    >>> import jax.numpy as jnp
    >>> import unxt as u

    >>> table = jnp.array([10.0, 20.0, 30.0])
    >>> quax.quaxify(lambda i: table[i])(u.Q(jnp.array([1, 2]), ""))
    Array([20., 30.], dtype=float32)

    """
    return lax.gather_p.bind(operand, ustrip(one, start_indices), **kw)


# ==============================================================================


@quax.register(lax.ge_p)
def ge_p_qq(x: ABCQ, y: ABCQ) -> ABCQ:
    """Greater than or equal to of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1_001.0, "m")
    >>> q2 = u.quantity.Quantity(1.0, "km")
    >>> jnp.greater_equal(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 >= q2
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1_001.0, "m")
    >>> q2 = u.Q(1.0, "km")
    >>> jnp.greater_equal(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 >= q2
    Quantity(Array(True, dtype=bool...), unit='')

    """
    xv = ustrip(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(x.unit, y.unit),
        f"Cannot compare Q(x, {x.unit}) >= Q(y, {y.unit}).",
    )
    yv = ustrip(x.unit, y)
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return _as_dimensionless_like(x, _exact(np.greater_equal, lax.ge, xv, yv))


@quax.register(lax.ge_p)
def ge_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Greater than or equal to of an array and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.asarray(1_001.0)

    >>> q2 = u.quantity.Quantity(1.0, "")
    >>> jnp.greater_equal(x, q2)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.Q(1.0, "")
    >>> jnp.greater_equal(x, q2)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.Q(1.0, "m")
    >>> try:
    ...     jnp.greater_equal(x, q2)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    yv = _value_vs_raw(y)
    yv = error_if_else_nan(  # TODO: customize Exception type
        yv,
        not is_unit_convertible(one, y.unit) and ~_unit_independent(x),
        f"Cannot compare x >= Q(y, {y.unit}) (except for x=0 or +/-inf).",
    )
    return _as_dimensionless_like(y, _exact(np.greater_equal, jnp.greater_equal, x, yv))


@quax.register(lax.ge_p)
def ge_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Greater than or equal to of a quantity and an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> y = jnp.asarray(0.9)

    >>> q1 = u.quantity.Quantity(1.0, "")
    >>> jnp.greater_equal(q1, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1.0, "")
    >>> jnp.greater_equal(q1, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1.0, "m")
    >>> try:
    ...     jnp.greater_equal(q1, y)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    xv = _value_vs_raw(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(one, x.unit) and ~_unit_independent(y),
        f"Cannot compare Q(x, {x.unit}) >= y (except for y=0 or +/-inf).",
    )
    return _as_dimensionless_like(x, _exact(np.greater_equal, jnp.greater_equal, xv, y))


# ==============================================================================


@quax.register(lax.gt_p)
def gt_p_qq(x: ABCQ, y: ABCQ) -> ABCQ:
    """Greater than of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q1 = u.quantity.Quantity(1_001.0, "m")
    >>> q2 = u.quantity.Quantity(1.0, "km")
    >>> jnp.greater(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1_001.0, "m")
    >>> q2 = u.Q(1.0, "km")
    >>> jnp.greater(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')

    """
    xv = ustrip(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(x.unit, y.unit),
        f"Cannot compare Q(x, {x.unit}) > Q(y, {y.unit}).",
    )
    yv = ustrip(x.unit, y)
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return _as_dimensionless_like(x, _exact(np.greater, lax.gt, xv, yv))


@quax.register(lax.gt_p)
def gt_p_vq(x: ArrayLike, y: ABCQ) -> ABCQ:
    """Greater than of an array and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.asarray(1_001.0)

    >>> q2 = u.quantity.Quantity(1.0, "")
    >>> jnp.greater(x, q2)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.Q(1.0, "")
    >>> jnp.greater(x, q2)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.Q(1.0, "m")
    >>> try:
    ...     jnp.greater(x, q2)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    yv = _value_vs_raw(y)
    yv = error_if_else_nan(  # TODO: customize Exception type
        yv,
        not is_unit_convertible(one, y.unit) and ~_unit_independent(x),
        f"Cannot compare x > Q(y, {y.unit}) (except for x=0 or +/-inf).",
    )
    return _as_dimensionless_like(y, _exact(np.greater, jnp.greater, x, yv))


@quax.register(lax.gt_p)
def gt_p_qv(x: ABCQ, y: ArrayLike) -> ABCQ:
    """Greater than comparison between a quantity and an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> y = jnp.asarray(0.9)

    >>> q1 = u.quantity.Quantity(1.0, "")
    >>> jnp.greater(q1, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1.0, "")
    >>> jnp.greater(q1, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1.0, "m")
    >>> try:
    ...     jnp.greater(q1, y)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    xv = _value_vs_raw(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(one, x.unit) and ~_unit_independent(y),
        f"Cannot compare Q(x, {x.unit}) > y (except for y=0 or +/-inf).",
    )
    return _as_dimensionless_like(x, _exact(np.greater, jnp.greater, xv, y))


# ==============================================================================


@quax.register(lax.igamma_p)
def igamma_p(a: float | int | ABCQ, x: ABCQ) -> ABCQ:
    """Regularized incomplete gamma function of a and x.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u


    >>> x = u.quantity.Quantity(1.0, "")
    >>> lax.igamma(1.0, x)
    Quantity(Array(0.63212..., dtype=float32...), unit='')

    >>> a = u.quantity.Quantity(1.0, "")
    >>> lax.igamma(a, x)
    Quantity(Array(0.63212..., dtype=float32...), unit='')

    >>> a = u.Q(1.0, "")
    >>> x = u.Q(1.0, "")
    >>> lax.igamma(a, x)
    Quantity(Array(0.63212..., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(
        x, lax.igamma(ustrip(AllowValue, one, a), ustrip(one, x))
    )


# ==============================================================================


@quax.register(lax.igammac_p)
def igammac_p(a: float | int | ABCQ, x: ABCQ) -> ABCQ:
    """Regularized upper incomplete gamma function of a and x.

    Examples
    --------
    >>> import quaxed.lax as qlax


    >>> x = u.quantity.Quantity(1.0, "")
    >>> qlax.igammac(1.0, x)
    Quantity(Array(0.36787..., dtype=float32...), unit='')

    >>> a = u.quantity.Quantity(1.0, "")
    >>> qlax.igammac(a, x)
    Quantity(Array(0.36787..., dtype=float32...), unit='')

    >>> a = u.Q(1.0, "")
    >>> x = u.Q(1.0, "")
    >>> qlax.igammac(a, x)
    Quantity(Array(0.36787..., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(
        x, lax.igammac(ustrip(AllowValue, one, a), ustrip(one, x))
    )


# ==============================================================================


@quax.register(lax.imag_p)
def imag_p(x: ABCQ) -> ABCQ:
    return revalue(x, lax.imag(ustrip(x)))


# ==============================================================================


@quax.register(lax.integer_pow_p)
def integer_pow_p(x: ABCQ, *, y: Any) -> ABCQ:
    """Integer power of a quantity.

    Examples
    --------
    >>> import unxt as u
    >>> q = u.quantity.Quantity(2, "m")
    >>> q**3
    Quantity(Array(8, dtype=int32...), unit='m3')

    >>> q = u.Q(2, "m")
    >>> q**3
    Quantity(Array(8, dtype=int32...), unit='m3')

    >>> q = u.StaticQuantity(2, "m")
    >>> q**3
    StaticQuantity(array(8), unit='m3')

    """
    if isinstance(x, StaticQuantity):
        value = np.pow(ustrip(x), y)
    else:
        value = lax.integer_pow(ustrip(x), y)
    return type_np(x)(value=value, unit=x.unit**y)


@quax.register(lax.integer_pow_p)
def integer_pow_p_abstractangle(x: AbstractAngle, /, *, y: Any) -> ABCQ:
    """Integer power of an Angle.

    Examples
    --------
    >>> import unxt as u
    >>> q = u.Angle(2, "deg")

    >>> q**3
    Quantity(Array(8, dtype=int32...), unit='deg3')

    """
    return integer_pow_p(convert(x, Quantity), y=y)


# ==============================================================================


@quax.register(lax.is_finite_p)
def is_finite_p(x: ABCQ) -> ABCQ:
    """Check if a quantity is finite.

    The result is a dimensionless quantity of the same type as the input, so
    that it shares a namespace with the input.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1.0, "m")
    >>> jnp.isfinite(q)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> bool(jnp.isfinite(q))
    True

    >>> q = u.quantity.Quantity(float("inf"), "m")
    >>> bool(jnp.isfinite(q))
    False

    >>> q = u.Q(1.0, "m")
    >>> jnp.isfinite(q)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> bool(jnp.isfinite(q))
    True

    >>> q = u.Q(float("inf"), "m")
    >>> bool(jnp.isfinite(q))
    False

    """
    return _as_dimensionless_like(x, lax.is_finite(ustrip(x)))


# ==============================================================================


@quax.register(jit_p)
def jit_p_q(x: ABCQ, /, *, name: str, **kw: Any) -> Any:
    """Call a jitted function of one quantity, taking ``jnp.sinc`` in true units.

    Every call goes on to quax's own ``jit_p`` rule. The one change is for
    ``jnp.sinc``, whose argument is first converted from a scaled-dimensionless
    unit (``%``, ``km / m``) to ``""``. Its range reduction rounds the stored
    number (``round(25 %)`` is ``25 %``) and then uses that integer as a plain
    number, which gives ``sinc(25 %) = 0``. The ``round_p`` rule itself keeps
    the input's unit, as ``round`` of a quantity should.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> round(float(u.ustrip("", jnp.sinc(u.Q(25.0, "%")))), 4)
    0.9003

    """
    if name == "sinc" and x.unit != one and is_unit_convertible(one, x.unit):
        x = uconvert(one, x)
    return jit_quax(x, name=name, **kw)


# ==============================================================================


@quax.register(lax.le_p)
def le_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Less than or equal to of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q1 = u.quantity.Quantity(1_001.0, "m")
    >>> q2 = u.quantity.Quantity(1.0, "km")
    >>> jnp.less_equal(q1, q2)
    Quantity(Array(False, dtype=bool...), unit='')

    >>> q1 = u.Q(1_001.0, "m")
    >>> q2 = u.Q(1.0, "km")
    >>> jnp.less_equal(q1, q2)
    Quantity(Array(False, dtype=bool...), unit='')

    """
    xv = ustrip(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(x.unit, y.unit),
        f"Cannot compare Q(x, {x.unit}) <= Q(y, {y.unit}).",
    )
    yv = ustrip(x.unit, y)
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return _as_dimensionless_like(x, _exact(np.less_equal, lax.le, xv, yv))


@quax.register(lax.le_p)
def le_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Less than or equal to of an array and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x1 = jnp.asarray(1.001)

    >>> q2 = u.quantity.Quantity(1.0, "")
    >>> jnp.less_equal(x1, q2)
    Quantity(Array(False, dtype=bool...), unit='')

    >>> q2 = u.Q(1.0, "")
    >>> jnp.less_equal(x1, q2)
    Quantity(Array(False, dtype=bool...), unit='')

    >>> q2 = u.Q(1.0, "m")
    >>> try:
    ...     jnp.less_equal(x1, q2)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    yv = _value_vs_raw(y)
    yv = error_if_else_nan(  # TODO: customize Exception type
        yv,
        not is_unit_convertible(one, y.unit) and ~_unit_independent(x),
        f"Cannot compare x <= Q(y, {y.unit}) (except for x=0 or +/-inf).",
    )
    return _as_dimensionless_like(y, _exact(np.less_equal, jnp.less_equal, x, yv))


@quax.register(lax.le_p)
def le_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Less than or equal to of a quantity and an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> y1 = jnp.asarray(0.9)

    >>> q1 = u.quantity.Quantity(1.0, "")
    >>> jnp.less_equal(q1, y1)
    Quantity(Array(False, dtype=bool...), unit='')

    >>> q1 = u.Q(1.0, "")
    >>> jnp.less_equal(q1, y1)
    Quantity(Array(False, dtype=bool...), unit='')

    >>> q1 = u.Q(1.0, "m")
    >>> try:
    ...     jnp.less_equal(q1, y1)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    xv = _value_vs_raw(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(one, x.unit) and ~_unit_independent(y),
        f"Cannot compare Q(x, {x.unit}) <= y (except for y=0 or +/-inf).",
    )
    return _as_dimensionless_like(x, _exact(np.less_equal, jnp.less_equal, xv, y))


# ==============================================================================


@quax.register(lax.lgamma_p)
def lgamma_p(x: ABCQ) -> ABCQ:
    """Log-gamma function of a quantity.

    Examples
    --------
    >>> import quaxed.scipy as jsp

    >>> q = u.quantity.Quantity(3, "")
    >>> jsp.special.gammaln(q)
    Quantity(Array(0.693147..., dtype=float32...), unit='')

    >>> q = u.Q(3, "")
    >>> jsp.special.gammaln(q)
    Quantity(Array(0.693147..., dtype=float32...), unit='')

    """
    # TODO: are there any units that this can support?
    return _as_dimensionless_like(x, lax.lgamma(ustrip(one, x)))


# ==============================================================================


@quax.register(lax.log1p_p)
def log1p_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Logarithm of 1 plus a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(-1, "")
    >>> jnp.log1p(q)
    Quantity(Array(-inf, dtype=float32...), unit='')

    >>> q = u.Q(-1, "")
    >>> jnp.log1p(q)
    Quantity(Array(-inf, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.log1p_p.bind(ustrip(one, x), **kw))


# ==============================================================================


# `no cover`: the coverage job resolves the *oldest* supported dependencies, so
# this block cannot run there. The newest-deps job exercises it, without `--cov`.
if JAX_VERSION >= (0, 11, 2):  # pragma: no cover -- jax-version guard
    # `jnp.log2` lowered to `log_p` / `div_p` before JAX 0.11.2, which gave it
    # its own `log2_p` primitive. Without this rule `quax` falls through to
    # materialising the operand, which `AbstractQuantity` refuses.

    @quax.register(lax.log2_p)
    def log2_p(x: ABCQ, /, **kw: Any) -> ABCQ:
        """Base-2 logarithm of a quantity.

        Examples
        --------
        >>> import quaxed.numpy as jnp
        >>> import unxt as u

        >>> q = u.quantity.Quantity(2, "")
        >>> jnp.log2(q)
        Quantity(Array(1., dtype=float32...), unit='')

        >>> q = u.Q(2, "")
        >>> jnp.log2(q)
        Quantity(Array(1., dtype=float32...), unit='')

        """
        return _as_dimensionless_like(x, lax.log2_p.bind(ustrip(one, x), **kw))


# ==============================================================================


@quax.register(lax.log_p)
def log_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Logarithm of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "")
    >>> jnp.log(q)
    Quantity(Array(0., dtype=float32...), unit='')

    >>> q = u.Q(1, "")
    >>> jnp.log(q)
    Quantity(Array(0., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.log_p.bind(ustrip(one, x), **kw))


# ==============================================================================


@quax.register(lax.logistic_p)
def logistic_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Logistic (sigmoid) of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1.0, "")
    >>> qlax.logistic(q)
    Quantity(Array(0.7310586, dtype=float32...), unit='')

    >>> q = u.Q(1.0, "")
    >>> qlax.logistic(q)
    Quantity(Array(0.7310586, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.logistic_p.bind(ustrip(one, x), **kw))


# ==============================================================================


@quax.register(lax.le_to_p)
def le_to_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Less than or equal to of two quantities, in the total order that sorts NaN.

    ``jnp.searchsorted`` lowers to it.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> edges = u.Q(jnp.asarray([0.0, 1.0, 2.0]), "km")
    >>> x = u.Q(jnp.asarray([500.0, 1000.0]), "m")
    >>> jnp.searchsorted(edges, x, side="right")
    Array([1, 2], dtype=int32)

    """
    xv = ustrip(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(x.unit, y.unit),
        f"Cannot compare Q(x, {x.unit}) <= Q(y, {y.unit}).",
    )
    yv = ustrip(x.unit, y)  # this can change the dtype
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return _as_dimensionless_like(x, lax.le_to_p.bind(xv, yv))


# ==============================================================================


@quax.register(lax.lt_p)
def lt_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Less than of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    `Quantity`:

    >>> x = u.quantity.Quantity(1.0, "km")
    >>> y = u.quantity.Quantity(2000.0, "m")
    >>> x < y
    Quantity(Array(True, dtype=bool...), unit='')

    >>> jnp.less(x, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> x = u.quantity.Quantity([1.0, 2, 3], "km")
    >>> x < y
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    >>> jnp.less(x, y)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    `Quantity` (via ``u.Q``):

    >>> x = u.Q(1.0, "km")
    >>> y = u.Q(2000.0, "m")
    >>> x < y
    Quantity(Array(True, dtype=bool...), unit='')

    >>> jnp.less(x, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> x = u.Q([1.0, 2, 3], "km")
    >>> x < y
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    >>> jnp.less(x, y)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    """
    # Check if the units are convertible.
    xv = ustrip(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(x.unit, y.unit),
        f"Cannot compare Q(x, {x.unit}) < Q(y, {y.unit}).",
    )
    # Strip the units to compare the values.
    yv = ustrip(x.unit, y)  # this can change the dtype
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)

    return _as_dimensionless_like(x, _exact(np.less, jnp.less, xv, yv))


@quax.register(lax.lt_p)
def lt_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Less than of an array and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    `Quantity`:

    >>> x = jnp.asarray([1.0])
    >>> y = u.quantity.Quantity(2.0, "")

    Note that `JAX` does support passing the comparison to
    a different class.

    >>> x < y
    Quantity(Array([ True], dtype=bool), unit='')

    But we can always use the `jnp.less` function.

    >>> jnp.less(x, y)
    Quantity(Array([ True], dtype=bool), unit='')

    >>> x = jnp.asarray([1.0, 2, 3])
    >>> jnp.less(x, y)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    `Quantity` (via ``u.Q``):

    >>> y = u.Q(2.0, "")
    >>> jnp.less(x, y)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    >>> x = jnp.asarray([1.0, 2, 3])
    >>> jnp.less(x, y)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    >>> y = u.Q(2.0, "m")
    >>> try:
    ...     jnp.less(x, y)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    yv = _value_vs_raw(y)
    yv = error_if_else_nan(  # TODO: customize Exception type
        yv,
        not is_unit_convertible(one, y.unit) and ~_unit_independent(x),
        f"Cannot compare x < Q(y, {y.unit}) (except for x=0 or +/-inf).",
    )
    return _as_dimensionless_like(y, _exact(np.less, jnp.less, x, yv))


@quax.register(lax.lt_p)
def lt_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Compare a unitless quantity to a value.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    `Quantity`:

    >>> x = u.quantity.Quantity(1, "")
    >>> y = 2
    >>> x < y
    Quantity(Array(True, dtype=bool...), unit='')

    >>> jnp.less(x, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> x = u.quantity.Quantity([1, 2, 3], "")
    >>> x < y
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    >>> jnp.less(x, y)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    `Quantity` (via ``u.Q``):

    >>> x = u.Q(1, "")
    >>> y = 2
    >>> x < y
    Quantity(Array(True, dtype=bool...), unit='')

    >>> jnp.less(x, y)
    Quantity(Array(True, dtype=bool...), unit='')

    >>> x = u.Q([1, 2, 3], "")
    >>> x < y
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    >>> jnp.less(x, y)
    Quantity(Array([ True, False, False], dtype=bool), unit='')

    >>> x = u.Q([1, 2], "m")
    >>> try:
    ...     jnp.less(x, y)
    ... except Exception as e:
    ...     print("can't compare")
    can't compare

    """
    xv = _value_vs_raw(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(one, x.unit) and ~_unit_independent(y),
        f"Cannot compare Q(x, {x.unit}) < y (except for y=0 or +/-inf).",
    )
    return _as_dimensionless_like(x, _exact(np.less, jnp.less, xv, y))


# ==============================================================================


@quax.register(lax.lt_to_p)
def lt_to_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Less than of two quantities, in the total order that sorts NaN.

    ``jnp.searchsorted`` lowers to it, and so ``jnp.digitize`` and ``jnp.interp``.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = u.Q(jnp.arange(0, 10), "deg")
    >>> x_bins = u.Q(jnp.linspace(0, 10, 4), "deg")
    >>> jnp.digitize(x, x_bins)
    Array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=int32)

    """
    xv = ustrip(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(x.unit, y.unit),
        f"Cannot compare Q(x, {x.unit}) < Q(y, {y.unit}).",
    )
    yv = ustrip(x.unit, y)  # this can change the dtype
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return _as_dimensionless_like(x, lax.lt_to_p.bind(xv, yv))


# ==============================================================================


@quax.register(lax.linalg.lu_p)
def lu_p_q(x: ABCQ, /) -> tuple[ABCQ, Int[Array, "..."], Int[Array, "..."]]:
    """LU decomposition of a quantity.

    Examples
    --------
    >>> from quaxed import lax
    >>> import unxt as u

    >>> x = u.Q([[1.0, 2.0], [3.0, 4.0]], "m")
    >>> lu, pivots, permutation = lax.linalg.lu(x)
    >>> lu
    Quantity(Array([[3.        , 4.        ],
                    [0.33333334, 0.6666666 ]], dtype=float32), unit='m')

    >>> pivots
    Array([1, 1], dtype=int32)

    """
    lu, pivots, permutation = lax.linalg.lu_p.bind(ustrip(x))
    return Q(lu, unit=x.unit), pivots, permutation


# ==============================================================================


@quax.register(lax.max_p)
def max_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Maximum of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q1 = u.quantity.Quantity(1, "m")
    >>> q2 = u.quantity.Quantity(2, "m")
    >>> jnp.maximum(q1, q2)
    Quantity(Array(2, dtype=int32...), unit='m')

    >>> q1 = u.Q(1, "m")
    >>> q2 = u.Q(2, "m")
    >>> jnp.maximum(q1, q2)
    Quantity(Array(2, dtype=int32...), unit='m')

    """
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), ustrip(x), ustrip(x.unit, y))
    return revalue(x, lax.max(xv, yv))


@quax.register(lax.max_p)
def max_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Maximum of an array and quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> x = jnp.array([1.0])
    >>> q2 = u.quantity.Quantity(2, "")
    >>> jnp.maximum(x, q2)
    Quantity(Array([2.], dtype=float32), unit='')

    >>> q2 = u.Q(2, "")
    >>> jnp.maximum(x, q2)
    Quantity(Array([2.], dtype=float32), unit='')

    A scaled-dimensionless quantity is compared in true units, not its own:

    >>> jnp.maximum(x, u.Q(100.0, "percent"))
    Quantity(Array([1.], dtype=float32), unit='')

    """
    yv = ustrip(one, y)
    return _as_dimensionless_like(y, lax.max(x, yv))


@quax.register(lax.max_p)
def max_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Maximum of an array and quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q1 = u.quantity.Quantity(2, "")
    >>> y = jnp.array([1.0])
    >>> jnp.maximum(q1, y)
    Quantity(Array([2.], dtype=float32), unit='')

    >>> q1 = u.Q(2, "")
    >>> jnp.maximum(q1, y)
    Quantity(Array([2.], dtype=float32), unit='')

    A scaled-dimensionless quantity is compared in true units, not its own:

    >>> jnp.maximum(u.Q(100.0, "percent"), y)
    Quantity(Array([1.], dtype=float32), unit='')

    """
    xv = ustrip(one, x)
    return _as_dimensionless_like(x, lax.max(xv, y))


@quax.register(lax.max_p)
def max_p_ss(x: StaticQuantity, y: StaticQuantity, /) -> StaticQuantity:
    """Maximum of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q1 = u.quantity.StaticQuantity(1, "m")
    >>> q2 = u.quantity.StaticQuantity(2, "m")
    >>> jnp.maximum(q1, q2)
    StaticQuantity(array(2), unit='m')

    """
    yv = ustrip(x.unit, y)
    return revalue(x, np.maximum(ustrip(x), yv))


# ==============================================================================


@quax.register(lax.min_p)
def min_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Minimum of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity([1, 2, 3], "m")
    >>> q2 = u.quantity.Quantity([2, 1, 3], "m")
    >>> jnp.minimum(q1, q2)
    Quantity(Array([1, 1, 3], dtype=int32), unit='m')

    >>> q3 = u.Q([1, 2, 3], "m")
    >>> q4 = u.Q([2, 1, 3], "m")
    >>> jnp.minimum(q3, q4)
    Quantity(Array([1, 1, 3], dtype=int32), unit='m')

    >>> jnp.minimum(q1, q4)
    Quantity(Array([1, 1, 3], dtype=int32), unit='m')

    >>> jnp.minimum(q3, q2)
    Quantity(Array([1, 1, 3], dtype=int32), unit='m')

    """
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), ustrip(x), ustrip(x.unit, y))
    return revalue(x, _exact(np.minimum, lax.min, xv, yv))


@quax.register(lax.min_p)
def min_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Minimum of an array and quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.array([1, 2, 3])
    >>> q = u.quantity.Quantity(2, "")
    >>> jnp.minimum(x, q)
    Quantity(Array([1, 2, 2], dtype=int32), unit='')

    >>> q = u.Q(2, "")
    >>> jnp.minimum(x, q)
    Quantity(Array([1, 2, 2], dtype=int32), unit='')

    A scaled-dimensionless quantity is compared in true units, not its own:

    >>> jnp.minimum(jnp.array([0.5]), u.Q(100.0, "percent"))
    Quantity(Array([0.5], dtype=float32), unit='')

    """
    return _as_dimensionless_like(y, lax.min(x, ustrip(one, y)))


@quax.register(lax.min_p)
def min_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Minimum of a quantity and an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(2, "")
    >>> x = jnp.array([1, 2, 3])
    >>> jnp.minimum(q, x)
    Quantity(Array([1, 2, 2], dtype=int32), unit='')

    >>> q = u.Q(2, "")
    >>> jnp.minimum(q, x)
    Quantity(Array([1, 2, 2], dtype=int32), unit='')

    A scaled-dimensionless quantity is compared in true units, not its own:

    >>> jnp.minimum(u.Q(100.0, "percent"), jnp.array([0.5]))
    Quantity(Array([0.5], dtype=float32), unit='')

    """
    return _as_dimensionless_like(x, lax.min(ustrip(one, x), y))


# ==============================================================================
# Multiplication


@quax.register(lax.mul_p)
def mul_p_qq(x: ABCQ, y: ABCQ, /, **kw: Any) -> ABCQ:
    """Multiplication of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(2, "m")
    >>> q2 = u.quantity.Quantity(3, "m")
    >>> jnp.multiply(q1, q2)
    Quantity(Array(6, dtype=int32...), unit='m2')

    >>> q1 = u.Q(2, "m")
    >>> q2 = u.Q(3, "m")
    >>> jnp.multiply(q1, q2)
    Quantity(Array(6, dtype=int32...), unit='m2')

    >>> q1 = u.quantity.Quantity(2, "m")
    >>> q2 = u.Q(3, "m")
    >>> jnp.multiply(q1, q2)
    Quantity(Array(6, dtype=int32...), unit='m2')

    """
    # Promote to a common type
    x, y = promote(x, y)
    # Multiply the units
    u = unit(x.unit * y.unit)
    # Multiply the values (use * to preserve numpy arrays for StaticQuantity)
    return type_np(x)(mul_qbind(ustrip(x), ustrip(y), **kw), unit=u)


@quax.register(lax.mul_p)
def mul_p_aa(x: AbstractAngle, y: AbstractAngle, /, **kw: Any) -> ABCQ:
    """Multiplication of an Angle by an Angle.

    The product of two angles is not itself angular (``rad**2``), so it degrades
    to a plain `Quantity`, mirroring ``Angle / Angle``.

    Examples
    --------
    >>> import unxt as u

    >>> u.Angle(2.0, "rad") * u.Angle(3.0, "rad")
    Quantity(Array(6., dtype=float32...), unit='rad2')

    """
    x, y = promote(x, y)
    return mul_p_qq(convert(x, Quantity), convert(y, Quantity), **kw)


@quax.register(lax.mul_p)
def mul_p_vq(x: ArrayLike, y: ABCQ, /, **kw: Any) -> ABCQ:
    """Multiplication of an array-like and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(2, "m")

    >>> 2.0 * q
    Quantity(Array(4., dtype=float32...), unit='m')

    >>> jnp.asarray(2) * q
    Quantity(Array(4, dtype=int32...), unit='m')

    >>> jnp.asarray([2, 3]) * q
    Quantity(Array([4, 6], dtype=int32), unit='m')

    >>> q = u.Q(2, "m")

    >>> 2.0 * q
    Quantity(Array(4., dtype=float32...), unit='m')

    >>> jnp.asarray(2) * q
    Quantity(Array(4, dtype=int32...), unit='m')

    >>> jnp.asarray([2, 3]) * q
    Quantity(Array([4, 6], dtype=int32), unit='m')

    """
    return revalue(y, _exact(np.multiply, partial(mul_qbind, **kw), x, ustrip(y)))


@quax.register(lax.mul_p)
def mul_p_qv(x: ABCQ, y: ArrayLike, /, **kw: Any) -> ABCQ:
    """Multiplication of a quantity and an array-like.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(2, "m")

    >>> q * 2.0
    Quantity(Array(4., dtype=float32...), unit='m')

    >>> q * jnp.asarray(2)
    Quantity(Array(4, dtype=int32...), unit='m')

    >>> q * jnp.asarray([2, 3])
    Quantity(Array([4, 6], dtype=int32), unit='m')

    >>> q = u.Q(2, "m")

    >>> q * 2.0
    Quantity(Array(4., dtype=float32...), unit='m')

    >>> q * jnp.asarray(2)
    Quantity(Array(4, dtype=int32...), unit='m')

    >>> q * jnp.asarray([2, 3])
    Quantity(Array([4, 6], dtype=int32), unit='m')

    """
    return revalue(x, _exact(np.multiply, partial(mul_qbind, **kw), ustrip(x), y))


@quax.register(lax.mul_p)
def mul_p_sqsq(x: StaticQuantity, y: StaticQuantity, /, **kw: Any) -> ABCQ:
    """Multiplication of two static quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.StaticQuantity(2, "m")
    >>> q2 = u.quantity.StaticQuantity(3, "m")
    >>> jnp.multiply(q1, q2)
    StaticQuantity(array(6), unit='m2')

    """
    # Multiply the units
    u = unit(x.unit * y.unit)
    # Multiply the values (use * to preserve numpy arrays for StaticQuantity)
    return type_np(x)(ustrip(x) * ustrip(y), unit=u)


# ==============================================================================


@quax.register(lax.ne_p)
def ne_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Inequality of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1, "m")
    >>> q2 = u.quantity.Quantity(2, "m")
    >>> jnp.not_equal(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 != q2
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.quantity.Quantity(1, "m")
    >>> jnp.not_equal(q1, q2)
    Quantity(Array(False, dtype=bool...), unit='')
    >>> q1 != q2
    Quantity(Array(False, dtype=bool...), unit='')

    >>> q1 = u.Q(1, "m")
    >>> q2 = u.Q(2, "m")
    >>> jnp.not_equal(q1, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 != q2
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.Q(1, "m")
    >>> jnp.not_equal(q1, q2)
    Quantity(Array(False, dtype=bool...), unit='')
    >>> q1 != q2
    Quantity(Array(False, dtype=bool...), unit='')

    """
    if not is_unit_convertible(x.unit, y.unit):
        msg = f"Cannot compare Q(x, {x.unit}) != Q(y, {y.unit})."
        raise UnitConversionError(msg)
    return _as_dimensionless_like(
        x, _exact(np.not_equal, jnp.not_equal, ustrip(x), ustrip(x.unit, y))
    )


@quax.register(lax.ne_p)
def ne_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Inequality of an array and a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = 1
    >>> q2 = u.quantity.Quantity(2, "")
    >>> jnp.not_equal(x, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> x != q2
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.quantity.Quantity(1, "")
    >>> jnp.not_equal(x, q2)
    Quantity(Array(False, dtype=bool...), unit='')
    >>> x != q2
    Quantity(Array(False, dtype=bool...), unit='')

    >>> x = u.Q(1, "")
    >>> q2 = u.Q(2, "")
    >>> jnp.not_equal(x, q2)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> x != q2
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q2 = u.Q(1, "")
    >>> jnp.not_equal(x, q2)
    Quantity(Array(False, dtype=bool...), unit='')
    >>> x != q2
    Quantity(Array(False, dtype=bool...), unit='')

    """
    yv = _value_vs_raw(y)
    yv = error_if_else_nan(  # TODO: customize Exception type
        yv,
        not is_unit_convertible(one, y.unit) and ~_unit_independent(x),
        f"Cannot compare x != Q(y, {y.unit}) (except for x=0 or +/-inf).",
    )
    return _as_dimensionless_like(y, _exact(np.not_equal, jnp.not_equal, x, yv))


@quax.register(lax.ne_p)
def ne_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Inequality of a quantity and an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = 1
    >>> q1 = u.quantity.Quantity(2, "")
    >>> jnp.not_equal(q1, x)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 != x
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.quantity.Quantity(1, "")
    >>> jnp.not_equal(q1, x)
    Quantity(Array(False, dtype=bool...), unit='')
    >>> q1 != x
    Quantity(Array(False, dtype=bool...), unit='')

    >>> x = u.Q(1, "")
    >>> q1 = u.Q(2, "")
    >>> jnp.not_equal(q1, x)
    Quantity(Array(True, dtype=bool...), unit='')
    >>> q1 != x
    Quantity(Array(True, dtype=bool...), unit='')

    >>> q1 = u.Q(1, "")
    >>> jnp.not_equal(q1, x)
    Quantity(Array(False, dtype=bool...), unit='')
    >>> q1 != x
    Quantity(Array(False, dtype=bool...), unit='')

    """
    xv = _value_vs_raw(x)
    xv = error_if_else_nan(  # TODO: customize Exception type
        xv,
        not is_unit_convertible(one, x.unit) and ~_unit_independent(y),
        f"Cannot compare Q(x, {x.unit}) != y (except for y=0 or +/-inf).",
    )
    return _as_dimensionless_like(x, _exact(np.not_equal, jnp.not_equal, xv, y))


# @quax.register(lax.ne_p)
# def ne_p_qv(x: ABCQ, y: ArrayLike) -> ArrayLike:
#     return lax.


# ==============================================================================


@quax.register(lax.neg_p)
def neg_p(x: ABCQ, /) -> ABCQ:
    """Negation of a quantity.

    Examples
    --------
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "m")
    >>> -q
    Quantity(Array(-1, dtype=int32...), unit='m')

    >>> q = u.Q(1, "m")
    >>> -q
    Quantity(Array(-1, dtype=int32...), unit='m')

    """
    return revalue(x, _exact(np.negative, lax.neg, ustrip(x)))


# =============================================================================


@quax.register(lax.nextafter_p)
def nextafter_p(x1: ABCQ, x2: ABCQ, /) -> ABCQ:
    """Next representable value after a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q1 = u.quantity.Quantity(1, "")
    >>> q2 = u.quantity.Quantity(2, "")
    >>> jnp.nextafter(q1, q2)
    Quantity(Array(1.0000001, dtype=float32...), unit='')

    >>> q1 = u.Q(1, "")
    >>> q2 = u.Q(2, "")
    >>> jnp.nextafter(q1, q2)
    Quantity(Array(1.0000001, dtype=float32...), unit='')

    """
    u = unit_of(x1)
    return revalue(x1, lax.nextafter(ustrip(u, x1), ustrip(u, x2)))


@quax.register(lax.nextafter_p)
def nextafter_p_qv(x1: ABCQ, x2: ArrayLike, /) -> ABCQ:
    """Next representable value after a quantity, toward a raw value.

    A raw ``x2`` is dimensionless. For a dimensionless ``x1`` it is converted to
    ``x1``'s unit; for a dimensionful ``x1`` only 0 and +/-inf have a direction
    that is the same in every unit (this is what ``jnp.spacing`` uses).

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q([1.0], "m")
    >>> jnp.nextafter(q, jnp.inf) > q
    Quantity(Array([ True], dtype=bool), unit='')

    """
    if is_unit_convertible(one, x1.unit):
        x2v = ustrip(x1.unit, Q(x2, one))
    else:
        x2v = error_if_else_nan(  # TODO: customize Exception type
            x2,
            ~_unit_independent(x2),
            f"Cannot nextafter Q(x, {x1.unit}) toward y (except for y=0 or +/-inf).",
        )
    return revalue(x1, lax.nextafter(ustrip(x1), x2v))


# =============================================================================


@quax.register(lax.not_p)
def not_p(x: ABCQ, /) -> ABCQ:
    """Bitwise NOT of a quantity.

    Examples
    --------
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "")
    >>> ~q
    Quantity(Array(-2, dtype=int32...), unit='')

    >>> q = u.Q(1, "")
    >>> ~q
    Quantity(Array(-2, dtype=int32...), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical not", x)
    return _as_dimensionless_like(x, lax.bitwise_not(ustrip(one, x)))


# ==============================================================================


# `no cover`: the coverage job resolves the *oldest* supported dependencies, so
# this block cannot run there. The newest-deps job exercises it, without `--cov`.
if JAX_VERSION >= (0, 11, 2):  # pragma: no cover -- jax-version guard
    # JAX 0.11.2 added the `one_minus_square_p` primitive (``1 - x**2``), which
    # the JVPs of `tanh`, `asin`, `acos` and `atanh` now use. Without this rule
    # differentiating them inside `quax.quaxify` falls through to materialising
    # the operand, which `AbstractQuantity` refuses.

    @quax.register(lax.one_minus_square_p)
    def one_minus_square_p(x: ABCQ, /, **kw: Any) -> ABCQ:
        """Compute ``1 - x**2`` of a dimensionless quantity.

        Examples
        --------
        >>> import jax, quax
        >>> from jax import lax
        >>> import unxt as u

        >>> quax.quaxify(jax.grad(lax.tanh))(u.Q(50.0, "%"))
        Quantity(Array(0.7864477, dtype=float32...), unit='')

        """
        return _as_dimensionless_like(
            x, lax.one_minus_square_p.bind(ustrip(one, x), **kw)
        )


# ==============================================================================


@quax.register(lax.or_p)
def or_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Bitwise OR of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q1 = u.quantity.Quantity(1, "")
    >>> q2 = u.quantity.Quantity(2, "")
    >>> jnp.bitwise_or(q1, q2)
    Quantity(Array(3, dtype=int32...), unit='')

    >>> q1 = u.Q(1, "")
    >>> q2 = u.Q(2, "")
    >>> jnp.bitwise_or(q1, q2)
    Quantity(Array(3, dtype=int32...), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical or", x, y)
    return _as_dimensionless_like(x, lax.bitwise_or(ustrip(one, x), ustrip(one, y)))


@quax.register(lax.or_p)
def or_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Bitwise OR of a dimensionless quantity and an array.

    A quantity operand keeps the result in the same quantity namespace:
    the result is a dimensionless quantity, mirroring :func:`and_p_qv`.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q([True, False, False], "")
    >>> arr = jnp.asarray([False, False, True])
    >>> jnp.logical_or(q, arr)
    Quantity(Array([ True, False,  True], dtype=bool), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical or", x, y)
    return _as_dimensionless_like(x, lax.or_p.bind(ustrip(one, x), y))


@quax.register(lax.or_p)
def or_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Bitwise OR of an array and a dimensionless quantity.

    See :func:`or_p_qv`: a quantity operand keeps the result dimensionless.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> arr = jnp.asarray([False, False, True])
    >>> q = u.Q([True, False, False], "")
    >>> jnp.logical_or(arr, q)
    Quantity(Array([ True, False,  True], dtype=bool), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical or", x, y)
    return _as_dimensionless_like(y, lax.or_p.bind(x, ustrip(one, y)))


# ==============================================================================


@quax.register(lax.pad_p)
def pad_p(operand: ABCQ, padding_value: ABCQ, /, *, padding_config: Any) -> ABCQ:
    """Pad a quantity with another quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> x = u.quantity.Quantity([1, 2, 3], "m")
    >>> padding_value = u.quantity.Quantity(0, "m")
    >>> qlax.pad(x, padding_value, padding_config=((1, 1, 0),))
    Quantity(Array([0, 1, 2, 3, 0], dtype=int32), unit='m')

    >>> x = u.Q([1, 2, 3], "m")
    >>> padding_value = u.Q(0, "m")
    >>> qlax.pad(x, padding_value, padding_config=((1, 1, 0),))
    Quantity(Array([0, 1, 2, 3, 0], dtype=int32), unit='m')

    """
    padding_value_stripped = ustrip(operand.unit, padding_value)
    operand_stripped = ustrip(operand)

    # Promote dtypes to ensure compatibility
    operand_stripped, padding_value_stripped = promote_dtypes_if_needed(
        (operand.dtype, padding_value.dtype), operand_stripped, padding_value_stripped
    )

    return revalue(
        operand,
        lax.pad_p.bind(
            operand_stripped, padding_value_stripped, padding_config=padding_config
        ),
    )


@quax.register(lax.pad_p)
def pad_p_array_padding(
    operand: ABCQ, padding_value: ArrayLike, /, *, padding_config: Any
) -> ABCQ:
    """Pad a quantity with an array padding value.

    This is only allowed when the padding value is zero everywhere.
    This enables operations like jnp.diag that internally use pad with 0.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = u.quantity.Quantity([1, 2, 3], "m")
    >>> jnp.diag(x)
    Quantity(Array([[1, 0, 0],
                        [0, 2, 0],
                        [0, 0, 3]], dtype=int32), unit='m')

    >>> x = u.Q([1, 2, 3], "m")
    >>> result = jnp.diag(x)
    >>> result.shape
    (3, 3)
    >>> result.unit
    Unit("m")

    """
    # Convert padding_value to array to ensure it has dtype
    known = known_value(padding_value)
    pad_val = jnp.asarray(padding_value)

    # Check that padding_value is zero everywhere
    pad_val = error_if_else_nan(
        pad_val,
        jnp.any(pad_val != 0) if known is None else np.any(known != 0),
        "Array padding values must be zero everywhere",
        keep_dtype=True,
    )

    op_val = ustrip(operand)  # Promote dtypes to ensure compatibility
    op_val, pad_val = promote_dtypes_if_needed(
        (operand.dtype, pad_val.dtype), op_val, pad_val
    )

    return revalue(
        operand, lax.pad_p.bind(op_val, pad_val, padding_config=padding_config)
    )


# ==============================================================================


@quax.register(lax.polygamma_p)
def polygamma_p(m: ArrayLike, x: ABCQ, /) -> ABCQ:
    """Polygamma function of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax

    >>> q = u.quantity.Quantity(3.0, "")
    >>> qlax.polygamma(1.0, q)
    Quantity(Array(0.39493403, dtype=float32...), unit='')

    >>> q = u.Q(3.0, "")
    >>> qlax.polygamma(1.0, q)
    Quantity(Array(0.39493403, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.polygamma(m, ustrip(one, x)))


# ==============================================================================


# `no cover`: the coverage job resolves the *oldest* supported dependencies, so
# this block cannot run there. The newest-deps job exercises it, without `--cov`.
if JAX_VERSION >= (0, 12, 0):  # pragma: no cover -- jax-version guard
    # JAX 0.12 added the `polynomial_p` primitive, which `jnp.polyval` (and so
    # e.g. `jax.scipy.special.spence`) now lowers to, instead of `mul` / `add`.
    # Without these rules `quax` falls through to materialising the operand,
    # which `AbstractQuantity` refuses.

    def _polynomial(x: Any, coeffs: tuple[Any, ...], kw: dict[str, Any]) -> ABCQ:
        """Evaluate ``sum_k coeffs[k] * x**k`` with units.

        The result is in the unit of ``coeffs[0]`` (dimensionless if raw), and
        each ``coeffs[k]`` is converted to that unit divided by ``x``'s unit to
        the ``k``. Raw operands are dimensionless. The stripped values are
        dtype-promoted, since a unit conversion can make a coefficient float.
        A ``StaticQuantity`` constant term gives a ``Quantity``: the result is
        computed, so it may be traced.
        """
        x_unit = x.unit if isinstance(x, ABCQ) else one
        c0 = coeffs[0]
        out_unit = c0.unit if isinstance(c0, ABCQ) else one
        xv, *cs = promote_dtypes(
            ustrip(x) if isinstance(x, ABCQ) else jnp.asarray(x),
            *(
                ustrip(out_unit / x_unit**k, c if isinstance(c, ABCQ) else Q(c, one))
                for k, c in enumerate(coeffs)
            ),
        )
        out = lax.polynomial(xv, cs, **kw)
        if isinstance(c0, StaticQuantity):
            return Q(out, unit=out_unit)
        if isinstance(c0, ABCQ):
            return revalue(c0, out)
        return _as_dimensionless_like(x, out)

    @quax.register(lax.polynomial_p)
    def polynomial_p(x: ABCQ, /, *coeffs: ABCQ | ArrayLike, **kw: Any) -> ABCQ:
        """Evaluate a polynomial at a quantity.

        Examples
        --------
        >>> import quaxed.numpy as jnp
        >>> import unxt as u

        >>> jnp.polyval(jnp.array([2.0, 3.0]), u.Q(2.0, ""))
        Quantity(Array(7., dtype=float32), unit='')

        With quantity coefficients, coefficient ``k`` is converted to the
        result unit over ``x``'s unit to the ``k``: ``lax.polynomial(1 min,
        [3 m, 2 m/s])`` is ``123 m``.

        """
        return _polynomial(x, coeffs, kw)

    @quax.register(lax.polynomial_p)
    def polynomial_p_v(
        x: ArrayLike, c0: ABCQ, /, *coeffs: ABCQ | ArrayLike, **kw: Any
    ) -> ABCQ:
        """Evaluate a polynomial with quantity coefficients at a raw array.

        Examples
        --------
        >>> import quaxed.numpy as jnp
        >>> import unxt as u

        >>> jnp.polyval(u.Q([2.0, 3.0], ""), 2.0)
        Quantity(Array(7., dtype=float32), unit='')

        """
        # Not covered: a raw `x` with a raw constant term but a quantity in a
        # higher term (all coefficients must then be dimensionless). That only
        # dispatches when `x` is a quantity; add a rule if the case shows up.
        return _polynomial(x, (c0, *coeffs), kw)


# ==============================================================================


@quax.register(lax.population_count_p)
def population_count_p(x: ABCQ, /) -> ABCQ:
    r"""Return population count of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax

    >>> q = u.quantity.Quantity(3, "")
    >>> qlax.population_count(q)
    Quantity(Array(2, dtype=int32...), unit='')

    >>> q = u.Q(3, "")
    >>> qlax.population_count(q)
    Quantity(Array(2, dtype=int32...), unit='')

    """
    return _as_dimensionless_like(x, lax.population_count(ustrip(one, x)))


# ==============================================================================


@quax.register(lax.pow_p)
def pow_p_qf(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Power of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(2.0, "m")
    >>> y = jnp.array(3)
    >>> jnp.pow(q1, y)
    Quantity(Array(8., dtype=float32...), unit='m3')
    >>> q1**y
    Quantity(Array(8., dtype=float32...), unit='m3')

    >>> q1 = u.Q(2.0, "m")
    >>> jnp.pow(q1, y)
    Quantity(Array(8., dtype=float32...), unit='m3')
    >>> q1**y
    Quantity(Array(8., dtype=float32...), unit='m3')

    A dimensionless base takes any exponent, including an array or a traced
    one, and stays dimensionless:

    >>> u.Q([0.5, 2.0], "") ** jnp.array([1.0, 2.0])
    Quantity(Array([0.5, 4. ], dtype=float32), unit='')
    >>> u.Q([50.0, 200.0], "%") ** jnp.array([1.0, 2.0])
    Quantity(Array([0.5, 4. ], dtype=float32), unit='')

    """
    # The result unit ``unit ** y`` needs a concrete scalar ``y``, but a
    # dimensionless base never needs it: strip in true units (so a scaled base
    # like ``%`` is exact) and the result is dimensionless for any ``y``.
    if x.unit.is_equivalent(one):
        return _as_dimensionless_like(x, lax.pow(ustrip(one, x), y))
    return type_np(x)(value=lax.pow(ustrip(x), y), unit=x.unit**y)


@quax.register(lax.pow_p)
def pow_p_q_bareq(x: ABCQ, y: Quantity, /) -> ABCQ:
    """Power of a quantity by a dimensionless quantity exponent.

    The exponent must be dimensionless; a dimensionful exponent raises
    ``UnitConversionError`` at trace time via ``ustrip("", y)``. This handles
    the default :class:`~unxt.Quantity` exponent; the parametric-exponent case
    is registered by the ``unxts.parametric`` package.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(2.0, "m")
    >>> p = u.Q(3, "")
    >>> jnp.pow(q1, p)
    Quantity(Array(8., dtype=float32...), unit='m3')
    >>> q1**p
    Quantity(Array(8., dtype=float32...), unit='m3')

    Non-scalar exponents raise a ValueError, unless the base is dimensionless
    (see :func:`pow_p_qf`):

    >>> p_arr = u.Q([3, 2], "")
    >>> try:
    ...     q1**p_arr
    ... except ValueError as e:
    ...     print(e)
    Exponent must be a scalar.

    >>> u.Q([2.0, 2.0], "") ** p_arr
    Quantity(Array([8., 4.], dtype=float32), unit='')

    """
    y0 = ustrip("", y)[()]
    if y0.ndim != 0 and not x.unit.is_equivalent(one):
        msg = "Exponent must be a scalar."
        raise ValueError(msg)
    # An angle to a power is not an angle.
    return pow_p_qf(convert(x, Quantity) if isinstance(x, AbstractAngle) else x, y0)


@quax.register(lax.pow_p)
def pow_p_v_bareq(x: ArrayLike, y: Quantity, /) -> ABCQ:
    """Array raised to a dimensionless quantity exponent.

    Handles the default :class:`~unxt.Quantity` exponent; the
    parametric-exponent case is registered by the ``unxts.parametric`` package.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.array([2.0])
    >>> p = u.Q(3, "")
    >>> jnp.pow(x, p)
    Quantity(Array([8.], dtype=float32), unit='')

    """
    return _as_dimensionless_like(y, lax.pow(x, ustrip("", y)))


@quax.register(lax.pow_p)
def pow_p_abstractangle_arraylike(x: AbstractAngle, y: ArrayLike, /) -> ABCQ:
    """Power of an Angle by redispatching to Quantity.

    Examples
    --------
    >>> import math
    >>> import unxt as u

    >>> q1 = u.Angle(10.0, "deg")
    >>> y = 3.0
    >>> q1**y
    Quantity(Array(1000., dtype=float32...), unit='deg3')

    """
    return pow_p_qf(convert(x, Quantity), y)


# ==============================================================================


@quax.register(lax.real_p)
def real_p(x: ABCQ, /) -> ABCQ:
    """Real part of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> jnp.real(u.quantity.Quantity(1.0, "m"))
    Quantity(Array(1., dtype=float32...), unit='m')

    >>> jnp.real(u.quantity.Quantity(1 + 2j, "m"))
    Quantity(Array(1., dtype=float32...), unit='m')

    >>> jnp.real(u.Q(1.0, "m"))
    Quantity(Array(1., dtype=float32...), unit='m')

    >>> jnp.real(u.Q(1 + 2j, "m"))
    Quantity(Array(1., dtype=float32...), unit='m')

    """
    return revalue(x, lax.real(ustrip(x)))


# ==============================================================================


@quax.register(lax.reduce_and_p)
def reduce_and_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    # `all` returns a dimensionless quantity sharing the operand's namespace,
    # matching `reduce_or_p` (`any`).
    return _as_dimensionless_like(operand, lax.reduce_and_p.bind(ustrip(operand), **kw))


# ==============================================================================


@quax.register(lax.reduce_max_p)
def reduce_max_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    return revalue(operand, lax.reduce_max_p.bind(ustrip(operand), **kw))


# ==============================================================================


@quax.register(lax.reduce_min_p)
def reduce_min_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    return revalue(operand, lax.reduce_min_p.bind(ustrip(operand), **kw))


# ==============================================================================


@quax.register(lax.reduce_or_p)
def reduce_or_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    return _as_dimensionless_like(operand, lax.reduce_or_p.bind(ustrip(operand), **kw))


# ==============================================================================


@quax.register(lax.reduce_prod_p)
def reduce_prod_p(operand: ABCQ, /, *, axes: Axes, **kw: Any) -> ABCQ:
    value = lax.reduce_prod_p.bind(ustrip(operand), axes=axes, **kw)
    u = operand.unit ** prod(operand.shape[ax] for ax in axes)
    return type_np(operand)(value, unit=u)


@quax.register(lax.reduce_prod_p)
def reduce_prod_p_a(operand: AbstractAngle, /, *, axes: Axes, **kw: Any) -> ABCQ:
    """Product-reduction of an Angle array.

    The product of N angles is not angular (``rad**N``), so it degrades to a
    plain `Quantity`, mirroring ``Angle * Angle``.
    """
    return reduce_prod_p(convert(operand, Quantity), axes=axes, **kw)


# ==============================================================================


@quax.register(lax.reduce_sum_p)
def reduce_sum_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    return revalue(operand, lax.reduce_sum_p.bind(ustrip(operand), **kw))


# ==============================================================================


@quax.register(lax.regularized_incomplete_beta_p)
def regularized_incomplete_beta_q(
    a: ArrayLike | ABCQ, b: ArrayLike | ABCQ, x: ArrayLike, /
) -> Array:
    """Regularized incomplete beta function.

    Examples
    --------
    >>> import quaxed.scipy.special as jsp
    >>> import unxt as u

    >>> a = u.quantity.Quantity(2.0, "")
    >>> b = u.quantity.Quantity(3.0, "")
    >>> x = 0.5
    >>> jsp.betainc(a, b, x).round(7)
    Array(0.687..., dtype=float32...)

    >>> a = u.Q(2.0, "")
    >>> b = u.Q(3.0, "")
    >>> jsp.betainc(a, b, x).round(7)
    Array(0.687..., dtype=float32...)

    """
    a = ustrip(AllowValue, one, a)
    b = ustrip(AllowValue, one, b)
    return lax.regularized_incomplete_beta_p.bind(a, b, x)


@quax.register(lax.regularized_incomplete_beta_p)
def regularized_incomplete_beta_q(
    a: ArrayLike | ABCQ, b: ArrayLike | ABCQ, x: ABCQ, /
) -> ABCQ:
    """Regularized incomplete beta function.

    Examples
    --------
    >>> import quaxed.scipy.special as jsp
    >>> import unxt as u

    >>> a = 2.0
    >>> b = 3.0
    >>> x = u.quantity.Quantity(0.5, "")
    >>> jsp.betainc(a, b, x).round(7)
    Quantity(Array(0.687..., dtype=float32...), unit='')

    >>> x = u.Q(0.5, "")
    >>> jsp.betainc(a, b, x).round(7)
    Quantity(Array(0.687..., dtype=float32...), unit='')

    >>> x = u.Q(0.5, "m")
    >>> try:
    ...     jsp.betainc(a, b, x)
    ... except Exception as e:
    ...     print(e)
    'm' (length) and '' (dimensionless) are not convertible

    """
    a = ustrip(AllowValue, one, a)
    b = ustrip(AllowValue, one, b)
    xv = ustrip(one, x)
    return _as_dimensionless_like(x, lax.regularized_incomplete_beta_p.bind(a, b, xv))


# ==============================================================================


@quax.register(lax.rem_p)
def rem_p_aa(x: AbstractAngle, y: ABCQ, /) -> AbstractAngle:
    """Remainder of an angle and a quantity.

    Examples
    --------
    >>> import unxt as u

    >>> q = u.Angle([1, 2, 3], "deg")
    >>> q % u.Q(4, "deg")
    Angle(Array([1, 2, 3], dtype=int32), unit='deg')

    Integer operands in different units are promoted after conversion:

    >>> u.Angle(3, "rad") % u.Q(360, "deg")
    Angle(Array(3., dtype=float32...), unit='rad')

    """
    # Don't promote - preserve the Angle type. Use lax.rem (truncated
    # remainder) to match lax.rem_p, unlike ``%`` which is floor-mod.
    xv = ustrip(x)
    yv = ustrip(x.unit, y)  # this can change the dtype
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    return revalue(x, lax.rem(xv, yv))


@quax.register(lax.rem_p)
def rem_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Remainder of two quantities.

    Examples
    --------
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(10, "m")
    >>> q2 = u.quantity.Quantity(3, "m")
    >>> q1 % q2
    Quantity(Array(1, dtype=int32...), unit='m')

    >>> q1 = u.Q(10, "m")
    >>> q2 = u.Q(3, "m")
    >>> q1 % q2
    Quantity(Array(1, dtype=int32...), unit='m')

    Integer operands in different units are promoted after conversion:

    >>> u.Q(3, "rad") % u.Q(360, "deg")
    Quantity(Array(3., dtype=float32...), unit='rad')

    """
    x, y = promote(x, y)
    xv = ustrip(x)
    yv = ustrip(x.unit, y)  # this can change the dtype
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)
    # ``lax.rem_p`` is C-style *truncated* remainder (result takes the
    # dividend's sign); ``%`` is floor-mod (divisor's sign), which disagrees
    # whenever the operands' signs differ. Use ``lax.rem`` to match the
    # primitive, and ``np.fmod`` (also truncated) for a StaticQuantity so it
    # stays static instead of materialising to a JAX array.
    if isinstance(x.value, StaticValue):
        value = np.fmod(np.asarray(xv), np.asarray(yv))
    else:
        value = lax.rem(xv, yv)
    return revalue(x, value)


@quax.register(lax.rem_p)
def rem_p_qv(x: Quantity, y: ArrayLike, /) -> Quantity:
    """Remainder for a non-parametric dimensionless quantity and an array.

    The input quantity must be dimensionless; a dimensionful input raises
    ``UnitConversionError`` at trace time via ``ustrip("", x)``.

    Examples
    --------
    >>> import unxt as u
    >>> import quaxed.numpy as jnp
    >>> q = u.Quantity(10, "")
    >>> jnp.remainder(q, 3)
    Quantity(Array(1, dtype=int32...), unit='')

    """
    # Construct fresh (not replace): forces the dimensionless unit and rejects
    # a dimensionful x via ustrip("", x).
    return Quantity(lax.rem(ustrip("", x), y), unit=one)


# ==============================================================================


@quax.register(lax.reshape_p)
def reshape_p(operand: ABCQ, /, **kw: Any) -> ABCQ:
    """Reshape a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(jnp.arange(6), "m")
    >>> jnp.reshape(q, (3, 2))
    Quantity(Array([[0, 1],
                             [2, 3],
                             [4, 5]], dtype=int32), unit='m')

    >>> q = u.Q(jnp.arange(6), "m")
    >>> jnp.reshape(q, (3, 2))
    Quantity(Array([[0, 1],
                              [2, 3],
                              [4, 5]], dtype=int32), unit='m')

    """
    return revalue(operand, lax.reshape_p.bind(ustrip(operand), **kw))


# ==============================================================================


@quax.register(lax.rev_p)
def rev_p(operand: ABCQ, /, *, dimensions: Any) -> ABCQ:
    """Reverse a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> q = u.quantity.Quantity([0, 1, 2, 3], "m")
    >>> qlax.rev(q, dimensions=(0,))
    Quantity(Array([3, 2, 1, 0], dtype=int32), unit='m')

    >>> q = u.Q([0, 1, 2, 3], "m")
    >>> qlax.rev(q, dimensions=(0,))
    Quantity(Array([3, 2, 1, 0], dtype=int32), unit='m')

    """
    return revalue(operand, lax.rev(ustrip(operand), dimensions))


# ==============================================================================


@quax.register(lax.round_p)
def round_p(x: ABCQ, /, *, rounding_method: Any) -> ABCQ:
    """Round a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1.234, "m")
    >>> jnp.round(q, 2)
    Quantity(Array(1.23, dtype=float32...), unit='m')

    >>> q = u.Q(1.234, "m")
    >>> jnp.round(q, 2)
    Quantity(Array(1.23, dtype=float32...), unit='m')

    """
    x = _reduce_ratio(x)
    return revalue(x, lax.round(ustrip(x), rounding_method))


# ==============================================================================


@quax.register(lax.rsqrt_p)
def rsqrt_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Reciprocal square root of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1 / 4, "m")
    >>> qlax.rsqrt(q)
    Quantity(Array(2., dtype=float32...), unit='1 / m(1/2)')

    >>> q = u.Q(1 / 4, "m")
    >>> qlax.rsqrt(q)
    Quantity(Array(2., dtype=float32...), unit='1 / m(1/2)')

    """
    return type_np(x)(lax.rsqrt_p.bind(ustrip(x), **kw), unit=x.unit ** (-1 / 2))


# ==============================================================================


@quax.register(lax.rsqrt_p)
def rsqrt_p_abstractangle(x: AbstractAngle, /, **kw: Any) -> ABCQ:
    """Reciprocal square root of an Angle.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> qlax.rsqrt(u.Angle(0.25, "deg"))
    Quantity(Array(2., dtype=float32...), unit='1 / deg(1/2)')

    """
    return rsqrt_p(convert(x, Quantity), **kw)


# ==============================================================================


@quax.register(lax.scatter_p)
def scatter_p_qvq(
    operand: ABCQ, scatter_indices: ArrayLike, updates: ABCQ, /, **kw: Any
) -> ABCQ:
    """Write quantities into a quantity, as ``x.at[i].set(y)`` does.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import quax
    >>> import unxt as u

    >>> x = u.Q(jnp.asarray([1.0, 2.0, 3.0]), "km")
    >>> quax.quaxify(lambda x, y: x.at[1].set(y))(x, u.Q(500.0, "m"))
    Quantity(Array([1. , 0.5, 3. ], dtype=float32), unit='km')

    An integer quantity keeps its dtype, so the update must be a whole number in
    its unit:

    >>> x = u.Q(jnp.array([1, 2, 3]), "km")
    >>> x.at[1].set(u.Q(5000, "m"))
    Quantity(Array([1, 5, 3], dtype=int32), unit='km')

    >>> try:
    ...     x.at[1].set(u.Q(1500, "m"))
    ... except ValueError as e:
    ...     print(str(e).split(". ")[0])
    x.at[...].set: an integer quantity in 'km' cannot hold this update in 'm' exactly

    """
    _require_one_unit("x.at[...].set", operand, updates)
    operand = _as_traceable(operand)
    operand_v, updates_v = promote_dtypes_if_needed(
        (operand.dtype, updates.dtype),
        ustrip(operand),
        update_value("x.at[...].set", operand, updates),
    )
    return revalue(
        operand, lax.scatter_p.bind(operand_v, scatter_indices, updates_v, **kw)
    )


@quax.register(lax.scatter_p)
def scatter_p_vvq(
    operand: ArrayLike, scatter_indices: ArrayLike, updates: ABCQ, /, **kw: Any
) -> ABCQ:
    """Write quantities into an array, which takes their unit (see `lift_jq`).

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import quax
    >>> import unxt as u

    >>> def fill(xs):
    ...     buffer = jnp.zeros(3)
    ...     return jax.lax.fori_loop(0, 3, lambda i, b: b.at[i].set(2 * xs[i]), buffer)

    >>> quax.quaxify(fill)(u.Q(jnp.asarray([1.0, 2.0, 3.0]), "m"))
    Quantity(Array([2., 4., 6.], dtype=float32), unit='m')

    """
    _require_one_unit("x.at[...].set", updates)
    operand = quax.lift(operand, _as_traceable(updates))
    return scatter_p_qvq(operand, scatter_indices, updates, **kw)


# ==============================================================================


@quax.register(lax.scatter_add_p)
def scatter_add_p_qvq(
    operand: ABCQ, scatter_indices: ArrayLike, updates: ABCQ, /, **kw: Any
) -> ABCQ:
    """Scatter-add operator.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> indices = jnp.array([[4], [3], [1], [7]])

    # >>> updates = u.quantity.Quantity([9, 10, 11, 12], "m")
    # >>> tensor = u.quantity.Quantity(jnp.ones([8]), "m")
    # >>> qlax.scatter_add(
    # ...     tensor, indices, updates, dimension_numbers=qlax.ScatterDimensionNumbers
    # ... )

    """
    return revalue(
        operand,
        lax.scatter_add_p.bind(
            ustrip(operand),
            scatter_indices,
            update_value("x.at[...].add", operand, updates),
            **kw,
        ),
    )


@quax.register(lax.scatter_add_p)
def scatter_add_p_vvq(
    operand: ArrayLike, scatter_indices: ArrayLike, updates: ABCQ, /, **kw: Any
) -> ABCQ:
    """Scatter-add operator between an Array and a quantity.

    This is an interesting case where the quantity is the `updates`
    and the Array is the `operand`. For some reason when doing a ``scatter_add``
    between two quantity objects an intermediate Array operand is
    created. Therefore we need to pretend that the Array has the same units as
    the `updates`.

    """
    _require_one_unit("x.at[...].add", updates)
    operand = quax.lift(operand, updates)
    return scatter_add_p_qvq(operand, scatter_indices, updates, **kw)


# ==============================================================================


@quax.register(lax.select_n_p)
def select_n_p_q(which: ABCQ, /, *cases: ABCQ | ArrayLike) -> ABCQ | ArrayLike:
    """Select from cases using a dimensionless-quantity selector.

    Comparison/predicate primitives return a dimensionless boolean quantity.
    Such a selector must behave exactly like a raw-array
    one, so strip it and re-dispatch through ``qlax.select_n``: this single
    registration covers every combination of quantity / raw-array cases, and
    the result follows the *cases'* namespace (``Quantity``, ``Angle``,
    ``StaticQuantity``, or a raw array when all cases are arrays) -- handled
    uniformly by the array-selector registrations below. Requiring ``which`` to
    be a quantity keeps this from pirating an all-array ``select_n``.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    Selecting between quantities (e.g. ``jnp.where`` with a comparison mask):

    >>> a = u.Q([1.0, 5.0, 9.0], "km")
    >>> b = u.Q([2.0, 4.0, 10.0], "km")
    >>> jnp.where(a > b, a, b)
    Quantity(Array([ 2.,  5., 10.], dtype=float32), unit='km')

    Selecting between raw arrays (e.g. inside ``jnp.digitize``) stays a raw
    array:

    >>> x = u.Q(jnp.arange(0, 10), "deg")
    >>> x_bins = u.Q(jnp.linspace(0, 10, 4), "deg")
    >>> jnp.digitize(x, x_bins)
    Array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=int32)

    """
    return qlax.select_n(ustrip(one, which), *cases)


@quax.register(lax.select_n_p)
def select_n_p_jaq(
    which: ArrayLike, case0: AbstractAngle, /, *cases: ABCQ
) -> AbstractAngle:
    """Select from Angle and quantities using a non-quantity selector.

    This preserves the Angle type when the first case is an Angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> a = u.Angle([480, 720], "deg")
    >>> a % u.Q(360, "deg")
    Angle(Array([120,   0], dtype=int32), unit='deg')

    """
    u = unit_of(case0)
    all_cases = (case0, *cases)
    dtypes = tuple(case.dtype for case in all_cases)
    casesv = promote_dtypes_if_needed(dtypes, *(ustrip(u, case) for case in all_cases))

    return revalue(case0, lax.select_n(which, *casesv))


@quax.register(lax.select_n_p)
def select_n_p_jsq(which: ArrayLike, case0: StaticQuantity, /, *cases: ABCQ) -> Q:
    """Select from StaticQuantity and quantities using a non-quantity selector.

    StaticQuantity operations that go through JAX's select_n produce JAX arrays,
    so we return the (lightweight) default ``Quantity`` instead of trying to
    put a JAX array into a StaticQuantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> sq1 = u.StaticQuantity(10, "s")
    >>> sq2 = u.StaticQuantity(3, "s")
    >>> sq1 // sq2
    Quantity(Array(3, dtype=int32), unit='')

    """
    u = unit_of(case0)
    all_cases = (case0, *cases)
    dtypes = tuple(case.dtype for case in all_cases)
    casesv = promote_dtypes_if_needed(dtypes, *(ustrip(u, case) for case in all_cases))

    return Q(lax.select_n(which, *casesv), unit=u)


@quax.register(lax.select_n_p)
def select_n_p_jmixed(
    which: ArrayLike, /, *cases: ABCQ | ArrayLike
) -> ABCQ | ArrayLike:
    """Select from any mix of quantities and raw arrays.

    Each raw case is **intentionally** taken to be in the unit of the first
    quantity case (see `lift_jq`) -- so ``jnp.where`` attaches the quantity's
    unit to bare numbers rather than rejecting the mix (unlike ``jnp.concat``).
    ``jnp.where(mask, q, 0)``, ``jnp.select``, ``tril``, ``triu`` and ``trace``
    all fill with a raw zero through here, and a genuine raw-data operand is
    indistinguishable from that. For a strict, unit-checked select use
    ``unxt.experimental.where``; see the "``jnp.where`` adopts the quantity's
    unit for a raw-array branch" sharp bit.

    This signature also matches an all-array ``select_n``, which quax still
    dispatches inside a quaxified ``jit``. That is bound unchanged -- exactly
    what quax does when no rule matches -- since ``*cases`` cannot require a
    quantity in some position.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q([0.5, 2.0], "km")
    >>> jnp.select([q < u.Q(1, "km"), q < u.Q(3, "km")], [q, jnp.ones(2)])
    Quantity(Array([0.5, 1. ], dtype=float32), unit='km')

    >>> jnp.triu(u.Q([[1, 2], [3, 4]], "km"))
    Quantity(Array([[1, 2],
                              [0, 4]], dtype=int32), unit='km')

    """
    ref = next((c for c in cases if isinstance(c, ABCQ)), None)
    if ref is None:
        return lax.select_n_p.bind(which, *cases)
    ref = _as_traceable(ref)
    qs = tuple(c if isinstance(c, ABCQ) else quax.lift(c, ref) for c in cases)
    casesv = promote_dtypes_if_needed(
        tuple(q.dtype for q in qs), *(ustrip(ref.unit, q) for q in qs)
    )
    return revalue(ref, lax.select_n(which, *casesv))


@quax.register(lax.select_n_p)
def select_n_p_jqq(which: ArrayLike, /, *cases: ABCQ) -> ABCQ:
    """Select from a list of quantities using a non-quantity selector.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    We can use a non-quantity selector to select from a list of quantities.

    >>> a = u.Q([1.0, 5.0, 9.0], "kpc")
    >>> b = u.Q([2.0, 6.0, 10.0], "kpc")
    >>> mask = [a > u.Q(4, "kpc"), b < u.Q(8, "kpc")]
    >>> jnp.select(mask, [a, b], default=u.Q(0, "kpc"))
    Quantity(Array([2., 5., 9.], dtype=float32), unit='kpc')

    """
    # Promote all cases to a common type
    # (e.g., StaticQuantity + Quantity -> Quantity)
    cases = promote(*cases)
    u = unit_of(cases[0])
    dtypes = tuple(case.dtype for case in cases)
    casesv = promote_dtypes_if_needed(dtypes, *(ustrip(u, case) for case in cases))

    # If result is a JAX array but promoted type is StaticQuantity, use
    # Quantity
    return revalue(cases[0], lax.select_n(which, *casesv))


# ==============================================================================


@quax.register(lax.shift_right_arithmetic_p)
def shift_right_arithmetic_p(x: ABCQ, y: ABCQ | ArrayLike, /) -> ABCQ:
    """Shift right arithmetic of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "")
    >>> qlax.shift_right_arithmetic(q, 2)
    Quantity(Array(0, dtype=int32...), unit='')

    >>> q = u.Q(1, "")
    >>> qlax.shift_right_arithmetic(q, 2)
    Quantity(Array(0, dtype=int32...), unit='')

    The shift amount may be an array:

    >>> q = u.Q(jnp.array([4, 8]), "")
    >>> qlax.shift_right_arithmetic(q, jnp.array([1, 2]))
    Quantity(Array([2, 2], dtype=int32), unit='')

    """
    # Shift the stored ints and keep x's unit, as `shift_left_p` does: a shift
    # scales by 2**n, which commutes with any unit (incl. a scaled ``%``).
    return revalue(x, lax.shift_right_arithmetic(ustrip(x), ustrip(AllowValue, one, y)))


@quax.register(lax.shift_right_logical_p)
def shift_right_logical_p(x: ABCQ, y: ABCQ | ArrayLike, /) -> ABCQ:
    """Shift right logical of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q(jnp.array([4, 8]), "")
    >>> qlax.shift_right_logical(q, 2)
    Quantity(Array([1, 2], dtype=int32), unit='')
    >>> qlax.shift_right_logical(q, jnp.array([1, 2]))
    Quantity(Array([2, 2], dtype=int32), unit='')

    """
    # Shift the stored ints and keep x's unit, as `shift_left_p` does: a shift
    # scales by 2**n, which commutes with any unit (incl. a scaled ``%``).
    return revalue(x, lax.shift_right_logical(ustrip(x), ustrip(AllowValue, one, y)))


# ==============================================================================


@quax.register(lax.sign_p)
def sign_p(x: ABCQ, /) -> ArrayLike:
    """Sign of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(10, "m")
    >>> jnp.sign(q)
    Array(1, dtype=int32...)

    >>> q = u.Q(10, "m")
    >>> jnp.sign(q)
    Array(1, dtype=int32...)

    """
    return jnp.asarray(_exact(np.sign, lax.sign, ustrip(x)))


# ==============================================================================


@quax.register(lax.sin_p)
def sin_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Sine of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(90, "deg")
    >>> jnp.sin(q)
    Quantity(Array(1., dtype=float32...), unit='')

    >>> q = u.quantity.Quantity(jnp.pi / 2, "")
    >>> jnp.sin(q)
    Quantity(Array(1., dtype=float32...), unit='')

    >>> q = u.Q(90, "deg")
    >>> jnp.sin(q)
    Quantity(Array(1., dtype=float32...), unit='')

    >>> q = u.Q(jnp.pi / 2, "")
    >>> jnp.sin(q)
    Quantity(Array(1., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.sin_p.bind(_to_val_rad_or_one(x), **kw))


@quax.register(lax.sin_p)
def sin_p_abstractangle(x: AbstractAngle, /, **kw: Any) -> ABCQ:
    """Sine of an Angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Angle(90, "deg")
    >>> jnp.sin(q)
    Quantity(Array(1., dtype=float32...), unit='')

    """
    return sin_p(convert(x, Q), **kw)


# ==============================================================================


@quax.register(lax.sinh_p)
def sinh_p(x: ABCQ, /) -> ABCQ:
    """Sinh of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(90, "deg")
    >>> jnp.sinh(q)
    Quantity(Array(2.301299, dtype=float32...), unit='')

    >>> q = u.quantity.Quantity(jnp.pi / 2, "")
    >>> jnp.sinh(q)
    Quantity(Array(2.301299, dtype=float32...), unit='')

    >>> q = u.Q(90, "deg")
    >>> jnp.sinh(q)
    Quantity(Array(2.301299, dtype=float32...), unit='')

    >>> q = u.Q(jnp.pi / 2, "")
    >>> jnp.sinh(q)
    Quantity(Array(2.301299, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.sinh(_to_val_rad_or_one(x)))


# ==============================================================================


@quax.register(lax.shift_left_p)
def shift_left_p(x: ABCQ, y: ABCQ | ArrayLike, /, **kw: Any) -> ABCQ:
    """Shift left of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1, "")
    >>> qlax.shift_left(q, 2)
    Quantity(Array(4, dtype=int32...), unit='')

    >>> q = u.Q(1, "")
    >>> qlax.shift_left(q, 2)
    Quantity(Array(4, dtype=int32...), unit='')

    """
    return revalue(x, lax.shift_left(ustrip(x), ustrip(AllowValue, one, y)))


# ==============================================================================


@quax.register(lax.slice_p)
def slice_p(
    operand: ABCQ, /, *, start_indices: Any, limit_indices: Any, strides: Any
) -> ABCQ:
    return revalue(
        operand,
        lax.slice_p.bind(
            ustrip(operand),
            start_indices=start_indices,
            limit_indices=limit_indices,
            strides=strides,
        ),
    )


# ==============================================================================


# Called by `sort` (one operand), `argsort` (key + iota payload), and
# multi-operand `lax.sort` (sort by keys, reorder payloads alongside).
@quax.register(lax.sort_p)
def sort_p(
    operand0: ABCQ,
    *operands: ABCQ | ArrayLike,
    dimension: int,
    is_stable: bool,
    num_keys: int,
) -> tuple[ABCQ | ArrayLike, ...]:
    """Sort one or more operands, the first (a sort key) being a quantity.

    All operands are reordered together by the first ``num_keys`` keys. Each
    quantity operand is stripped to its array value for the underlying sort and
    re-wrapped afterwards, so every output keeps its own unit -- including when
    keys and payloads carry different units. Plain-array operands (e.g. the
    ``iota`` payload that ``argsort`` adds) pass through unwrapped.

    Requiring the first operand to be a quantity keeps this from matching (and
    pirating) an all-array sort.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    Sorting a single quantity preserves its unit:

    >>> q = u.Q([3.0, 1.0, 2.0], "m")
    >>> jnp.sort(q)
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    Sorting by a key quantity while carrying along a payload quantity of a
    *different* unit preserves each operand's unit:

    >>> pos = u.Q([3.0, 1.0, 2.0], "km")
    >>> vel = u.Q([30.0, 10.0, 20.0], "km/s")
    >>> sorted_pos, sorted_vel = qlax.sort(
    ...     (pos, vel), dimension=0, is_stable=True, num_keys=1
    ... )
    >>> sorted_pos
    Quantity(Array([1., 2., 3.], dtype=float32), unit='km')
    >>> sorted_vel
    Quantity(Array([10., 20., 30.], dtype=float32), unit='km / s')

    """
    all_operands = (operand0, *operands)
    stripped = [ustrip(op) if isinstance(op, ABCQ) else op for op in all_operands]
    outs = lax.sort_p.bind(  # type: ignore[no-untyped-call]
        *stripped, dimension=dimension, is_stable=is_stable, num_keys=num_keys
    )
    return tuple(
        revalue(op, out) if isinstance(op, ABCQ) else out
        for op, out in zip(all_operands, outs, strict=True)
    )


# ==============================================================================


@quax.register(lax.split_p)
def split_p(x: ABCQ, /, **kw: Any) -> list[ABCQ]:
    cls, u = type(x), x.unit
    return [cls(arr, unit=u) for arr in lax.split_p.bind(x.value, **kw)]  # type: ignore[no-untyped-call]


# ==============================================================================


@quax.register(lax.square_p)
def square_p(x: ABCQ, /) -> ABCQ:
    """Square of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(3, "m")
    >>> jnp.square(q)
    Quantity(Array(9, dtype=int32...), unit='m2')

    >>> q = u.Q(3, "m")
    >>> jnp.square(q)
    Quantity(Array(9, dtype=int32...), unit='m2')

    """
    return type_np(x)(_exact(np.square, lax.square, ustrip(x)), unit=x.unit**2)


@quax.register(lax.square_p)
def square_p_abstractangle(x: AbstractAngle, /) -> ABCQ:
    """Square of an Angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> jnp.square(u.Angle(3, "deg"))
    Quantity(Array(9, dtype=int32...), unit='deg2')

    """
    return square_p(convert(x, Quantity))


# ==============================================================================


@quax.register(lax.sqrt_p)
def sqrt_p_q(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Square root of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u
    >>> q = u.quantity.Quantity(9, "m")
    >>> jnp.sqrt(q)
    Quantity(Array(3., dtype=float32...), unit='m(1/2)')

    >>> q = u.Q(9, "m")
    >>> jnp.sqrt(q)
    Quantity(Array(3., dtype=float32...), unit='m(1/2)')

    """
    # Apply sqrt to the value and adjust the unit
    return type_np(x)(lax.sqrt_p.bind(ustrip(x), **kw), unit=x.unit ** (1 / 2))


@quax.register(lax.sqrt_p)
def sqrt_p_abstractangle(x: AbstractAngle, /, **kw: Any) -> ABCQ:
    """Square root of an Angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Angle(9, "deg")
    >>> jnp.sqrt(q)
    Quantity(Array(3., dtype=float32...), unit='deg(1/2)')

    """
    return sqrt_p_q(convert(x, Q), **kw)


# ==============================================================================


@quax.register(lax.squeeze_p)
def squeeze_p(x: ABCQ, /, *, dimensions: Any) -> ABCQ:
    """Squeeze a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(jnp.array([[[1], [2], [3]]]), "m")
    >>> jnp.squeeze(q)
    Quantity(Array([1, 2, 3], dtype=int32), unit='m')

    >>> q = u.Q(jnp.array([[[1], [2], [3]]]), "m")
    >>> jnp.squeeze(q)
    Quantity(Array([1, 2, 3], dtype=int32), unit='m')

    """
    return type_np(x)(lax.squeeze(ustrip(x), dimensions), unit=x.unit)


# ==============================================================================


@quax.register(lax.stop_gradient_p)
def stop_gradient_p(x: ABCQ, /) -> ABCQ:
    """Stop gradient of a quantity.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> q = u.quantity.Quantity(1.0, "m")
    >>> qlax.stop_gradient(q)
    Quantity(Array(1., dtype=float32...), unit='m')

    """
    return revalue(x, lax.stop_gradient(ustrip(x)))


# ==============================================================================
# Subtraction


@quax.register(lax.sub_p)
def sub_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Subtract two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1.0, "km")
    >>> q2 = u.quantity.Quantity(500.0, "m")
    >>> jnp.subtract(q1, q2)
    Quantity(Array(0.5, dtype=float32...), unit='km')
    >>> q1 - q2
    Quantity(Array(0.5, dtype=float32...), unit='km')

    >>> q1 = u.Q(1.0, "km")
    >>> q2 = u.Q(500.0, "m")
    >>> jnp.subtract(q1, q2)
    Quantity(Array(0.5, dtype=float32...), unit='km')
    >>> q1 - q2
    Quantity(Array(0.5, dtype=float32...), unit='km')

    The difference of two magnitudes has no reference level:

    >>> u.Q(20.0, "mag(AB)") - u.Q(19.0, "mag(AB)")
    Quantity(Array(1., dtype=float32...), unit='mag')

    """
    x, y = promote(x, y)
    x_unit, y_unit, out_unit = _sum_units(x.unit, y.unit, subtract=True)

    # Get the values, promoting if needed
    xv = ustrip(x_unit, x)
    yv = ustrip(y_unit, y)
    xv, yv = promote_dtypes_if_needed((x.dtype, y.dtype), xv, yv)

    if out_unit is x.unit:
        return revalue(x, xv - yv)
    return type_np(x)(xv - yv, unit=out_unit)


@quax.register(lax.sub_p)
def sub_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Subtract a quantity from an array.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = 1_000
    >>> q = u.quantity.Quantity(500.0, "")
    >>> jnp.subtract(x, q)
    Quantity(Array(500., dtype=float32...), unit='')

    >>> x - q
    Quantity(Array(500., dtype=float32...), unit='')

    >>> q = u.Q(500.0, "")
    >>> jnp.subtract(x, q)
    Quantity(Array(500., dtype=float32...), unit='')

    >>> x - q
    Quantity(Array(500., dtype=float32...), unit='')

    """
    y = uconvert(one, y)
    return revalue(y, _exact(np.subtract, jnp.subtract, x, ustrip(y)))


@quax.register(lax.sub_p)
def sub_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Subtract an array from a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(500.0, "")
    >>> y = 1_000
    >>> jnp.subtract(q, y)
    Quantity(Array(-500., dtype=float32...), unit='')

    >>> q - y
    Quantity(Array(-500., dtype=float32...), unit='')

    >>> q = u.Q(500.0, "")
    >>> jnp.subtract(q, y)
    Quantity(Array(-500., dtype=float32...), unit='')

    >>> q - y
    Quantity(Array(-500., dtype=float32...), unit='')

    """
    x = uconvert(one, x)
    return revalue(x, _exact(np.subtract, jnp.subtract, ustrip(x), y))


# ==============================================================================


@quax.register(lax.tan_p)
def tan_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Tangent of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(45, "deg")
    >>> jnp.tan(q)
    Quantity(Array(1., dtype=float32...), unit='')

    >>> q = u.quantity.Quantity(jnp.pi / 4, "")
    >>> jnp.tan(q)
    Quantity(Array(1., dtype=float32...), unit='')

    >>> q = u.Q(45, "deg")
    >>> jnp.tan(q)
    Quantity(Array(1., dtype=float32...), unit='')

    >>> q = u.Q(jnp.pi / 4, "")
    >>> jnp.tan(q)
    Quantity(Array(1., dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.tan_p.bind(_to_val_rad_or_one(x), **kw))


@quax.register(lax.tan_p)
def tan_p_abstractangle(x: AbstractAngle, /, **kw: Any) -> ABCQ:
    """Tangent of an Angle.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Angle(45, "deg")
    >>> jnp.tan(q)
    Quantity(Array(1., dtype=float32...), unit='')

    """
    return tan_p(convert(x, Quantity), **kw)


# ==============================================================================


if JAX_VERSION >= (0, 12, 1):  # pragma: no cover -- jax-version guard
    # JAX 0.12.1 added `sinpi_p`, `cospi_p` and `tanpi_p` (``sin(pi * x)`` etc.),
    # which e.g. `jax.scipy.special.betaln` now uses. Without these rules `quax`
    # falls through to materialising the operand, which `AbstractQuantity`
    # refuses. The operand is read as in `sin_p`, so ``sinpi(x)`` is
    # ``sin(pi * x)`` for an angle too.

    @quax.register(lax.sinpi_p)
    def sinpi_p(x: ABCQ, /, **kw: Any) -> ABCQ:
        """Sine of ``pi`` times a quantity: ``sinpi(50 %)`` is ``sin(pi / 2)``."""
        return _as_dimensionless_like(x, lax.sinpi_p.bind(_to_val_rad_or_one(x), **kw))

    @quax.register(lax.cospi_p)
    def cospi_p(x: ABCQ, /, **kw: Any) -> ABCQ:
        """Cosine of ``pi`` times a quantity: ``cospi(50 %)`` is ``cos(pi / 2)``."""
        return _as_dimensionless_like(x, lax.cospi_p.bind(_to_val_rad_or_one(x), **kw))

    @quax.register(lax.tanpi_p)
    def tanpi_p(x: ABCQ, /, **kw: Any) -> ABCQ:
        """Tangent of ``pi`` times a quantity: ``tanpi(25 %)`` is ``tan(pi / 4)``."""
        return _as_dimensionless_like(x, lax.tanpi_p.bind(_to_val_rad_or_one(x), **kw))


# ==============================================================================


@quax.register(lax.tanh_p)
def tanh_p(x: ABCQ, /, **kw: Any) -> ABCQ:
    """Hyperbolic tangent of a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.quantity.Quantity(45, "deg")
    >>> jnp.tanh(q)
    Quantity(Array(0.65579426, dtype=float32...), unit='')

    >>> q = u.quantity.Quantity(jnp.pi / 4, "")
    >>> jnp.tanh(q)
    Quantity(Array(0.65579426, dtype=float32...), unit='')

    >>> q = u.Q(45, "deg")
    >>> jnp.tanh(q)
    Quantity(Array(0.65579426, dtype=float32...), unit='')

    >>> q = u.Q(jnp.pi / 4, "")
    >>> jnp.tanh(q)
    Quantity(Array(0.65579426, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.tanh_p.bind(_to_val_rad_or_one(x), **kw))


# ==============================================================================


@quax.register(lax.top_k_p)
def top_k_p(operand: ABCQ, /, **kw: Any) -> list[ABCQ | Array]:
    """Top k elements of a quantity.

    ``top_k_p`` has ``multiple_results=True``: it returns ``[values, indices]``.
    Only the values carry the operand's unit; the indices are a raw ``int``
    array (dimensionless), like plain JAX.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> q = u.quantity.Quantity([1.0, 2, 3], "m")
    >>> qlax.top_k(q, k=2)
    [Quantity(Array([3., 2.], dtype=float32), unit='m'),
     Array([2, 1], dtype=int32)]

    >>> q = u.Q([1.0, 2, 3], "m")
    >>> qlax.top_k(q, k=2)
    [Quantity(Array([3., 2.], dtype=float32), unit='m'),
     Array([2, 1], dtype=int32)]

    """
    vals, idx = lax.top_k_p.bind(ustrip(operand), **kw)  # type: ignore[no-untyped-call]
    return [revalue(operand, vals), idx]


# ==============================================================================


@quax.register(lax.transpose_p)
def transpose_p(operand: ABCQ, /, *, permutation: Any) -> ABCQ:
    """Transpose a quantity.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.arange(6).reshape(2, 3)

    >>> q = u.quantity.Quantity(x, "m")
    >>> jnp.matrix_transpose(q)
    Quantity(Array([[0, 3], [1, 4], [2, 5]], dtype=int32), unit='m')

    >>> q = u.Q(x, "m")
    >>> jnp.matrix_transpose(q)
    Quantity(Array([[0, 3], [1, 4], [2, 5]], dtype=int32), unit='m')

    """
    return revalue(
        operand, lax.transpose_p.bind(ustrip(operand), permutation=permutation)
    )


# ==============================================================================


@quax.register(lax.xor_p)
def xor_p_qq(x: ABCQ, y: ABCQ, /) -> ABCQ:
    """Bitwise XOR of two quantities.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q1 = u.quantity.Quantity(1, "")
    >>> q2 = u.quantity.Quantity(2, "")
    >>> jnp.bitwise_xor(q1, q2)
    Quantity(Array(3, dtype=int32...), unit='')

    >>> q1 = u.Q(1, "")
    >>> q2 = u.Q(2, "")
    >>> jnp.bitwise_xor(q1, q2)
    Quantity(Array(3, dtype=int32...), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical xor", x, y)
    return _as_dimensionless_like(x, lax.bitwise_xor(ustrip(one, x), ustrip(one, y)))


@quax.register(lax.xor_p)
def xor_p_qv(x: ABCQ, y: ArrayLike, /) -> ABCQ:
    """Bitwise XOR of a dimensionless quantity and an array.

    A quantity operand keeps the result in the same quantity namespace:
    the result is a dimensionless quantity, mirroring :func:`and_p_qv`.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> q = u.Q([True, False, True], "")
    >>> arr = jnp.asarray([True, True, False])
    >>> jnp.logical_xor(q, arr)
    Quantity(Array([False,  True,  True], dtype=bool), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical xor", x, y)
    return _as_dimensionless_like(x, lax.xor_p.bind(ustrip(one, x), y))


@quax.register(lax.xor_p)
def xor_p_vq(x: ArrayLike, y: ABCQ, /) -> ABCQ:
    """Bitwise XOR of an array and a dimensionless quantity.

    See :func:`xor_p_qv`: a quantity operand keeps the result dimensionless.

    Examples
    --------
    >>> import quaxed.numpy as jnp
    >>> import unxt as u

    >>> arr = jnp.asarray([True, True, False])
    >>> q = u.Q([True, False, True], "")
    >>> jnp.logical_xor(arr, q)
    Quantity(Array([False,  True,  True], dtype=bool), unit='')

    """
    _require_dimensionless_bitwise("bitwise/logical xor", x, y)
    return _as_dimensionless_like(y, lax.xor_p.bind(x, ustrip(one, y)))


# ==============================================================================


@quax.register(lax.zeta_p)
def zeta_p(x: ABCQ, q: ArrayLike, /) -> ABCQ:
    """Hurwitz zeta function of a quantity.

    Computes the Hurwitz zeta function ζ(x, q) = Σ(k=0 to ∞) 1/(q+k)^x.

    Examples
    --------
    >>> import quaxed.lax as qlax
    >>> import unxt as u

    >>> x = u.quantity.Quantity(2.0, "")
    >>> qlax.zeta(x, 1.0).round(4)
    Quantity(Array(1.6449, dtype=float32...), unit='')

    >>> x = u.Q(2.0, "")
    >>> qlax.zeta(x, 1.0).round(4)
    Quantity(Array(1.6449, dtype=float32...), unit='')

    """
    return _as_dimensionless_like(x, lax.zeta_p.bind(ustrip(one, x), q))


# ==============================================================================


@quax.lift.register
def lift_jq(x: ArrayLike, like: ABCQ, /) -> ABCQ:
    """Start a loop's carry as a quantity, if the loop body returns one.

    The plain ``x`` is **intentionally** taken to be in ``like``'s unit, as
    ``jnp.where`` does for a raw-array branch (see `select_n_p_jmixed`):
    ``0.0`` is the usual placeholder for a value the first step sets.

    Without this rule `jax.lax.scan` traces its body with a plain carry, so
    whatever a step computes from the carry has the wrong unit, or none.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import quax
    >>> import unxt as u

    >>> def times_previous(xs):
    ...     return jax.lax.scan(lambda c, x: (x, c * x), 0.0, xs)[1]

    >>> quax.quaxify(times_previous)(u.Q(jnp.asarray([1.0, 2.0, 3.0]), "m"))
    Quantity(Array([0., 2., 6.], dtype=float32), unit='m2')

    """
    return revalue(like, jnp.asarray(x))
