"""Quax primitive registrations for QuantityMatrix arithmetic.

Registers handlers for the following JAX primitives:

- ``lax.add_p`` — element-wise addition
- ``lax.sub_p`` — element-wise subtraction
- ``lax.mul_p`` — element-wise multiplication
- ``lax.div_p`` — element-wise division
- ``lax.dot_general_p`` — dot product / matrix multiply
- ``lax.transpose_p`` — matrix transpose
- ``lax.gather_p`` — element-selection gather (e.g. jnp.diag)
- ``lax.reduce_sum_p`` — summation reduction

Rules returning a `QuantityMatrix` build it with the unchecked `_mk`: the value
is always a `lax` output and the unit an already-normalised `UnitsMatrix` built
from that value's own axes, so both converters and `__check_init__` are no-ops.
"""

import math
import operator
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import quax
from jax import lax
from jaxtyping import Array, ArrayLike

import unxt as u
from ._quantity_matrix import (
    QuantityMatrix,
    _convert_value,
    _scale_factors,
)
from ._units_matrix import UnitsMatrix
from ._utils import _DMLS
from unxt.quantity import AllowValue

# ── add / sub ────────────────────────────────────────────────────────────


@quax.register(lax.add_p)
def add_qm_qm(x: QuantityMatrix, y: QuantityMatrix, /) -> QuantityMatrix:
    """Element-wise addition of two `QuantityMatrix` objects.

    The result adopts the units of *x*.  Each element is converted from
    ``y.unit`` → ``x.unit`` before the numeric add.

    Works for both 1D (vector) and 2D (matrix) cases.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    2D case:

    >>> a = QuantityMatrix(jnp.ones((2, 2)), unit=(("m", "s"), ("kg", "rad")))
    >>> b = QuantityMatrix(jnp.ones((2, 2)), unit=(("km", "ms"), ("g", "deg")))

    >>> result = qnp.add(a, b)
    >>> result.unit.to_string()
    '((m, s), (kg, rad))'

    >>> result.value
    Array([[1001.       ,    1.001    ],
           [   1.001    ,    1.0174533]], dtype=float32)

    1D case:

    >>> a1d = QuantityMatrix(jnp.ones(3), unit=("m", "s", "kg"))
    >>> b1d = QuantityMatrix(jnp.ones(3), unit=("km", "ms", "g"))

    >>> result1d = qnp.add(a1d, b1d)
    >>> result1d.unit.to_string()
    '(m, s, kg)'

    >>> result1d.value
    Array([1001.   ,    1.001,    1.001], dtype=float32)

    """
    y_converted = _convert_value(y.value, y.unit, x.unit)
    return QuantityMatrix._mk(value=lax.add(x.value, y_converted), unit=x.unit)


@quax.register(lax.sub_p)
def sub_qm_qm(x: QuantityMatrix, y: QuantityMatrix, /) -> QuantityMatrix:
    """Element-wise subtraction of two `QuantityMatrix` objects.

    The result adopts the units of *x*.  Each element is converted from
    ``y.unit`` → ``x.unit`` before the numeric subtract.

    Works for both 1D (vector) and 2D (matrix) cases.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    2D case:

    >>> a = QuantityMatrix(jnp.ones((2, 2)), unit=(("m", "s"), ("kg", "rad")))
    >>> b = QuantityMatrix(
    ...     value=jnp.ones((2, 2)),
    ...     unit=(("km", u.unit("ms")), (u.unit("g"), u.unit("deg"))),
    ... )

    >>> result = qnp.subtract(a, b)
    >>> result.unit.to_string()
    '((m, s), (kg, rad))'

    >>> result.value
    Array([[-9.990000e+02,  9.990000e-01],
           [ 9.990000e-01,  9.825467e-01]], dtype=float32)

    1D case:

    >>> a1d = QuantityMatrix(value=jnp.ones(3), unit=("m", "s", "kg"))
    >>> b1d = QuantityMatrix(value=jnp.ones(3), unit=("km", u.unit("ms"), u.unit("g")))

    >>> result1d = qnp.subtract(a1d, b1d)
    >>> result1d.unit.to_string()
    '(m, s, kg)'

    >>> result1d.value
    Array([-999.   ,    0.999,    0.999], dtype=float32)

    """
    y_converted = _convert_value(y.value, y.unit, x.unit)
    return QuantityMatrix._mk(value=lax.sub(x.value, y_converted), unit=x.unit)


# ── mul / div (element-wise) ──────────────────────────────────────────────
#
# Element-wise (Hadamard) product / quotient. Unlike add/sub, the per-element
# units *compose* multiplicatively (no unit conversion), so `m * s -> m s`.
# QuantityMatrix subclasses AbstractQuantity, whose generic `mul_p` rule would
# do `x.unit * y.unit` and build the *left operand's* type — producing a plain
# Quantity wrapping a UnitsMatrix (a malformed object) when a Quantity is on the
# left. These handlers keep the result a QuantityMatrix for every operand order.


@quax.register(lax.mul_p)
def mul_qm_qm(x: QuantityMatrix, y: QuantityMatrix, /, **kw: Any) -> QuantityMatrix:
    """Element-wise product of two `QuantityMatrix` objects (units multiply)."""
    return QuantityMatrix._mk(value=x.value * y.value, unit=x.unit * y.unit)


@quax.register(lax.mul_p)
def mul_qm_qty(
    x: QuantityMatrix, y: u.AbstractQuantity, /, **kw: Any
) -> QuantityMatrix:
    """`QuantityMatrix` x uniform-unit Quantity: scale values, multiply units."""
    y_unit = u.unit_of(y)
    y_val = u.ustrip(AllowValue, y_unit, y)
    return QuantityMatrix._mk(value=x.value * y_val, unit=x.unit * y_unit)


@quax.register(lax.mul_p)
def mul_qty_qm(
    x: u.AbstractQuantity, y: QuantityMatrix, /, **kw: Any
) -> QuantityMatrix:
    """Quantity x `QuantityMatrix` — multiplication commutes."""
    return mul_qm_qty(y, x)  # pylint: disable=arguments-out-of-order  # commutes


@quax.register(lax.mul_p)
def mul_qm_arr(x: QuantityMatrix, y: jax.Array, /, **kw: Any) -> QuantityMatrix:
    """`QuantityMatrix` x dimensionless array: scale values, units unchanged."""
    return QuantityMatrix._mk(value=x.value * y, unit=x.unit)


@quax.register(lax.mul_p)
def mul_arr_qm(x: jax.Array, y: QuantityMatrix, /, **kw: Any) -> QuantityMatrix:
    """Dimensionless array x `QuantityMatrix`."""
    return QuantityMatrix._mk(value=x * y.value, unit=y.unit)


@quax.register(lax.div_p)
def div_qm_qm(x: QuantityMatrix, y: QuantityMatrix, /, **kw: Any) -> QuantityMatrix:
    """Element-wise quotient of two `QuantityMatrix` objects (units divide)."""
    return QuantityMatrix._mk(value=x.value / y.value, unit=x.unit / y.unit)


@quax.register(lax.div_p)
def div_qm_qty(
    x: QuantityMatrix, y: u.AbstractQuantity, /, **kw: Any
) -> QuantityMatrix:
    """`QuantityMatrix` / uniform-unit Quantity."""
    y_unit = u.unit_of(y)
    y_val = u.ustrip(AllowValue, y_unit, y)
    return QuantityMatrix._mk(value=x.value / y_val, unit=x.unit / y_unit)


@quax.register(lax.div_p)
def div_qty_qm(
    x: u.AbstractQuantity, y: QuantityMatrix, /, **kw: Any
) -> QuantityMatrix:
    """Uniform-unit Quantity / `QuantityMatrix` (not commutative)."""
    x_unit = u.unit_of(x)
    x_val = u.ustrip(AllowValue, x_unit, x)
    return QuantityMatrix._mk(value=x_val / y.value, unit=x_unit / y.unit)


@quax.register(lax.div_p)
def div_qm_arr(x: QuantityMatrix, y: jax.Array, /, **kw: Any) -> QuantityMatrix:
    """`QuantityMatrix` / dimensionless array: scale values, units unchanged."""
    return QuantityMatrix._mk(value=x.value / y, unit=x.unit)


@quax.register(lax.div_p)
def div_arr_qm(x: jax.Array, y: QuantityMatrix, /, **kw: Any) -> QuantityMatrix:
    """Dimensionless array / `QuantityMatrix` (units invert)."""
    return QuantityMatrix._mk(value=x / y.value, unit=_DMLS / y.unit)


# ── dot_general helpers ───────────────────────────────────────────────────


def _check_contract(lhs_dim: int, rhs_dim: int, /) -> None:
    """Validate that the contraction dimensions match.

    An explicit check (not ``assert``, which ``python -O`` strips) so a shape
    mismatch fails deterministically with a clear message.
    """
    if lhs_dim != rhs_dim:
        msg = (
            f"QuantityMatrix dot_general contraction mismatch: {lhs_dim} != {rhs_dim}."
        )
        raise ValueError(msg)


def _contract(
    scale_axes: str, subscripts: str, scales: np.ndarray, lhs: Array, rhs: Array, /
) -> Array:
    """Contract ``lhs`` and ``rhs``, each term multiplied by its unit factor.

    When every factor is 1 this is a plain product, which is ~3x faster.

    The cast to ``result_type(values, 1.0)`` keeps the result *at least* floating
    (so integers convert correctly) without widening float32 to float64 under
    ``jax_enable_x64``.
    """
    dtype = jnp.result_type(lhs, rhs, 1.0)
    if np.all(scales == 1):
        return jnp.einsum(subscripts, lhs.astype(dtype), rhs.astype(dtype))
    scaled = f"{scale_axes},{subscripts}"
    return jnp.einsum(scaled, jnp.asarray(scales, dtype=dtype), lhs, rhs)


def _dot_general_1d_1d(
    lhs: QuantityMatrix,
    rhs: QuantityMatrix,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> u.Q:
    """Vector dot product: (N,) @ (N,) → scalar.

    Result = Σ_i  lhs[i] * rhs[i]

    All terms must be unit-compatible. We convert to the unit of the first term.
    """
    n = lhs.shape[-1]
    _check_contract(n, rhs.shape[-1])

    # Reference unit: lhs.unit[0] * rhs.unit[0]
    ref_unit = lhs.unit[0] * rhs.unit[0]

    scales = _scale_factors(ref_unit, np.multiply(lhs.unit._units, rhs.unit._units))
    result_value = _contract("i", "...i,...i->...", scales, lhs.value, rhs.value)

    return u.Q(result_value, ref_unit)


def _dot_general_2d_1d(
    lhs: QuantityMatrix,
    rhs: QuantityMatrix,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> QuantityMatrix:
    """Matrix-vector multiply: (N, K) @ (K,) → (N,).

    For ``w = A @ v`` where ``A`` is ``(N, K)`` and ``v`` is ``(K,)``:

    ``w[i] = Σ_j  A[i, j] * v[j]``

    Each product ``A[i,j] * v[j]`` has unit ``A.unit[i][j] * v.unit[j]``.  All
    ``K`` terms in the sum for output row ``i`` must be unit-compatible.  We
    convert every term to the unit of the *first* term (``j = 0``) for each
    output row ``i``: ``ref[i] = A.unit[i][0] * v.unit[0]``.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    Identity matrix times a vector:

    >>> A = QuantityMatrix(jnp.eye(3), unit=(("", "", ""), ("", "", ""), ("", "", "")))
    >>> v = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "m", "m"))
    >>> w = qnp.matmul(A, v)
    >>> w.value
    Array([1., 2., 3.], dtype=float32)

    Mixed units on contraction axis (km column converted to m):

    >>> A2 = QuantityMatrix(
    ...     jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "km"), ("m", "km"))
    ... )
    >>> v2 = QuantityMatrix(jnp.array([1.0, 1.0]), unit=("s", "s"))
    >>> w2 = qnp.matmul(A2, v2)
    >>> w2.value
    Array([2001., 4003.], dtype=float32)
    >>> w2.unit.to_string()
    '(m s, m s)'

    """
    _check_contract(lhs.shape[-1], rhs.shape[-1])

    # 1) Output units: ref[i] = lhs.unit[i][0] * rhs.unit[0]
    out_unit = UnitsMatrix(np.multiply(lhs.unit._units[:, 0], rhs.unit._units[0]))

    # 2) Precompute scale factors: scale[i, j] converts
    #    lhs.unit[i][j]*rhs.unit[j] → ref[i]
    scale_2d = _scale_factors(
        out_unit._units[:, None],  # (N, 1) — broadcast over K
        np.multiply(lhs.unit._units, rhs.unit._units[None, :]),  # (N, K)
    )

    # 3) Vectorised contraction:
    #    w[..., i] = Σ_j  scale[i, j] * A[..., i, j] * v[..., j]
    accum = _contract("ij", "...ij,...j->...i", scale_2d, lhs.value, rhs.value)

    return QuantityMatrix._mk(value=accum, unit=out_unit)


def _dot_general_1d_2d(
    lhs: QuantityMatrix,
    rhs: QuantityMatrix,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> QuantityMatrix:
    """Vector-matrix multiply: (K,) @ (K, M) → (M,).

    For ``w = v @ A`` where ``v`` is ``(K,)`` and ``A`` is ``(K, M)``:

    ``w[k] = Σ_j  v[j] * A[j, k]``

    Each product ``v[j] * A[j,k]`` has unit ``v.unit[j] * A.unit[j][k]``.  All
    ``K`` terms in the sum for output column ``k`` must be unit-compatible.  We
    convert every term to the unit of the *first* term (``j = 0``) for each
    output column ``k``: ``ref[k] = v.unit[0] * A.unit[0][k]``.  This is the
    transpose of the matrix-vector case (:func:`_dot_general_2d_1d`).

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import unxts.linalg as ul

    Row vector times a matrix:

    >>> v = ul.QuantityMatrix(jnp.array([1.0, 1.0]), unit=("s", "s"))
    >>> A = ul.QuantityMatrix(
    ...     jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "km"), ("m", "km"))
    ... )
    >>> w = ul.vecmat(v, A)
    >>> w.value
    Array([4., 6.], dtype=float32)
    >>> w.unit.to_string()
    '(m s, km s)'

    """
    _check_contract(lhs.shape[-1], rhs.shape[-2])

    # 1) Output units: ref[k] = lhs.unit[0] * rhs.unit[0][k]
    out_unit = UnitsMatrix(np.multiply(lhs.unit._units[0], rhs.unit._units[0, :]))

    # 2) Precompute scale factors: scale[j, k] converts
    #    lhs.unit[j]*rhs.unit[j][k] → ref[k]
    scale_2d = _scale_factors(
        out_unit._units[None, :],  # (1, M) — broadcast over K
        np.multiply(lhs.unit._units[:, None], rhs.unit._units),  # (K, M)
    )

    # 3) Vectorised contraction:
    #    w[..., k] = Σ_j  scale[j, k] * v[..., j] * A[..., j, k]
    accum = _contract("jk", "...j,...jk->...k", scale_2d, lhs.value, rhs.value)

    return QuantityMatrix._mk(value=accum, unit=out_unit)


def _dot_general_2d_2d(
    lhs: QuantityMatrix,
    rhs: QuantityMatrix,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> QuantityMatrix:
    """Matrix multiply: (N, K) @ (K, M) → (N, M).

    For ``C = A @ B`` where ``A`` is ``(N, K)`` and ``B`` is ``(K, M)``:

    ``C[i, k] = Σ_j  A[i, j] * B[j, k]``

    Each product ``A[i,j] * B[j,k]`` has unit ``A.unit[i][j] * B.unit[j][k]``.
    All ``K`` terms in the sum **must** be unit-compatible.  We convert every
    term to the unit of the *first* term (``j = 0``) using `u.uconvert_value`,
    then sum with a plain matmul.

    The strategy:

    1. Pick a reference unit for each ``(i, k)`` output element:
       ``ref[i][k] = A.unit[i][0] * B.unit[0][k]``.
    2. For each contraction index ``j``, compute per-element conversion
       factors from ``A.unit[i][j] * B.unit[j][k]`` to ``ref[i][k]``.
       Because the products are *multiplicative* compositions, the
       conversion from ``u_A * u_B`` to ``ref`` is multiplicative even
       when the individual units are affine — the product of two
       absolute quantities is always absolute.
       So we can safely compute a scale factor:
       ``scale[i][j][k] = uconvert_value(ref[i][k], A.unit[i][j] * B.unit[j][k], 1.0)``
    3. Build the rescaled sum as:
       ``C_val[i, k] = Σ_j  scale[i][j][k] * A_val[i, j] * B_val[j, k]``
       Done via ``C_val = (A_val * S_ij) @ B_val`` per output column, or
       equivalently with a loop + accumulate.
    """
    # Check contraction axis
    _check_contract(lhs.shape[-1], rhs.shape[-2])

    # 1) Compute output units: ref[i][k] = lhs.unit[i][0] * rhs.unit[0][k]
    out_unit = np.multiply(lhs.unit._units[:, 0:1], rhs.unit._units[0:1, :])

    # 2) Precompute all scale factors as a (N, K, M) constant array.
    #    scale[i, j, k] converts lhs.unit[i][j]*rhs.unit[j][k] → out_unit[i][k].
    #    See ``_factor`` for why a multiplicative factor is exact here.
    scale_3d = _scale_factors(
        out_unit[:, None, :],  # (N, 1, M)
        np.multiply(lhs.unit._units[:, :, None], rhs.unit._units[None, :, :]),
    )  # ꜛ (N, K, M)

    # 3) Vectorised contraction:
    #    C[..., i, k] = Σ_j  scale[i, j, k] * A[..., i, j] * B[..., j, k]
    accum = _contract("ijk", "...ij,...jk->...ik", scale_3d, lhs.value, rhs.value)

    # `out_unit` is a bare object array (kept so for the broadcast above).
    return QuantityMatrix._mk(value=accum, unit=UnitsMatrix._wrap(out_unit))


# ── dot_general dispatch ──────────────────────────────────────────────────

#: The contraction implementation for each pair of logical (``unit``) ranks.
_DOT_GENERAL_BY_RANK = {
    (1, 1): _dot_general_1d_1d,
    (1, 2): _dot_general_1d_2d,
    (2, 1): _dot_general_2d_1d,
    (2, 2): _dot_general_2d_2d,
}


@quax.register(lax.dot_general_p)
def dot_general_qm_qm(
    lhs: QuantityMatrix,
    rhs: QuantityMatrix,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> QuantityMatrix | u.Q:
    """Dot product / matrix multiply two `QuantityMatrix` objects.

    Delegates to specialized implementations based on the (logical)
    dimensionality of each operand:

    - 1D @ 1D → scalar (vector dot product)
    - 2D @ 1D → 1D (matrix-vector product)
    - 1D @ 2D → 1D (vector-matrix product)
    - 2D @ 2D → 2D (matrix-matrix multiply)

    Leading batch axes on the value arrays are broadcast over. The batch-aware
    entry points are the wrappers in `unxts.linalg` (``matmul``/``matvec``/
    ``vecmat``/``vecdot``); ``matmul`` alone cannot express batched
    matrix-vector products (see `unxts.linalg._src._products`).

    For the standard matmul contraction: contracting_dims = ((-1,), (-2,)).
    Leading *batch* axes on the value arrays are supported: ``jnp.matmul`` /
    ``jnp.dot`` emit them as leading batch dimensions, which the
    ``_dot_general_*`` helpers broadcast over via ``...``.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    1D @ 1D (dot product):

    >>> v1 = QuantityMatrix(jnp.array([1.0, 2.0]), unit=("m", "km"))
    >>> v2 = QuantityMatrix(jnp.array([3.0, 4.0]), unit=("s", "s"))
    >>> result = qnp.dot(v1, v2)
    >>> result.value
    Array(8003., dtype=float32)
    >>> result.unit
    Unit("m s")

    2D @ 2D (matrix multiply):

    >>> a = QuantityMatrix(
    ...     jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "km"), ("m", "km"))
    ... )
    >>> b = QuantityMatrix(
    ...     jnp.array([[1.0, 0.0], [0.0, 1.0]]), unit=(("s", "s"), ("s", "s"))
    ... )

    >>> c = qnp.matmul(a, b)
    >>> c.unit.to_string()
    '((m s, m s), (m s, m s))'

    >>> c.value
    Array([[1.e+00, 2.e+03],
           [3.e+00, 4.e+03]], dtype=float32)

    """
    # The `_dot_general_*` helpers ignore `dimension_numbers` and assume the
    # standard (optionally batched) matmul/matvec/vecmat/vecdot contraction:
    # lhs contracts its last axis; rhs its last axis for a vector or its
    # second-last for a matrix; batch dims are the *leading* axes on both
    # operands. Anything else (e.g. a general einsum/tensordot) would get
    # incorrect unit propagation, so reject it explicitly. This is a user-facing
    # precondition, so it raises rather than `assert` (which `-O` strips).
    (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
    rhs_contract_expected = rhs.value.ndim - (1 if rhs.unit.ndim == 1 else 2)
    is_standard = (
        len(lhs_c) == 1
        and len(rhs_c) == 1
        and lhs_c[0] == lhs.value.ndim - 1
        and rhs_c[0] == rhs_contract_expected
        and lhs_b == tuple(range(len(lhs_b)))
        and rhs_b == tuple(range(len(rhs_b)))
        and len(lhs_b) == len(rhs_b)
    )
    if not is_standard:
        msg = (
            "QuantityMatrix supports only the standard (optionally batched) "
            "matmul/matvec/vecmat/vecdot contraction — lhs contracts its last "
            "axis, rhs its last (vector) or second-last (matrix) axis, with "
            "batch dims leading. Got dimension_numbers="
            f"{dimension_numbers!r}."
        )
        raise NotImplementedError(msg)

    # Delegate on the pair of logical ranks. Both are 1 or 2 (a `UnitsMatrix` is
    # 1-D or 2-D), so every pair is in the table.
    return _DOT_GENERAL_BY_RANK[(lhs.ndim, rhs.ndim)](
        lhs,
        rhs,
        dimension_numbers=dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        **kw,
    )


def _wrap_operand(
    value: jax.Array, element_unit: Any, batch_axes: tuple[int, ...], /
) -> QuantityMatrix:
    """Wrap a plain value as a `QuantityMatrix` with a uniform per-element unit.

    The logical (vector vs matrix) rank is inferred from the number of *batch*
    axes in ``dimension_numbers`` — ``value.ndim - len(batch_axes)`` — so a
    batched vector ``(*batch, K)`` is correctly wrapped with a 1-D unit
    structure rather than being mistaken for a matrix by its raw ``ndim``.
    """
    logical_ndim = value.ndim - len(batch_axes)
    if logical_ndim not in (1, 2):
        # Only vector/matrix operands are supported; fail here with a clear
        # message rather than an IndexError on the shape slice below.
        msg = (
            "QuantityMatrix dot_general only supports vector (1-D) or matrix "
            f"(2-D) operands; got logical ndim {logical_ndim} for a value of "
            f"shape {value.shape} with {len(batch_axes)} batch axes."
        )
        raise NotImplementedError(msg)
    unit = UnitsMatrix.full(value.shape[-logical_ndim:], element_unit)
    return QuantityMatrix._mk(value=value, unit=unit)


@quax.register(lax.dot_general_p)
def dot_general_qm_arr(
    lhs: QuantityMatrix,
    rhs: jax.Array,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> "QuantityMatrix | u.Q":
    """Dot product of a :class:`QuantityMatrix` with a plain JAX array.

    The plain array is treated as dimensionless.  Delegates to
    :func:`dot_general_qm_qm` after wrapping ``rhs`` in a dimensionless
    :class:`QuantityMatrix`.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix, UnitsMatrix

    2D metric x 1D plain vector:

    >>> g = QuantityMatrix(
    ...     jnp.array([[2.0, 0.0], [0.0, 3.0]]),
    ...     unit=UnitsMatrix((("m2", "m2"), ("m2", "m2"))),
    ... )
    >>> v = jnp.array([1.0, 1.0])
    >>> w = qnp.matmul(g, v)
    >>> w.unit.to_string()
    '(m2, m2)'
    >>> w.value
    Array([2., 3.], dtype=float32)

    """
    rhs_qm = _wrap_operand(rhs, _DMLS, dimension_numbers[1][1])
    return dot_general_qm_qm(
        lhs,
        rhs_qm,
        dimension_numbers=dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        **kw,
    )


@quax.register(lax.dot_general_p)
def dot_general_qm_qty(
    lhs: QuantityMatrix,
    rhs: u.AbstractQuantity,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> "QuantityMatrix | u.Q":
    """Dot product of a :class:`QuantityMatrix` with a :class:`~unxt.AbstractQuantity`.

    The Quantity carries a single scalar unit that applies uniformly to all
    elements.  The ``rhs`` is wrapped as a uniform-unit
    :class:`QuantityMatrix` and delegated to :func:`dot_general_qm_qm`.

    Note that :class:`QuantityMatrix` is itself a subtype of
    :class:`~unxt.AbstractQuantity`, so :func:`dot_general_qm_qm` takes
    precedence when both sides are :class:`QuantityMatrix`.

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix, UnitsMatrix

    2D metric with units @ uniform-unit Quantity vector:

    >>> g = QuantityMatrix(
    ...     jnp.array([[2.0, 0.0], [0.0, 3.0]]),
    ...     unit=UnitsMatrix((("m2 / rad2", "m2 / rad2"), ("m2 / rad2", "m2 / rad2"))),
    ... )
    >>> v = u.Q(jnp.array([1.0, 1.0]), "rad")
    >>> w = qnp.matmul(g, v)
    >>> w.unit.to_string()
    '(m2 / rad, m2 / rad)'
    >>> w.value
    Array([2., 3.], dtype=float32)

    """
    rhs_unit = u.unit_of(rhs)
    rhs_val = cast("jax.Array", u.ustrip(AllowValue, rhs_unit, rhs))
    rhs_qm = _wrap_operand(rhs_val, rhs_unit, dimension_numbers[1][1])
    return dot_general_qm_qm(
        lhs,
        rhs_qm,
        dimension_numbers=dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        **kw,
    )


@quax.register(lax.dot_general_p)
def dot_general_qty_qm(
    lhs: u.AbstractQuantity,
    rhs: QuantityMatrix,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> "QuantityMatrix | u.Q":
    """Dot product of a :class:`~unxt.AbstractQuantity` with a :class:`QuantityMatrix`.

    The mirror of :func:`dot_general_qm_qty`. The ``lhs`` Quantity carries a
    single scalar unit that applies uniformly to all elements; it is wrapped as
    a uniform-unit :class:`QuantityMatrix` and delegated to
    :func:`dot_general_qm_qm`. Without this rule a plain Quantity on the left
    fell through to unxt's generic ``AbstractQuantity`` dot_general, which built
    a :class:`~unxt.Quantity` whose ``.unit`` was a
    :class:`~unxts.linalg.UnitsMatrix` -- a malformed object.

    (:class:`QuantityMatrix` is itself an :class:`~unxt.AbstractQuantity`
    subtype, so :func:`dot_general_qm_qm` still takes precedence when both sides
    are :class:`QuantityMatrix`.)

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix, UnitsMatrix

    Uniform-unit Quantity vector @ 2D metric with units:

    >>> v = u.Q(jnp.array([1.0, 1.0]), "rad")
    >>> g = QuantityMatrix(
    ...     jnp.array([[2.0, 0.0], [0.0, 3.0]]),
    ...     unit=UnitsMatrix((("m2 / rad2", "m2 / rad2"), ("m2 / rad2", "m2 / rad2"))),
    ... )
    >>> w = qnp.matmul(v, g)
    >>> isinstance(w, QuantityMatrix)
    True
    >>> w.value
    Array([2., 3.], dtype=float32)

    """
    lhs_unit = u.unit_of(lhs)
    lhs_val = cast("jax.Array", u.ustrip(AllowValue, lhs_unit, lhs))
    lhs_qm = _wrap_operand(lhs_val, lhs_unit, dimension_numbers[1][0])
    return dot_general_qm_qm(
        lhs_qm,
        rhs,
        dimension_numbers=dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        **kw,
    )


@quax.register(lax.dot_general_p)
def dot_general_arr_qm(
    lhs: jax.Array,
    rhs: QuantityMatrix,
    /,
    *,
    dimension_numbers: lax.DotDimensionNumbers,
    precision: Any = None,
    preferred_element_type: Any = None,
    **kw: Any,
) -> "QuantityMatrix | u.Q":
    """Dot product of a plain JAX array with a :class:`QuantityMatrix`.

    The plain array is treated as dimensionless.  Delegates to
    :func:`dot_general_qm_qm` after wrapping ``lhs`` in a dimensionless
    :class:`QuantityMatrix`.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix

    Dimensionless identity @ QuantityMatrix vector:

    >>> A = jnp.eye(2)
    >>> v = QuantityMatrix(jnp.array([2.0, 3.0]), unit=("m / s", "m / s"))
    >>> w = qnp.matmul(A, v)
    >>> w.unit.to_string()
    '(m / s, m / s)'
    >>> w.value
    Array([2., 3.], dtype=float32)

    """
    lhs_qm = _wrap_operand(lhs, _DMLS, dimension_numbers[1][0])
    return dot_general_qm_qm(
        lhs_qm,
        rhs,
        dimension_numbers=dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        **kw,
    )


# ── transpose ────────────────────────────────────────────────────────────


@quax.register(lax.transpose_p)
def transpose_qm(
    x: QuantityMatrix, /, *, permutation: tuple[int, ...]
) -> QuantityMatrix:
    """Transpose a ``QuantityMatrix``, swapping only the last two (matrix) axes.

    Leading batch dimensions must be preserved unchanged.  Only permutations
    that swap the last two axes while keeping all batch axes in place are
    supported, because the unit structure is purely 2-D and cannot represent
    arbitrary axis re-orderings.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix

    2-D (no batch):

    >>> a = QuantityMatrix(
    ...     jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "s"), ("kg", "rad"))
    ... )
    >>> aT = qnp.matrix_transpose(a)
    >>> aT.value
    Array([[1., 3.],
           [2., 4.]], dtype=float32)
    >>> aT.unit.to_string()
    '((m, kg), (s, rad))'

    Batched ``(B, N, M)`` — batch axis is preserved:

    >>> import jax
    >>> b = QuantityMatrix(jnp.ones((3, 2, 2)), unit=(("m", "s"), ("kg", "rad")))
    >>> bT = qnp.matrix_transpose(b)
    >>> bT.shape
    (3, 2, 2)

    """
    ndim_val = len(permutation)  # full ndim of the value array (includes batch dims)
    # An identity permutation is a no-op that preserves the unit structure — most
    # relevant for a 1-D vector, whose only permutation is (0,). JAX normally
    # elides such transposes before they bind ``transpose_p``, but handle them
    # directly so correctness does not depend on that elision.
    if tuple(permutation) == tuple(range(ndim_val)):
        return x
    if ndim_val < 2:
        msg = f"transpose_qm requires ndim >= 2, got ndim={ndim_val}"
        raise NotImplementedError(msg)
    # Validate: batch axes must be unchanged, last two must be swapped.
    expected = (*range(ndim_val - 2), ndim_val - 1, ndim_val - 2)
    if tuple(permutation) != expected:
        msg = (
            f"transpose_qm only supports matrix transpose of the last two axes "
            f"(expected permutation {expected}), got {tuple(permutation)}"
        )
        raise NotImplementedError(msg)
    transposed_value = lax.transpose(x.value, permutation)
    return QuantityMatrix._mk(value=transposed_value, unit=x.unit.T)


# ── gather ───────────────────────────────────────────────────────────────


def _jit_fallback_uniform_unit(
    units: UnitsMatrix, out_shape: tuple[int, ...]
) -> UnitsMatrix:
    """Return a ``UnitsMatrix`` of shape *out_shape* if all units are equal.

    Used as a JIT-mode fallback inside ``gather_qm`` when the concrete gather
    indices are not available.  Raises ``ValueError`` for heterogeneous inputs.
    """
    all_units = jtu.tree_leaves(units.to_tuple())
    first = all_units[0]
    if any(u_i != first for u_i in all_units[1:]):
        msg = (
            "QuantityMatrix gather (e.g. jnp.diag) under jit requires all units "
            "to be equal when indices cannot be concretized. "
            "Call eagerly (outside jit) for heterogeneous-unit QuantityMatrix."
        )
        raise ValueError(msg)
    return UnitsMatrix(np.full(out_shape, first, dtype=object))


@quax.register(lax.gather_p)
def gather_qm(
    x: QuantityMatrix,
    start_indices: jax.Array,
    /,
    *,
    dimension_numbers: lax.GatherDimensionNumbers,
    slice_sizes: tuple[int, ...],
    indices_are_sorted: bool = False,
    mode: Any = None,
    fill_value: Any = None,
    unique_indices: bool = False,
    **kwargs: Any,
) -> QuantityMatrix:
    """Handle element-selection gathers (e.g. ``jnp.diag``) for ``QuantityMatrix``.

    Supports only *element-selection* gathers where every input dimension is
    collapsed (``offset_dims == ()`` and all ``slice_sizes == 1``).  This
    covers ``jnp.diag``, ``jnp.diagonal``, and integer-array fancy indexing on
    ``QuantityMatrix`` objects.

    Unit extraction:

    ``QuantityMatrix.unit`` is declared ``static=True`` and is therefore always
    a concrete Python object, even inside ``jax.jit``.  The *indices*, however,
    are traced under JIT and cannot be read concretely.  Because JAX's
    ``jnp.diag`` uses ``platform_dependent`` internally, quax always traces
    both branches via ``make_jaxpr``, so the JIT fallback path is taken for
    unit resolution.  Consequently, all units in the input must be equal;
    heterogeneous-unit inputs raise ``ValueError``.

    >>> import jax.numpy as jnp
    >>> from unxts.linalg import QuantityMatrix

    Diagonal of a 3x3 dimensionless matrix:

    >>> A = QuantityMatrix(
    ...     jnp.diag(jnp.array([1.0, 4.0, 9.0])),
    ...     unit=(("", "", ""), ("", "", ""), ("", "", "")),
    ... )
    >>> d = A.diag()
    >>> d.unit.shape
    (3,)
    >>> d.unit.ndim
    1
    >>> d.value
    Array([1., 4., 9.], dtype=float32)

    ```{note}
    ``jnp.diag`` uses JAX's ``platform_dependent`` internally, which causes
    quax to trace both branches via ``make_jaxpr`` even in eager mode.  This
    means the JIT fallback path is always taken for the unit computation, so
    **heterogeneous-unit matrices are not supported** with ``qnp.diag``.
    All units in the input must be equal; otherwise a ``ValueError`` is raised.
    ```
    """
    result_value = lax.gather(
        x.value,
        start_indices,
        dimension_numbers,
        slice_sizes,
        indices_are_sorted=indices_are_sorted,
        mode=mode,
        fill_value=fill_value,
        unique_indices=unique_indices,
    )

    # Only element-selection gathers are supported: all input dimensions must
    # be collapsed and every slice_size must be 1.
    n_input_dims = x.value.ndim
    normalized_collapsed = {
        d % n_input_dims for d in dimension_numbers.collapsed_slice_dims
    }
    is_element_selection = (
        dimension_numbers.offset_dims == ()
        and normalized_collapsed == set(range(n_input_dims))
        and all(s == 1 for s in slice_sizes)
    )
    if not is_element_selection:
        msg = (
            "QuantityMatrix: only element-selection gathers (all input dims "
            "collapsed, all slice_sizes == 1) are supported. "
            f"Got offset_dims={dimension_numbers.offset_dims}, "
            f"collapsed_slice_dims={dimension_numbers.collapsed_slice_dims}, "
            f"slice_sizes={slice_sizes}."
        )
        raise NotImplementedError(msg)

    # Output index-batch shape. For an element-selection gather JAX packs the
    # indices as ``start_indices.shape == (*index_shape, index_vector_dim)``, so
    # the output (and its unit structure) has shape ``index_shape``. This holds
    # for 1-D index arrays (``index_shape`` 1-D, e.g. jnp.diag) *and* for
    # multi-dimensional advanced indexing (``index_shape`` 2-D+). The last axis
    # is the index vector, indexed via ``idx_np[..., k]``.
    out_shape = start_indices.shape[:-1]

    # A scalar-output gather (``index_shape == ()``) selects a single element,
    # which carries a single unit. ``UnitsMatrix`` only represents 1-D/2-D unit
    # structures, so return a plain scalar ``Quantity`` instead.
    if out_shape == ():
        if isinstance(start_indices, jax.core.Tracer):  # ty: ignore[possibly-missing-submodule]
            scalar_unit = _jit_fallback_uniform_unit(x.unit, (1,))._units[0]
        else:
            idx_np = np.asarray(start_indices)
            scalar_unit = (
                x.unit._units[idx_np[0]]
                if x.unit.ndim == 1
                else x.unit._units[idx_np[0], idx_np[1]]
            )
        return u.Q(result_value, scalar_unit)

    if isinstance(start_indices, jax.core.Tracer):  # ty: ignore[possibly-missing-submodule]
        # JIT path: indices are traced — fall back to uniform-unit check.
        out_unit = _jit_fallback_uniform_unit(x.unit, out_shape)
    else:
        # Eager path: indices are concrete — look up units directly.
        idx_np = np.asarray(start_indices)
        if x.unit.ndim == 1:
            out_unit = UnitsMatrix(x.unit._units[idx_np[..., 0]])
        else:  # x.unit.ndim == 2
            out_unit = UnitsMatrix(x.unit._units[idx_np[..., 0], idx_np[..., 1]])

    return QuantityMatrix._mk(value=result_value, unit=out_unit)


# ── reduce_sum ───────────────────────────────────────────────────────────


@quax.register(lax.reduce_sum_p)
def reduce_sum_p_qm(
    operand: QuantityMatrix, /, *, axes: Any, **kwargs: Any
) -> QuantityMatrix:
    """Handle ``lax.reduce_sum`` for ``QuantityMatrix``.

    ``jnp.diag`` on a square 2-D matrix uses ``platform_dependent`` which traces
    *both* the default (gather-based) and Mosaic implementation.  The Mosaic
    path computes ``reduce(mul(eye, A), axis=0)`` — JAX's JIT optimises
    ``lax.reduce(x, 0, lax.add, (0,))`` to the simpler ``reduce_sum_p``
    primitive.  This handler ensures the output carries the correct 1-D unit
    structure so that both branches produce the *same* pytree — required by
    ``platform_dependent`` / ``lax.switch``.

    Unit reduction rule:

    When reducing a 2-D ``QuantityMatrix`` along ``axes=(0,)`` (rows): the
    output unit for column *j* is taken from ``operand.unit[0, j]`` (the first
    row).  The other elements in each column are first *converted* to that
    reference unit before summing, so a column of unit-compatible-but-different
    units (e.g. ``m`` and ``km``) sums correctly rather than being silently
    relabelled.  Summing along a column of *incompatible* units raises (via
    ``uconvert_value``), as it must.

    Analogously for ``axes=(1,)`` (column reduction), the output unit for row
    *i* is ``operand.unit[i, 0]`` and each row is converted to it before
    summing.

    >>> import jax.numpy as jnp
    >>> from unxts.linalg import QuantityMatrix

    ``QuantityMatrix.diag()`` on a 3x3 uniform-unit matrix:

    >>> A = QuantityMatrix(
    ...     jnp.diag(jnp.array([1.0, 4.0, 9.0])),
    ...     unit=(("m", "m", "m"), ("m", "m", "m"), ("m", "m", "m")),
    ... )
    >>> d = A.diag()
    >>> d.unit.shape
    (3,)
    >>> d.unit.ndim
    1

    """
    # `axes` index the *value* array, which carries `n_batch` leading batch
    # axes that the unit structure does not. Map them to the logical axes.
    n_batch = operand.value.ndim - operand.unit.ndim
    axset = {a % operand.value.ndim for a in axes}
    logical_axes = frozenset(a - n_batch for a in axset if a >= n_batch)

    # Reducing only batch axes leaves the per-element unit structure unchanged.
    if not logical_axes:
        result_value = lax.reduce_sum_p.bind(operand.value, axes=axes, **kwargs)
        return QuantityMatrix._mk(value=result_value, unit=operand.unit)

    units = operand.unit._units
    if operand.unit.ndim == 2 and logical_axes == {0}:
        # Row reduction → unit = first row's units. Convert every row to that
        # reference row before summing so compatible-but-different units add up.
        out_unit = UnitsMatrix(units[0])
        target = np.broadcast_to(units[:1], units.shape)
        value = _convert_value(operand.value, operand.unit, UnitsMatrix(target))
    elif operand.unit.ndim == 2 and logical_axes == {1}:
        # Column reduction → unit = first column's units; convert each column.
        out_unit = UnitsMatrix(units[:, 0])
        target = np.broadcast_to(units[:, :1], units.shape)
        value = _convert_value(operand.value, operand.unit, UnitsMatrix(target))
    else:
        # Every logical axis → a `Quantity` in the unit of the first entry.
        ref = units.flat[0]
        target = UnitsMatrix.full(units.shape, ref)
        value = _convert_value(operand.value, operand.unit, target)
        return u.Q(lax.reduce_sum_p.bind(value, axes=axes, **kwargs), ref)

    result_value = lax.reduce_sum_p.bind(value, axes=axes, **kwargs)
    return QuantityMatrix._mk(value=result_value, unit=out_unit)


# ── rules that move, drop or mix entries ─────────────────────────────────
#
# `QuantityMatrix` inherits the rules for `AbstractQuantity`, which has one unit.
# Those keep ``x.unit`` as it is, so an entry that moves would get the unit of
# its new neighbour. The rules below take their place. Each one works if it
# leaves the logical axes alone (it acts on batch axes), or if all the units are
# equal, and refuses otherwise.


def _n_batch(x: QuantityMatrix, /) -> int:
    return x.value.ndim - x.unit.ndim


def _rewrap(name: str, x: QuantityMatrix, value: Array, /, *, in_place: bool) -> Any:
    """Give ``value``, computed from ``x``, its units.

    ``in_place`` says that the logical axes of ``x`` are still the last axes of
    ``value``, entry for entry.
    """
    if in_place:
        return QuantityMatrix._mk(value=value, unit=x.unit)
    unit = _uniform_unit(name, x)
    # Without batch axes every axis is logical, also after a reshape to 2-D.
    logical = 2 if _n_batch(x) == 0 else x.unit.ndim
    ndim = min(value.ndim, logical)
    if ndim == 0:
        return u.Q(value, unit)
    shape = value.shape[value.ndim - ndim :]
    return QuantityMatrix._mk(value=value, unit=UnitsMatrix.full(shape, unit))


def _uniform_unit(name: str, x: QuantityMatrix, /) -> u.AbstractUnit:
    """Return the one unit of ``x``, or refuse if it has several."""
    if x.unit._units.size == 0 or not x.unit.is_uniform:
        msg = (
            f"{name} would separate the entries of a QuantityMatrix from their "
            f"units {x.unit.to_string()}. Convert it to one unit first."
        )
        raise NotImplementedError(msg)
    return x.unit._units.flat[0]


def _register_unary(primitive: Any, in_place: Any, /) -> None:
    """Register a rule for a primitive with one operand and one result.

    ``in_place(x, params)`` says whether the logical axes stay as they are.
    """

    @quax.register(primitive)
    def rule(x: QuantityMatrix, /, **params: Any) -> Any:
        ok = in_place(x, params)
        if not ok:
            _uniform_unit(primitive.name, x)
        value = primitive.bind(x.value, **params)
        return _rewrap(primitive.name, x, value, in_place=ok)


def _is_batch(x: QuantityMatrix, axes: Any, /) -> bool:
    return all(operator.index(a) % x.value.ndim < _n_batch(x) for a in axes)


def _keeps_shape(x: QuantityMatrix, shape: Any, /) -> bool:
    return tuple(shape[len(shape) - x.unit.ndim :]) == x.unit.shape


def _broadcast_in_place(x: QuantityMatrix, params: dict[str, Any], /) -> bool:
    n, ndim = x.unit.ndim, len(params["shape"])
    dims = tuple(params["broadcast_dimensions"])[x.value.ndim - n :]
    return dims == tuple(range(ndim - n, ndim)) and _keeps_shape(x, params["shape"])


for _primitive in (lax.cummax_p, lax.cummin_p, lax.cumsum_p):
    _register_unary(_primitive, lambda x, kw: _is_batch(x, (kw["axis"],)))
for _primitive in (lax.reduce_max_p, lax.reduce_min_p):
    _register_unary(_primitive, lambda x, kw: _is_batch(x, kw["axes"]))
_register_unary(lax.squeeze_p, lambda x, kw: _is_batch(x, kw["dimensions"]))
_register_unary(lax.reshape_p, lambda x, kw: _keeps_shape(x, kw["new_sizes"]))
_register_unary(lax.broadcast_in_dim_p, _broadcast_in_place)
_register_unary(
    lax.fft_p,
    lambda x, kw: _is_batch(x, range(-len(kw["fft_lengths"]), 0)),
)


@quax.register(lax.argmax_p)
def argmax_qm(x: QuantityMatrix, /, *, axes: Any, **kw: Any) -> Array:
    """Index of the largest entry, among entries that share a unit."""
    if not _is_batch(x, axes):
        _uniform_unit("argmax", x)
    return lax.argmax_p.bind(x.value, axes=axes, **kw)


@quax.register(lax.argmin_p)
def argmin_qm(x: QuantityMatrix, /, *, axes: Any, **kw: Any) -> Array:
    """Index of the smallest entry, among entries that share a unit."""
    if not _is_batch(x, axes):
        _uniform_unit("argmin", x)
    return lax.argmin_p.bind(x.value, axes=axes, **kw)


@quax.register(lax.reduce_prod_p)
def reduce_prod_qm(x: QuantityMatrix, /, *, axes: Any, **kw: Any) -> Any:
    """Multiply entries, and their units with them.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix

    >>> qnp.prod(QuantityMatrix(jnp.array([2.0, 3.0]), unit=("m", "s")))
    Quantity(Array(6., dtype=float32), unit='m s')

    """
    n = _n_batch(x)
    axes = tuple(operator.index(a) % x.value.ndim for a in axes)
    repeats = math.prod(x.value.shape[a] for a in axes if a < n)
    units = np.multiply.reduce(x.unit._units, axis=tuple(a - n for a in axes if a >= n))
    value = lax.reduce_prod_p.bind(x.value, axes=axes, **kw)
    if not isinstance(units, np.ndarray):
        return u.Q(value, units**repeats)
    return QuantityMatrix._mk(value=value, unit=UnitsMatrix(units) ** repeats)


@quax.register(lax.rev_p)
def rev_qm(x: QuantityMatrix, /, *, dimensions: Any) -> QuantityMatrix:
    """Reverse the entries, and their units with them.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix

    >>> qnp.flip(QuantityMatrix(jnp.array([1.0, 2.0]), unit=("m", "km")))
    QuantityMatrix(Array([2., 1.], dtype=float32), unit='(km, m)')

    """
    logical = tuple(d - _n_batch(x) for d in dimensions if d >= _n_batch(x))
    return QuantityMatrix._mk(
        value=lax.rev(x.value, dimensions),
        unit=UnitsMatrix(np.flip(x.unit._units, logical)),
    )


@quax.register(lax.slice_p)
def slice_qm(
    x: QuantityMatrix, /, *, start_indices: Any, limit_indices: Any, strides: Any
) -> QuantityMatrix:
    """Slice the entries, and their units with them."""
    steps = strides or (1,) * len(start_indices)
    slices = tuple(map(slice, start_indices, limit_indices, steps))
    units = x.unit._units[slices[_n_batch(x) :]]
    value = lax.slice(x.value, start_indices, limit_indices, strides)
    return QuantityMatrix._mk(value=value, unit=UnitsMatrix(units))


@quax.register(lax.dynamic_slice_p)
def dynamic_slice_qm(
    x: QuantityMatrix,
    /,
    *indices: u.AbstractQuantity | ArrayLike,
    slice_sizes: Any,
    **kw: Any,
) -> QuantityMatrix:
    """Slice the batch axes, or any axis if the units are all equal."""
    in_place = _keeps_shape(x, slice_sizes)
    if not in_place:
        _uniform_unit("dynamic_slice", x)
    idx = [u.ustrip(AllowValue, "", i) for i in indices]
    value = lax.dynamic_slice_p.bind(x.value, *idx, slice_sizes=slice_sizes, **kw)
    return _rewrap("dynamic_slice", x, value, in_place=in_place)


@quax.register(lax.split_p)
def split_qm(x: QuantityMatrix, /, *, sizes: Any, axis: int) -> list[QuantityMatrix]:
    """Split the value, and the units with it.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix

    >>> v = QuantityMatrix(jnp.array([1.0, 2.0]), unit=("m", "s"))
    >>> [part.unit.to_string() for part in qnp.split(v, 2)]
    ['(m,)', '(s,)']

    """
    values = lax.split_p.bind(x.value, sizes=sizes, axis=axis)
    logical = axis - _n_batch(x)
    if logical < 0:
        units = [x.unit] * len(values)
    else:
        cuts = np.cumsum(sizes)[:-1]
        units = [UnitsMatrix(a) for a in np.split(x.unit._units, cuts, axis=logical)]
    return [
        QuantityMatrix._mk(value=v, unit=un)
        for v, un in zip(values, units, strict=True)
    ]


@quax.register(lax.concatenate_p)
def concatenate_qm(
    x: QuantityMatrix, /, *rest: QuantityMatrix, dimension: int
) -> QuantityMatrix:
    """Join along a batch axis (in the units of the first) or a logical one.

    >>> import jax.numpy as jnp
    >>> import quaxed.numpy as qnp
    >>> from unxts.linalg import QuantityMatrix

    >>> v = QuantityMatrix(jnp.array([1.0, 2.0]), unit=("m", "s"))
    >>> w = QuantityMatrix(jnp.array([3.0]), unit=("kg",))
    >>> qnp.concatenate([v, w])
    QuantityMatrix(Array([1., 2., 3.], dtype=float32), unit='(m, s, kg)')

    """
    xs = (x, *rest)
    logical = dimension - _n_batch(x)
    if any(q.unit.ndim != x.unit.ndim for q in xs):
        msg = "Cannot concatenate QuantityMatrix vectors with matrices."
        raise ValueError(msg)
    if logical >= 0:
        unit = UnitsMatrix(np.concatenate([q.unit._units for q in xs], axis=logical))
        values = [q.value for q in xs]
    else:
        unit = x.unit
        values = [_convert_value(q.value, q.unit, unit) for q in xs]
    return QuantityMatrix._mk(value=jnp.concatenate(values, axis=dimension), unit=unit)


# `stack_p` is new in JAX 0.10.1. Before that, `jnp.stack` used `concatenate_p`.
if jax.version.__version_info__ >= (0, 10, 1):  # pragma: no branch

    @quax.register(lax.stack_p)
    def stack_qm(
        x: QuantityMatrix, /, *rest: QuantityMatrix, axis: int
    ) -> QuantityMatrix:
        """Stack along a new batch axis, in the units of the first operand.

        >>> import jax.numpy as jnp
        >>> import quaxed.numpy as qnp
        >>> from unxts.linalg import QuantityMatrix

        >>> v = QuantityMatrix(jnp.array([1.0, 2.0]), unit=("m", "s"))
        >>> w = QuantityMatrix(jnp.array([3.0, 4.0]), unit=("km", "s"))
        >>> qnp.stack([v, w])
        QuantityMatrix(
            Array([[1.e+00, 2.e+00],
                   [3.e+03, 4.e+00]], dtype=float32), unit='(m, s)'
        )

        """
        if axis > _n_batch(x):
            msg = "A QuantityMatrix can only be stacked along a new batch axis."
            raise NotImplementedError(msg)
        values = [_convert_value(q.value, q.unit, x.unit) for q in (x, *rest)]
        return QuantityMatrix._mk(value=jnp.stack(values, axis=axis), unit=x.unit)


@quax.register(lax.pad_p)
def pad_qm_qty(
    x: QuantityMatrix, padding_value: u.AbstractQuantity, /, *, padding_config: Any
) -> QuantityMatrix:
    """Pad with a quantity, if the units are all equal."""
    unit = _uniform_unit("pad", x)
    out = quax.quaxify(lax.pad)(u.Q(x.value, unit), padding_value, padding_config)
    return _rewrap("pad", x, out.value, in_place=False)


@quax.register(lax.pad_p)
def pad_qm_arr(
    x: QuantityMatrix, padding_value: ArrayLike, /, *, padding_config: Any
) -> QuantityMatrix:
    """Pad with zeros, along batch axes or if the units are all equal."""
    in_place = not any(any(c) for c in padding_config[_n_batch(x) :])
    # Raw padding must be zero, which fits any unit. `Quantity` checks that.
    unit = _DMLS if in_place else _uniform_unit("pad", x)
    out = quax.quaxify(lax.pad)(u.Q(x.value, unit), padding_value, padding_config)
    return _rewrap("pad", x, out.value, in_place=in_place)


@quax.register(lax.sort_p)
def sort_qm(
    x: QuantityMatrix,
    /,
    *rest: u.AbstractQuantity | ArrayLike,
    dimension: int,
    **kw: Any,
) -> tuple[Any, ...]:
    """Sort along batch axes, or along any axis if the units are all equal."""
    operands = (x, *rest)
    in_place = [
        not isinstance(q, QuantityMatrix) or _is_batch(q, (dimension,))
        for q in operands
    ]
    for q, ok in zip(operands, in_place, strict=True):
        if not ok:
            _uniform_unit("sort", q)
    raw = [u.ustrip(q) if isinstance(q, u.AbstractQuantity) else q for q in operands]
    outs = lax.sort_p.bind(*raw, dimension=dimension, **kw)
    return tuple(
        # Sorting keeps the shape, so equal units need no change either.
        type(q)(out, q.unit) if isinstance(q, u.AbstractQuantity) else out
        for q, out in zip(operands, outs, strict=True)
    )


@quax.register(lax.top_k_p)
def top_k_qm(x: QuantityMatrix, /, **kw: Any) -> list[Any]:
    """Largest entries along the last axis, if the units are all equal."""
    _uniform_unit("top_k", x)
    values, indices = lax.top_k_p.bind(x.value, **kw)
    return [_rewrap("top_k", x, values, in_place=False), indices]


# Decompositions mix the entries. With one unit they are those of a `Quantity`.
def _register_decomposition(primitive: Any, /) -> None:
    @quax.register(primitive)
    def rule(x: QuantityMatrix, /, **params: Any) -> Any:
        q = u.Q(x.value, _uniform_unit(primitive.name, x))
        return quax.quaxify(primitive.bind)(q, **params)


for _primitive in (
    lax.linalg.eigh_p,
    lax.linalg.lu_p,
    lax.linalg.svd_p,
):
    _register_decomposition(_primitive)


@quax.register(lax.linalg.cholesky_p)
def cholesky_qm(x: QuantityMatrix, /, **params: Any) -> QuantityMatrix:
    """Cholesky factor, if the units are all equal."""
    _uniform_unit("cholesky", x)
    value = lax.linalg.cholesky_p.bind(x.value, **params)
    return QuantityMatrix._mk(value=value, unit=x.unit.sqrt())


@quax.register(lax.linalg.qr_p)
def qr_qm(x: QuantityMatrix, /, **params: Any) -> list[Any]:
    """QR decomposition, if the units are all equal. ``Q`` is dimensionless."""
    _uniform_unit("qr", x)
    q, r = lax.linalg.qr_p.bind(x.value, **params)
    return [u.Q(q, ""), _rewrap("qr", x, r, in_place=False)]
