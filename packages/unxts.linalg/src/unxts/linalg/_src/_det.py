"""Custom ``det_p`` JAX primitive with full JAX transform support.

JAX has no built-in ``det`` primitive.  ``jnp.linalg.det`` decomposes into
arithmetic (2x2 / 3x3) or ``lu_p`` + log/exp (larger matrices).  We define
``det_p`` here so that Quax can intercept determinant calls on ``QuantityMatrix``
objects.

Supported transforms:
  - JIT via MLIR lowering that delegates to ``jnp.linalg.det``
  - Forward-mode autodiff (JVP): d(det A)(dA) = det(A) · tr(A⁻¹ dA)
  - Reverse-mode autodiff (VJP): derived automatically from JVP via
    transposition — no explicit transpose rule needed because the JVP tangent
    only uses existing primitives (linalg.solve, trace, mul) that already
    carry transpose rules.
  - Batching (vmap): move the batch axis to the front and call det_p; the MLIR
    lowering handles any (*batch, n, n) shape natively.
"""

import functools as ft
import operator

import astropy.units as apyu
import equinox as eqx
import jax.core
import jax.numpy as jnp
import numpy as np
import quax
from jax import lax
from jax.extend import core as jexc
from jax.interpreters import ad as jax_ad, batching as jax_batching, mlir as jax_mlir
from jaxtyping import Array

import unxt as u
from ._quantity_matrix import QuantityMatrix, _scale_factors

det_p = jexc.Primitive("det")
det_p.multiple_results = False


def to_inexact_dtype(dtype: jnp.dtype) -> jnp.dtype:
    return (
        dtype
        if jnp.issubdtype(dtype, jnp.inexact)
        else jnp.result_type(dtype, jnp.float32)
    )


def det(x: Array, /) -> Array:
    """Compute the determinant of a square matrix via the ``det_p`` primitive.

    Delegates to ``det_p``, a custom JAX primitive that supports JIT,
    forward and reverse differentiation, and batching (vmap).

    For plain arrays the result is a bare :class:`~jaxtyping.Array`.
    For :class:`~unxts.linalg.QuantityMatrix` inputs the Quax
    dispatch intercepts the call (see ``_det_p_QuantityMatrix``) and
    returns a :class:`~unxt.AbstractQuantity`.

    Parameters
    ----------
    x : Array, shape ``(*batch, n, n)``
        Square matrix or batch of square matrices.

    Returns
    -------
    Array, shape ``(*batch,)``
        Determinant of each matrix.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from unxts.linalg import det

    Plain 2x2 diagonal matrix:

    >>> det(jnp.array([[2.0, 0.0], [0.0, 3.0]]))
    Array(6., dtype=float32)

    Under JIT:

    >>> import jax
    >>> jax.jit(det)(jnp.array([[2.0, 0.0], [0.0, 3.0]]))
    Array(6., dtype=float32)

    Gradient (via reverse-mode autodiff):

    >>> jax.grad(det)(jnp.array([[2.0, 0.0], [0.0, 3.0]]))
    Array([[3., 0.],
           [0., 2.]], dtype=float32)

    Batched (vmap):

    >>> A = jnp.stack(
    ...     [jnp.diag(jnp.array([2.0, 3.0])), jnp.diag(jnp.array([4.0, 5.0]))]
    ... )
    >>> jax.vmap(det)(A)
    Array([ 6., 20.], dtype=float32)

    """
    return det_p.bind(x)


# ── 1. Primal evaluation rule (eager / concrete values) ──────────────────


def _det_impl(x: Array, /) -> Array:
    return jnp.linalg.det(x)


det_p.def_impl(_det_impl)


# ── 2. Abstract evaluation rule (shape / dtype inference for JIT) ────────


def _det_abstract_eval(x: jax.core.ShapedArray, /) -> jax.core.ShapedArray:
    if x.ndim < 2:
        raise ValueError(f"det_p requires at least 2-D input, got ndim={x.ndim}")
    if x.shape[-1] != x.shape[-2]:
        raise ValueError(
            f"det_p requires a square matrix "
            f"(shape[-2] == shape[-1]), got shape={x.shape}"
        )
    # (*batch, n, n) → (*batch,)
    # jnp.linalg.det always returns a floating-point result (like numpy),
    # so promote integer dtypes to their inexact equivalent.
    out_dtype = to_inexact_dtype(x.dtype)
    return x.update(shape=x.shape[:-2], dtype=out_dtype)


det_p.def_abstract_eval(_det_abstract_eval)


# ── 3. MLIR / XLA lowering (JIT compilation) ─────────────────────────────

jax_mlir.register_lowering(
    det_p,
    jax_mlir.lower_fun(_det_impl, multiple_results=False),
)


# ── 4. Forward-mode differentiation (JVP) ────────────────────────────────
#
# Jacobi's formula: d(det A)(dA) = det(A) · tr(A⁻¹ dA)
#
# We use `jnp.linalg.solve(A, dA)` to compute A⁻¹ dA without explicitly
# forming the inverse — more numerically stable.  The tangent uses only
# existing JAX primitives (solve, trace, scalar mul), so JAX derives the
# reverse-mode (VJP) rule automatically via transposition; no explicit
# `ad.primitive_transposes` registration is needed.


def _det_jvp(primals: tuple, tangents: tuple) -> tuple:
    (x,) = primals
    (dx,) = tangents
    primal_out = det_p.bind(x)
    if type(dx) is jax_ad.Zero:  # pylint: disable=unidiomatic-typecheck  # exact sentinel
        tangent_out = lax.full_like(primal_out, 0.0)
    else:
        # tr(A⁻¹ dA) via solve — avoids explicit matrix inversion.
        # Trace the two *matrix* axes (last two), not the default (0, 1),
        # so batched operands (*batch, n, n) differentiate correctly.
        tangent_out = primal_out * jnp.trace(
            jnp.linalg.solve(x, dx), axis1=-2, axis2=-1
        )
    return primal_out, tangent_out


jax_ad.primitive_jvps[det_p] = _det_jvp


# ── 5. Batching rule (vmap) ───────────────────────────────────────────────
#
# `jnp.linalg.det` (used in the MLIR lowering) already operates correctly
# on batched (*batch, n, n) arrays.  The batching rule moves the vmap batch
# axis to the front (just before the matrix dims) and calls det_p; the
# result carries the batch axis at position 0.


def _det_batch(args: tuple, batch_axes: tuple) -> tuple:
    (x,) = args
    (ax,) = batch_axes
    x = jnp.moveaxis(x, ax, 0)
    return det_p.bind(x), 0


jax_batching.primitive_batchers[det_p] = _det_batch


# ── 6. Quax dispatch for QuantityMatrix ──────────────────────────────────


@quax.register(det_p)
def _det_p_QuantityMatrix(x: QuantityMatrix, /) -> "u.AbstractQuantity":
    """Compute the determinant of a 2-D :class:`~unxts.linalg.QuantityMatrix`.

    The unit is the product of the main-diagonal units.

    A determinant sums products that take one entry from each row and column, so
    it has a unit only if entry ``[i, j]`` has a unit ``row[i] * col[j]``. The
    entries are first converted to such units. Units that do not have that form
    are accepted for a diagonal matrix, where only one product is not zero. Any
    other matrix raises an error.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import quax
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix
    >>> from unxts.linalg import det

    >>> A = QuantityMatrix(
    ...     jnp.array([[2.0, 0.0], [0.0, 3.0]]),
    ...     unit=(("m2", "m2"), ("m2", "m2")),
    ... )
    >>> quax.quaxify(det)(A)
    Quantity(Array(6., dtype=float32), unit='m4')

    Entries are converted, so mixing ``m`` and ``km`` is fine:

    >>> B = QuantityMatrix(
    ...     jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "m"), ("m", "km"))
    ... )
    >>> quax.quaxify(det)(B).uconvert("m2")
    Quantity(Array(3994., dtype=float32), unit='m2')

    """
    if x.ndim != 2:
        raise ValueError(
            f"det_p QuantityMatrix dispatch requires a 2-D unit structure, got ndim={x.ndim}"
        )
    units = x.unit._units
    det_unit = ft.reduce(operator.mul, units.diagonal())
    if x.unit.is_uniform:
        return u.Q(det_p.bind(x.value), det_unit)

    # The units ``row[i] * col[j]``, taking the first column and row as they are.
    target = np.multiply(units[:, :1], units[:1, :] / units[:1, :1])
    try:
        factors = _scale_factors(target, units)
    except apyu.UnitConversionError:
        off_diagonal = ~np.eye(len(units), dtype=bool)
        value = eqx.error_if(
            x.value,
            jnp.any(jnp.where(off_diagonal, x.value, 0) != 0),
            f"det of a QuantityMatrix with units {x.unit.to_string()} is only "
            "defined if the matrix is diagonal, because the products of its "
            "entries have different dimensions.",
        )
        return u.Q(det_p.bind(value), det_unit)

    dtype = jnp.result_type(x.value, 1.0)
    det_val = det_p.bind(x.value * jnp.asarray(factors, dtype=dtype))
    # From the product of the target's diagonal to that of the matrix's own.
    scale = float(np.prod(np.diagonal(factors)))
    return u.Q(det_val / jnp.asarray(scale, dtype=dtype), det_unit)
