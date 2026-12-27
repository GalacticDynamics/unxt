"""Utilities.

Copyright (c) 2023 Galactic Dynamics. All rights reserved.
"""

__all__: tuple[str, ...] = ()

from typing import Protocol, runtime_checkable

import jax
import numpy as np
from jax import dtypes, lax
from jax.extend import core as jex_core
from jax.numpy import dtype as DType  # noqa: N812
from jaxtyping import ArrayLike

import quaxed.lax as qlax


@runtime_checkable
class HasDType(Protocol):
    """Protocol for objects that have a dtype attribute."""

    @property
    def dtype(self) -> DType:
        """The dtype of the object."""


def promote_dtypes[HasDTypeT: HasDType](*arrays: HasDTypeT) -> tuple[HasDTypeT, ...]:
    """Promotes all input arrays to a common dtype.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u

    >>> x1 = jnp.array([1, 2, 3], dtype=jnp.int32)
    >>> x2 = jnp.array([4, 5, 6], dtype=jnp.float32)

    >>> x1, x2 = promote_dtypes(x1, x2)
    >>> x1.dtype, x2.dtype
    (dtype('float32'), dtype('float32'))

    >>> q1 = u.Q.from_([1, 2, 3], "m", dtype=int)
    >>> q2 = u.Q([4.0, 5, 6], unit="km")
    >>> q1, q2 = promote_dtypes(q1, q2)
    >>> q1.dtype, q2.dtype
    (dtype('float32'), dtype('float32'))

    """
    common_dtype = dtypes.result_type(*arrays)
    # TODO: check if this copies.
    return tuple(qlax.convert_element_type(arr, common_dtype) for arr in arrays)  # type: ignore[arg-type,misc]


def promote_dtypes_if_needed[HasDTypeT: HasDType](
    original_dtypes: tuple[DType, ...], /, *args: HasDTypeT
) -> tuple[HasDTypeT, ...]:
    """Promotes dtypes of args if they differ from original_dtypes.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxt._src.utils import promote_dtypes_if_needed
    >>> x1 = jnp.array([1, 2, 3], dtype=jnp.int32)
    >>> x2 = jnp.array([4, 5, 6], dtype=jnp.float32)
    >>> original_dtypes = (x1.dtype, x1.dtype)
    >>> x1_new, x2_new = promote_dtypes_if_needed(original_dtypes, x1, x2)
    >>> x1_new.dtype, x2_new.dtype
    (dtype('float32'), dtype('float32'))

    """
    # Compare equality of all `original_dtypes` and all `args` dtypes.
    all_orig_dtypes_eq = all(dt == original_dtypes[0] for dt in original_dtypes)
    all_new_dtypes_eq = all(arg.dtype == args[0].dtype for arg in args)
    if all_orig_dtypes_eq and not all_new_dtypes_eq:
        return promote_dtypes(*args)

    return args


def known_value(x: ArrayLike, /) -> np.ndarray | None:
    """Return the value of ``x``, or `None` if it is known only at run time.

    Under `jax.jit` JAX traces even a constant, such as the 0 in ``q > 0``. The
    tracer still refers to the constant, so no run-time check, which
    `jax.export` could not export, is needed to look at its value.

    If this version of JAX stores its constants in another way, the value counts
    as not known.

    >>> import jax
    >>> known_value(2.0)
    array(2.)

    >>> seen = []
    >>> def func(x):
    ...     seen.extend([known_value(x), known_value(jax.numpy.zeros(2))])
    >>> _ = jax.jit(func)(1.0)
    >>> seen
    [None, array([0., 0.], dtype=float32)]

    """
    if not isinstance(x, jax.core.Tracer):
        return np.asarray(x)
    if isinstance(val := getattr(x, "val", None), jex_core.Literal):
        return np.asarray(val.val, dtype=x.dtype)
    # a constant that was given the shape or dtype of the other operand
    parent = getattr(x, "parent", None)
    if getattr(parent, "primitive", None) in (
        lax.broadcast_in_dim_p,
        lax.convert_element_type_p,
    ):
        source = known_value(parent.in_tracers[0])
        if source is not None and source.ndim == 0:
            return np.full(x.shape, source, dtype=x.dtype)
    return None
