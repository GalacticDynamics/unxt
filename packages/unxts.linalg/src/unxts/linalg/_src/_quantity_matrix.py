# pylint: disable=no-member, unsubscriptable-object
#    b/c it doesn't understand dataclass fields

"""QuantityMatrix class and unit-conversion helpers."""

from collections.abc import Callable
from functools import lru_cache, wraps
from typing import Any, ClassVar, NoReturn

import astropy.units as apyu
import equinox as eqx
import jax.core
import jax.numpy as jnp
import numpy as np
import plum
import quax
from jaxtyping import Array, Shaped

import unxt as u
from ._units_matrix import UnitsMatrix
from ._utils import _DMLS, CDict
from unxt.quantity import AllowValue


def _via_rules(func: Callable[..., Any], /) -> Callable[..., Any]:
    """Make a method that calls the quaxified ``func`` on the matrix."""
    quaxed = quax.quaxify(func)

    @wraps(func)
    def method(self: "QuantityMatrix", /, *args: Any, **kwargs: Any) -> Any:
        return quaxed(self, *args, **kwargs)

    return method


def _reshape(x: Array, /, *shape: Any, order: str = "C") -> Array:
    """`jax.numpy.reshape`, taking the shape like the method does."""
    return x.reshape(*shape, order=order)


class QuantityMatrix(u.AbstractQuantity):
    """Quantity container whose elements may each carry different units.

    `QuantityMatrix` stores one numeric array together with a static
    `UnitsMatrix` describing the unit of each logical element. The shape of the
    unit structure determines whether the object behaves as a heterogeneous
    vector or matrix.

    Only 1-D and 2-D logical structures are supported.

    Parameters
    ----------
    value : Array, shape ``(..., *shape)``
        Numeric payload. For 1D: ``(..., N)``. For 2D: ``(..., N, M)``.
        The value of element ``[i]`` (1D) or ``[i, j]`` (2D) is expressed
        in the corresponding unit.
    unit : UnitsMatrix
        Per-element units. For 1D: ``(u0, u1, ...)``.
        For 2D: ``((u00, u01, ...), (u10, u11, ...), ...)``.
        Must be a static (hashable) nested tuple structure whose shape
        matches the trailing dimensions of ``value``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    1D case (vector):

    >>> qv = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "s", "kg"))
    >>> qv.value
    Array([1., 2., 3.], dtype=float32)
    >>> qv.unit.shape
    (3,)

    >>> 2 * qv
    QuantityMatrix(Array([2., 4., 6.], dtype=float32), unit='(m, s, kg)')

    >>> qv2 = QuantityMatrix(jnp.array([0.1, 200.0, 300.0]), unit=("km", "ms", "g"))
    >>> qv + qv2
    QuantityMatrix(Array([101. ,   2.2,   3.3], dtype=float32), unit='(m, s, kg)')

    2D case (matrix):

    >>> qm = QuantityMatrix(jnp.ones((2, 2)), unit=(("m", "s"), ("kg", "rad")))
    >>> qm.value.shape
    (2, 2)
    >>> qm.unit.shape
    (2, 2)

    >>> 2 * qm
    QuantityMatrix(Array([[2., 2.],
                          [2., 2.]], dtype=float32), unit='((m, s), (kg, rad))')

    >>> qm2 = QuantityMatrix(
    ...     jnp.array([[0.1, 200.0], [300.0, 0.5]]), unit=(("km", "ms"), ("g", "deg"))
    ... )
    >>> qm + qm2
    QuantityMatrix(
        Array([[101.       ,   1.2      ],
               [  1.3      ,   1.0087266]], dtype=float32), unit='((m, s), (kg, rad))'
    )

    Indexing:

    >>> qv[0]
    Quantity(Array(1., dtype=float32), unit='m')
    >>> qm[0]
    QuantityMatrix(Array([1., 1.], dtype=float32), unit='(m, s)')
    >>> qm[1, 0]
    Quantity(Array(1., dtype=float32), unit='kg')

    """

    value: Shaped[Array, "..."] = eqx.field()
    unit: UnitsMatrix = eqx.field(static=True, converter=u.unit)  # ty: ignore[invalid-assignment]

    short_name: ClassVar[str] = "QM"

    def __check_init__(self) -> None:
        """Check the value's trailing shape matches the unit structure.

        The trailing ``unit.ndim`` axes of ``value`` are the logical (vector /
        matrix) axes and must equal ``unit.shape``; any further *leading* axes
        are batch dimensions.
        """
        un = self.unit.ndim
        if self.value.ndim < un:
            msg = (
                f"QuantityMatrix value has ndim={self.value.ndim}, fewer than the "
                f"{un}-D unit structure {self.unit.to_string()}."
            )
            raise ValueError(msg)
        logical = tuple(self.value.shape[-un:])
        if logical != self.unit.shape:
            msg = (
                f"QuantityMatrix value trailing shape {logical} does not match the "
                f"unit structure shape {self.unit.shape} "
                f"(value.shape={self.value.shape}, unit={self.unit.to_string()})."
            )
            raise ValueError(msg)

    @property
    def ndim(self) -> int:
        """Number of real dimensions (1 for vector, 2 for matrix)."""
        return self.unit.ndim

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape, including batch dimensions."""
        return self.value.shape

    @classmethod
    def from_cdict(
        cls, v: CDict, /, keys: tuple[str, ...] | None = None
    ) -> "QuantityMatrix":
        """Pack a component dictionary into a 1-D ``QuantityMatrix``.

        Each value in *v* is stripped to its numeric value and stacked into a
        single JAX array.  Values that carry units (``unxt.Quantity``) retain
        those units in the resulting ``UnitsMatrix``; plain arrays are treated
        as dimensionless.

        Examples
        --------
        >>> import unxt as u
        >>> from unxts.linalg import QuantityMatrix

        From a dictionary of quantities:

        >>> v = {"x": u.Q(1.0, "m"), "y": u.Q(2.0, "s"), "z": u.Q(3.0, "kg")}
        >>> qv = QuantityMatrix.from_cdict(v)
        >>> qv.unit.to_string()
        '(m, s, kg)'
        >>> qv.value
        Array([1., 2., 3.], dtype=float32, weak_type=True)

        Selecting and reordering a subset of keys:

        >>> qv2 = QuantityMatrix.from_cdict(v, keys=("z", "x"))
        >>> qv2.unit.to_string()
        '(kg, m)'
        >>> qv2.value
        Array([3., 1.], dtype=float32, weak_type=True)

        Dimensionless entries (bare arrays) are accepted:

        >>> import jax.numpy as jnp
        >>> v2 = {"a": jnp.array(4.0), "b": u.Q(5.0, "m")}
        >>> qv3 = QuantityMatrix.from_cdict(v2)
        >>> qv3.unit.to_string()
        '(, m)'

        """
        keys = tuple(v) if keys is None else keys
        vs = [v[k] for k in keys]
        # Each value must have a *scalar* unit (a plain Quantity or a
        # dimensionless array). A QuantityMatrix/UnitsMatrix value has a
        # UnitsMatrix unit, for which `unit_of`/`ustrip` have no scalar-unit
        # dispatch — reject it up front with a clear message rather than the
        # confusing downstream dispatch error.
        bad = [
            k
            for k, x in zip(keys, vs, strict=True)
            if isinstance(x, (QuantityMatrix, UnitsMatrix))
        ]
        if bad:
            msg = (
                f"from_cdict values must be scalar-unit quantities or plain "
                f"arrays; key(s) {bad} are QuantityMatrix/UnitsMatrix, which are "
                f"not supported."
            )
            raise TypeError(msg)
        us = [u.unit_of(x) or _DMLS for x in vs]
        svs = jnp.stack(
            [u.ustrip(AllowValue, unt, x) for x, unt in zip(vs, us, strict=True)]
        )
        return cls(svs, unit=UnitsMatrix(us))

    def __getitem__(self, index: Any, /) -> "u.Q | QuantityMatrix":  # ty: ignore[invalid-method-override]
        """Index into the QuantityMatrix to retrieve a specific element.

        Indexing a logical dimension returns a ``Quantity`` when the result is
        a scalar unit, or a ``QuantityMatrix`` when the result still has
        structure.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import unxt as u
        >>> from unxts.linalg import QuantityMatrix

        **1-D vector** — indexing a single element returns a ``Quantity``:

        >>> qv = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "s", "kg"))
        >>> qv[0]
        Quantity(Array(1., dtype=float32), unit='m')
        >>> qv[2]
        Quantity(Array(3., dtype=float32), unit='kg')

        **2-D matrix** — indexing a row returns a ``QuantityMatrix``:

        >>> qm = QuantityMatrix(
        ...     jnp.ones((2, 3)), unit=(("m", "s", "kg"), ("rad", "deg", "m"))
        ... )
        >>> qm[0]
        QuantityMatrix(Array([1., 1., 1.], dtype=float32), unit='(m, s, kg)')

        Indexing a specific element returns a ``Quantity``:

        >>> qm[1, 2]
        Quantity(Array(1., dtype=float32), unit='m')

        Leading **batch** axes are indexed on the value only — the unit
        structure is untouched:

        >>> qmb = QuantityMatrix(jnp.ones((3, 2, 2)), unit=(("m", "s"), ("kg", "rad")))
        >>> qmb[0].unit.to_string()
        '((m, s), (kg, rad))'

        """
        value_item = self.value[index]
        # `value` carries `n_batch` leading batch axes that `unit` does not, so
        # the leading portion of `index` addresses batch axes and must not be
        # applied to the unit; only the trailing entries index the logical axes.
        n_batch = self.value.ndim - self.unit.ndim
        idx = index if isinstance(index, tuple) else (index,)
        if any(i is Ellipsis or i is None for i in idx):
            msg = (
                "QuantityMatrix.__getitem__ does not support Ellipsis (...) or "
                "None (newaxis); index the batch and logical axes positionally."
            )
            raise NotImplementedError(msg)
        unit_item = self.unit[idx[n_batch:]]  # () -> whole unit (batch-only index)
        if isinstance(unit_item, UnitsMatrix):
            return QuantityMatrix._mk(value=value_item, unit=unit_item)
        return u.Q(value_item, unit_item)

    def __matmul__(self, other: Any) -> Any:
        """``@`` with NumPy semantics, dispatched on *logical* rank.

        When *other* is a `QuantityMatrix`, the product is chosen from the pair
        of logical (``unit``) ranks — not the value shapes, which also carry
        batch axes — so a *batched* matrix-vector product works (``matmul``
        cannot express one; see `unxts.linalg.matvec`). Leading batch axes are
        broadcast over.

        - 2-D @ 2-D → matrix-matrix (`~unxts.linalg.matmul`)
        - 2-D @ 1-D → matrix-vector (`~unxts.linalg.matvec`)
        - 1-D @ 2-D → vector-matrix (`~unxts.linalg.vecmat`)
        - 1-D @ 1-D → vector-vector, a scalar `~unxt.Quantity` (`~unxts.linalg.vecdot`)

        Non-`QuantityMatrix` operands fall back to the default handling.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import unxts.linalg as ul

        A batch of matrices applied to a batch of vectors — ``@`` just works:

        >>> A = ul.QuantityMatrix(
        ...     jnp.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]),
        ...     unit=(("m", "m"), ("m", "m")),
        ... )
        >>> v = ul.QuantityMatrix(jnp.ones((2, 2)), unit=("s", "s"))
        >>> (A @ v).value
        Array([[ 3.,  7.],
               [11., 15.]], dtype=float32)
        >>> (A @ v).unit.to_string()
        '(m s, m s)'

        """
        if isinstance(other, QuantityMatrix):
            # A `UnitsMatrix` is 1-D or 2-D by construction, so every rank pair
            # is in the table.
            return _PRODUCT_BY_RANK[(self.unit.ndim, other.unit.ndim)](self, other)
        return super().__matmul__(other)

    # ── Quax API ─────────────────────────────────────────────────────

    def aval(self) -> jax.core.ShapedArray:
        return jax.core.ShapedArray(self.value.shape, self.value.dtype)

    def materialise(self) -> NoReturn:
        msg = "Refusing to materialise `QuantityMatrix`."
        raise RuntimeError(msg)

    def diag(self) -> "QuantityMatrix":
        """Return a 1-D ``QuantityMatrix`` containing the diagonal of this matrix.

        Unlike ``qnp.diag``, this method operates directly on the static
        ``unit`` structure and the raw value array, so it works correctly under
        ``jax.jit`` and with heterogeneous-unit matrices.

        Only supported for 2-D ``QuantityMatrix`` objects.

        Returns
        -------
        QuantityMatrix
            1-D ``QuantityMatrix`` of length ``min(n_rows, n_cols)`` whose
            ``unit[i]`` is ``self.unit[i, i]`` and whose ``value[..., i]`` is
            ``self.value[..., i, i]``.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> from unxts.linalg import QuantityMatrix

        Uniform units:

        >>> A = QuantityMatrix(
        ...     jnp.diag(jnp.array([1.0, 4.0, 9.0])),
        ...     unit=(("m", "m", "m"), ("m", "m", "m"), ("m", "m", "m")),
        ... )
        >>> d = A.diag()
        >>> d.unit.shape
        (3,)
        >>> d.value
        Array([1., 4., 9.], dtype=float32)

        Heterogeneous units — works under jit:

        >>> B = QuantityMatrix(
        ...     jnp.diag(jnp.array([1.0, 2.0, 3.0])),
        ...     unit=(("m", "s", "kg"), ("m", "s", "kg"), ("m", "s", "kg")),
        ... )
        >>> db = B.diag()
        >>> db.unit.to_string()
        '(m, s, kg)'
        >>> db.value
        Array([1., 2., 3.], dtype=float32)

        """
        if self.ndim != 2:
            raise ValueError(
                f"QuantityMatrix.diag() requires a 2D matrix, got ndim={self.ndim}"
            )
        # `jnp.diagonal` extracts the main diagonal of the last two axes in a
        # single primitive (result diagonal is the trailing axis), avoiding an
        # n-op Python loop; units come from the static `UnitsMatrix`.
        diag_value = jnp.diagonal(self.value, axis1=-2, axis2=-1)
        return QuantityMatrix._mk(value=diag_value, unit=self.unit.diagonal())

    @property
    def T(self) -> "QuantityMatrix":
        """Transpose a 2-D ``QuantityMatrix`` (swap rows/columns and units).

        Returns a new ``QuantityMatrix`` whose value array and unit structure
        are both transposed.  Only 2-D matrices are supported.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import quaxed.numpy as qnp
        >>> from unxts.linalg import QuantityMatrix

        >>> a = QuantityMatrix(
        ...     jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "s"), ("kg", "rad"))
        ... )
        >>> aT = a.T
        >>> aT.value
        Array([[1., 3.],
               [2., 4.]], dtype=float32)
        >>> aT.unit.to_string()
        '((m, kg), (s, rad))'

        Also accessible via ``jax.numpy.matrix_transpose``:

        >>> aT2 = qnp.matrix_transpose(a)
        >>> aT2.value
        Array([[1., 3.],
               [2., 4.]], dtype=float32)
        >>> aT2.unit.to_string()
        '((m, kg), (s, rad))'

        """
        if self.ndim != 2:
            msg = f"QuantityMatrix.T requires a 2-D matrix, got ndim={self.ndim}"
            raise ValueError(msg)
        return QuantityMatrix._mk(
            value=jnp.swapaxes(self.value, -2, -1), unit=self.unit.T
        )

    mT = T  # noqa: N815

    # The inherited methods act on the value alone. These go through the
    # primitive rules instead, which keep the units with their entries.
    argmax = _via_rules(jnp.argmax)
    argmin = _via_rules(jnp.argmin)
    flatten = _via_rules(jnp.ravel)
    max = _via_rules(jnp.max)
    mean = _via_rules(jnp.mean)
    min = _via_rules(jnp.min)
    ravel = _via_rules(jnp.ravel)
    reshape = _via_rules(_reshape)
    squeeze = _via_rules(jnp.squeeze)


QM = QuantityMatrix
"""Short alias for `QuantityMatrix` (cf. ``Q`` for ``Quantity``)."""


#: ``@`` implementation per pair of logical (``unit``) ranks. ``quaxify`` wraps
#: at ~18us a call, so the wrappers are built once here rather than per ``@``.
#: Wrapping at import time is safe even though ``_register_primitives`` has not
#: run yet: ``quax.quaxify(f)`` only stores ``f`` on an ``eqx.Module`` and does
#: every registry lookup inside ``_QuaxTrace.process_primitive`` at *call* time,
#: so no wrap-time snapshot of the registrations exists to go stale.
_PRODUCT_BY_RANK = {
    (2, 2): quax.quaxify(jnp.matmul),
    (2, 1): quax.quaxify(jnp.matvec),
    (1, 2): quax.quaxify(jnp.vecmat),
    (1, 1): quax.quaxify(jnp.vecdot),
}


##############################################################################
# Unit-conversion helpers


@lru_cache(maxsize=4096)
def _factor(to_unit: Any, from_unit: Any, /) -> float:
    """Conversion factor ``from_unit -> to_unit``.

    Memoized: a contraction needs N*K*M factors but only a handful of distinct
    unit pairs, at ~19us a call. A bare multiplicative factor is exact here --
    affine units (degC, degF) would need the additive offset, but astropy
    rejects affine product conversions outright, guarded by
    ``TestAffineProductUnitsRejected``.
    """
    return u.uconvert_value(to_unit, from_unit, 1.0)


#: Broadcast per-element conversion factors ``from_units -> to_units``.
_scale_factors = np.vectorize(_factor, otypes=[float])


def _convert_value_vector(
    value: Shaped[Array, "*batch N"],
    from_units: tuple[u.AbstractUnit, ...],
    to_units: tuple[u.AbstractUnit, ...],
) -> Shaped[Array, "*batch N"]:
    """Convert every element of *value* from *from_units* to *to_units* (1D case).

    Each ``value[..., i]`` is converted individually via
    `u.uconvert_value` so that **all** conversion types are handled
    correctly.
    """
    n = len(to_units)
    return jnp.stack(
        [u.uconvert_value(to_units[i], from_units[i], value[..., i]) for i in range(n)],
        axis=-1,
    )


def _convert_value_matrix(
    value: Shaped[Array, "*batch N M"],
    from_units: tuple[tuple[u.AbstractUnit, ...], ...],
    to_units: tuple[tuple[u.AbstractUnit, ...], ...],
) -> Shaped[Array, "*batch N M"]:
    """Convert every element of *value* from *from_units* to *to_units* (2D case).

    Each ``value[..., i, j]`` is converted individually via
    `u.uconvert_value` so that **all** conversion types are handled
    correctly — including nonlinear ones like dB, mag, and dex (which
    are logarithmic, not affine).

    A matrix conversion is a stack of row conversions, so this defers to
    :func:`_convert_value_vector` per row rather than repeating its loop.
    """
    return jnp.stack(
        [
            _convert_value_vector(value[..., i, :], from_units[i], to_units[i])
            for i in range(len(to_units))
        ],
        axis=-2,
    )


@plum.conversion_method(type_from=QuantityMatrix, type_to=u.Q)
def QuantityMatrix_to_quantity(x: QuantityMatrix, /) -> u.Q:
    """Convert a ``QuantityMatrix`` to a regular ``Quantity``.

    Conversion is only valid when all elements of ``x`` share the same unit.  If
    units are heterogeneous, this conversion is ambiguous and raises
    ``ValueError``.

    >>> import plum
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    Uniform units convert to a plain quantity:

    >>> qmat = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "m", "m"))
    >>> plum.convert(qmat, u.Q)
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    Mixed units are rejected:

    >>> bad = QuantityMatrix(jnp.array([1.0, 2.0]), unit=("m", "s"))
    >>> plum.convert(bad, u.Q)
    Traceback (most recent call last):
    ...
    ValueError: Cannot convert QuantityMatrix to Quantity unless all units are
    identical.

    """
    units = x.unit._units.ravel()

    # An empty `UnitsMatrix` is constructible (see `UnitsMatrix.__pow__`), and
    # `is_uniform` is vacuously true for it, so this must come first.
    if units.size == 0:
        msg = "Cannot convert QuantityMatrix with no unit entries."
        raise ValueError(msg)

    if not x.unit.is_uniform:
        msg = (
            "Cannot convert QuantityMatrix to Quantity unless all units are identical."
        )
        raise ValueError(msg)

    return u.Q(x.value, units[0])


def _convert_value(
    value: Array,
    from_units: UnitsMatrix,
    to_units: UnitsMatrix,
) -> Array:
    """Convert value with heterogeneous units (works for both 1D and 2D)."""
    if from_units == to_units:
        return value
    if from_units.shape != to_units.shape:
        msg = (
            f"Cannot convert units {from_units.to_string()} to "
            f"{to_units.to_string()}: their shapes differ."
        )
        raise ValueError(msg)
    # Ordinary units differ by a factor, so one multiplication converts them all.
    # Logarithmic ones (mag, dB, dex) do not, and are converted one by one.
    pairs = (*from_units._units.flat, *to_units._units.flat)
    if all(isinstance(x, apyu.UnitBase) for x in pairs):
        factors = _scale_factors(to_units._units, from_units._units)
        if np.all(factors == 1):
            return value
        return value * jnp.asarray(factors, dtype=jnp.result_type(value, 1.0))
    from_tup = from_units.to_tuple()
    to_tup = to_units.to_tuple()
    # A `UnitsMatrix` is 1-D or 2-D by construction.
    if from_units.ndim == 1:
        return _convert_value_vector(value, from_tup, to_tup)
    return _convert_value_matrix(value, from_tup, to_tup)


@plum.dispatch
def uconvert(to_units: UnitsMatrix, x: QuantityMatrix, /) -> QuantityMatrix:
    """Convert a ``QuantityMatrix`` to different (but compatible) units.

    Unlike the generic astropy ``StructuredUnit.to()`` path, this dispatch uses
    ``_convert_value`` directly so that the regular 2D JAX array in ``x.value``
    is converted element-by-element without requiring a numpy structured array.

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    >>> x = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    >>> q = QuantityMatrix(x, (("m", "rad"), ("m", "rad")))
    >>> target = u.unit((("km", "deg"), ("km", "deg")))
    >>> q.uconvert(target).unit.to_string()
    '((km, deg), (km, deg))'

    """
    if x.unit == to_units:
        return x
    value = _convert_value(x.value, x.unit, to_units)
    return QuantityMatrix._mk(value=value, unit=to_units)


@plum.dispatch
def uconvert(to_units: u.AbstractUnit, x: QuantityMatrix, /) -> QuantityMatrix:
    """Convert every element of a ``QuantityMatrix`` to one shared unit.

    The matrix need not be homogeneous -- conversion is elementwise, so any
    entry convertible to ``to_units`` is fine, and one that is not raises
    `UnitConversionError`.

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    >>> q = QuantityMatrix(jnp.full((2, 2), 1000.0), (("m", "m"), ("m", "m")))
    >>> u.uconvert("km", q).unit.to_string()
    '((km, km), (km, km))'
    >>> bool(jnp.allclose(u.uconvert("km", q).value, jnp.ones((2, 2))))
    True

    """
    return uconvert(UnitsMatrix.full(x.unit.shape, to_units), x)


@plum.dispatch
def uconvert(to_units: str, x: QuantityMatrix, /) -> QuantityMatrix:
    """Take the string spelling of the unit, as the dispatch above does.

    Separate from the `u.AbstractUnit` dispatch rather than a union with it: a
    union is ambiguous against the generic ``uconvert(str, AbstractQuantity)``.

    """
    return uconvert(UnitsMatrix.full(x.unit.shape, to_units), x)


@plum.dispatch
def unit_of(x: QuantityMatrix, /) -> UnitsMatrix:
    """Return the `UnitsMatrix` of a ``QuantityMatrix``.

    Without this, resolution reaches the generic `AbstractQuantity` rule, which
    coerces its result to an astropy `Unit` -- and a matrix of units is not one.

    No doctest here: under a combined ``pytest`` session plum's return
    conversion raises ``Cannot convert UnitsMatrix to UnitsMatrix`` (#881),
    though the call works everywhere else. Covered by a test instead.
    """
    return x.unit


@plum.dispatch
def ustrip(units: UnitsMatrix, x: QuantityMatrix, /) -> Array:
    """Convert a ``QuantityMatrix`` to ``units`` and drop them.

    The companion to `uconvert` above, and the reason it is needed: with no
    dispatch here, resolution falls through to the generic `AbstractQuantity`
    rule, which does ``x.unit.to(...)``. A `UnitsMatrix` has no ``.to`` -- it is
    a matrix of units, not one unit -- so the call fails with an `AttributeError`
    pointing into the astropy interop rather than at the real cause.

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix, UnitsMatrix

    >>> q = QuantityMatrix(
    ...     jnp.array([[1.0, 2.0], [3.0, 4.0]]), (("m", "m"), ("m", "m"))
    ... )
    >>> got = u.ustrip(UnitsMatrix.full((2, 2), "km"), q)
    >>> bool(jnp.allclose(got, jnp.array([[0.001, 0.002], [0.003, 0.004]])))
    True

    """
    return uconvert(units, x).value


@plum.dispatch
def ustrip(units: u.AbstractUnit, x: QuantityMatrix, /) -> Array:
    """Strip a ``QuantityMatrix`` to one unit shared by every element.

    Saves building a `UnitsMatrix` of identical entries by hand; most often
    ``""`` for a dimensionless matrix. The matrix need not be *homogeneous* --
    conversion is elementwise, so any entry convertible to ``units`` is fine,
    and one that is not raises `UnitConversionError`.

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxts.linalg import QuantityMatrix

    >>> q = QuantityMatrix(jnp.eye(2), (("", ""), ("", "")))
    >>> bool(jnp.allclose(u.ustrip("", q), jnp.eye(2)))
    True

    Mixed entries are fine when each is convertible to the target:

    >>> mixed = QuantityMatrix(
    ...     jnp.array([[1000.0, 1.0], [1000.0, 1.0]]), (("m", "km"), ("m", "km"))
    ... )
    >>> bool(jnp.allclose(u.ustrip("km", mixed), jnp.ones((2, 2))))
    True

    >>> bool(jnp.allclose(u.ustrip(u.unit("km"), mixed), jnp.ones((2, 2))))
    True

    """
    return ustrip(UnitsMatrix.full(x.unit.shape, units), x)


@plum.dispatch
def ustrip(units: str, x: QuantityMatrix, /) -> Array:
    """Take the string spelling; see the dispatch above for why they are separate."""
    return ustrip(UnitsMatrix.full(x.unit.shape, units), x)


@plum.dispatch
def ustrip(
    flag: type[AllowValue],
    units: UnitsMatrix | u.AbstractUnit | str,
    x: QuantityMatrix,
    /,
) -> Array:
    """`AllowValue` form of both spellings, for code that also handles arrays.

    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxt.quantity import AllowValue
    >>> from unxts.linalg import QuantityMatrix, UnitsMatrix

    >>> q = QuantityMatrix(jnp.full((2, 2), 1000.0), (("m", "m"), ("m", "m")))
    >>> bool(jnp.allclose(u.ustrip(AllowValue, "km", q), jnp.ones((2, 2))))
    True
    >>> target = UnitsMatrix.full((2, 2), "km")
    >>> bool(jnp.allclose(u.ustrip(AllowValue, target, q), jnp.ones((2, 2))))
    True

    """
    del flag
    return ustrip(units, x)
