"""`AbstractQuantity` base class."""

# pylint: disable=import-error, no-member, unsubscriptable-object
#    b/c it doesn't understand dataclass fields
# pylint: disable=import-outside-toplevel
#    `_astropy_quantity_types` lazily imports `unxt._interop.OptDeps` and
#    `astropy.units.Quantity`; importing `_interop` at module scope would cycle
#    back through the interop registration into this package.
#    `is_equivalent` imports `equivalent` from `register_compare` lazily to avoid
#    an import cycle (register_compare imports this module)

__all__ = ("AbstractQuantity", "is_any_quantity")

import contextlib
import functools as ft
from collections.abc import Callable, Mapping
from fractions import Fraction
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Literal,
    NoReturn,
    TypeAlias,
    TypeGuard,
    override,
)

import equinox as eqx
import jax.core
import numpy as np
import quax_blocks
import unxts.api as uapi
import wadler_lindig as wl
import wadler_lindig_parts as wlp
from jax._src.numpy.array_methods import _IndexUpdateHelper, _IndexUpdateRef
from jaxtyping import Array, ArrayLike, Bool, ScalarLike, Shaped
from plum import add_promotion_rule, convert, dispatch, type_nonparametric
from quax import ArrayValue

import quaxed.numpy as jnp
from dataclassish import field_items

from .mixins import AstropyQuantityCompatMixin, IPythonReprMixin, NumPyCompatMixin
from .value import StaticValue, custom_pdoc_no_kind, custom_pdoc_noarray
from unxt._src import fmt  # noqa: F401  # registers ``abbrev`` and the aliases
from unxt._src.utils import known_value
from unxt.config import config
from unxt.units import AbstractUnit

if TYPE_CHECKING:
    from typing import Self


ArrayLikeSequence: TypeAlias = list[ScalarLike] | tuple[ScalarLike, ...]


@ft.cache
def _astropy_quantity_types() -> tuple[type, ...]:
    """Return the astropy ``Quantity`` types to coerce, else ``()``.

    Astropy is an optional backend, gated through the ``OptDeps`` mechanism.
    The lookup is done lazily and cached (``functools.cache``): importing
    ``unxt._interop`` (where ``OptDeps`` lives) at module scope would cycle back
    through the interop registration into this package.
    """
    from unxt._interop import OptDeps  # noqa: PLC0415  # avoids an import cycle

    if OptDeps.ASTROPY.installed:
        from astropy.units import Quantity  # noqa: PLC0415

        return (Quantity,)
    return ()


def _coerce_foreign_quantity(other: Any) -> Any:
    """Convert an `astropy.units.Quantity` operand to an `unxt` quantity.

    Any other operand is returned unchanged. Used by the arithmetic dunders so
    that a foreign astropy quantity combines by its unit instead of being
    stripped to a bare array by `quax`.
    """
    if isinstance(other, _astropy_quantity_types()):
        # A conversion to the abstract base is registered in the astropy interop
        # (loaded whenever astropy is present), returning a concrete Quantity --
        # so we needn't import the concrete class here.
        return convert(other, AbstractQuantity)
    return other


#: ``short_arrays`` back to the ``value`` axis, for reading `unxt.config`.
#:
#: The config traits are public, documented API and keep their own spelling;
#: this is the one place the two vocabularies are reconciled, so ``repr`` and
#: ``str`` can be defined as specs without renaming anything users configure.
#: Derived by inversion rather than written out, so the two cannot drift.
VALUE_FROM_SHORT_ARRAYS: Final[dict[Any, str]] = {
    v: k for k, v in wlp.SHORT_ARRAYS.items()
}


def _render_configured(obj: Any, cfg: Any, /) -> str:
    """Render ``obj`` in call layout, with the components ``cfg`` supplies.

    ``repr`` and ``str`` are the same rendering as ``__format__``, reached with
    a different `wadler_lindig_parts.Spec` -- so there is one renderer, not three. What
    varies is only where the components come from: a format spec parses them
    out of a string, while ``repr``/``str`` read them from `unxt.config`.

    The config traits keep their own spelling (``short_arrays``,
    ``use_short_name``); `VALUE_FROM_SHORT_ARRAYS` above is the single place
    the two vocabularies meet. ``named_unit`` has no grammar keyword --
    it is a quantity-specific ``__pdoc__`` knob, not an axis every type
    shares -- so it rides through as a pass-through.
    """
    return wlp.render(
        obj,
        wlp.Spec.of(
            layout="call",
            value=VALUE_FROM_SHORT_ARRAYS[cfg.short_arrays],
            abbrev=cfg.use_short_name,
        ),
        indent=cfg.indent,
        named_unit=cfg.named_unit,
    )


def same_unit_label(a: AbstractUnit, b: AbstractUnit, /) -> bool:
    """Return whether two units carry the same *label*.

    The static-value equality path must not use ``a == b``: astropy's unit
    equality is *physical*, so ``Unit("J") == Unit("m2 kg / s2")`` is `True`,
    whereas astropy hashes the label, so those two hash *differently*. Using
    ``==`` there therefore broke the ``__eq__``/``__hash__`` contract -- equal
    objects that hash apart, so ``{a, b}`` held two elements.

    Comparing ``str`` keeps equality consistent with ``__hash__`` (which hashes
    the unit itself), and preserves the property a `StaticQuantity` exists for:
    distinct unit labels stay distinct ``jax.jit`` compilation cache keys. Use
    `unxt.equivalent` for the unit-aware comparison.
    """
    return str(a) == str(b)


class AbstractQuantity(
    AstropyQuantityCompatMixin,
    NumPyCompatMixin,
    IPythonReprMixin,
    ArrayValue,
    quax_blocks.NumpyBinaryOpsMixin[Any, "AbstractQuantity"],
    quax_blocks.NumpyComparisonMixin[Any, Bool[Array, "*shape"]],  # TODO: shape hint
    quax_blocks.NumpyUnaryMixin["AbstractQuantity"],
    quax_blocks.NumpyRoundMixin["AbstractQuantity"],
    quax_blocks.NumpyTruncMixin["AbstractQuantity"],
    quax_blocks.NumpyFloorMixin["AbstractQuantity"],
    quax_blocks.NumpyCeilMixin["AbstractQuantity"],
    quax_blocks.LaxLenMixin,
    quax_blocks.LaxLengthHintMixin,
    quax_blocks.SupportsUncheckedMake,
):
    """Represents a quantity with a value and a unit.

    Attributes
    ----------
    short_name : str | None
        Optional short name for the class used in wadler-lindig printing when
        ``use_short_name=True``. Defaults to ``None``.

    Examples
    --------
    >>> import unxt as u

    From an integer:

    >>> u.Q(1, "m")
    Quantity(Array(1, dtype=int32...), unit='m')

    From a float:

    >>> u.Q(1.0, "m")
    Quantity(Array(1., dtype=float32...), unit='m')

    From a list:

    >>> u.Q([1, 2, 3], "m")
    Quantity(Array([1, 2, 3], dtype=int32), unit='m')

    From a tuple:

    >>> u.Q((1, 2, 3), "m")
    Quantity(Array([1, 2, 3], dtype=int32), unit='m')

    From a `numpy.ndarray`:

    >>> import numpy as np
    >>> u.Q(np.array([1, 2, 3]), "m")
    Quantity(Array([1, 2, 3], dtype=int32), unit='m')

    From a `jax.Array`:

    >>> import jax.numpy as jnp
    >>> u.Q(jnp.array([1, 2, 3]), "m")
    Quantity(Array([1, 2, 3], dtype=int32), unit='m')

    The unit can also be given as a `astropy.units.Unit`:

    >>> import astropy.units as apyu
    >>> u.Q(1, apyu.m)
    Quantity(Array(1, dtype=int32...), unit='m')

    """

    value: eqx.AbstractVar[Shaped[Array | StaticValue, "*shape"]]
    """The value of the `AbstractQuantity`."""

    unit: eqx.AbstractVar[AbstractUnit]
    """The unit associated with this value."""

    # ---------------------------------------------------------------
    # Constructors

    #: `quax_blocks.SupportsUncheckedMake.__make__` under a shorter name, for
    #: the construction hot path: it writes the fields and returns, so neither
    #: the field converters (`convert_to_quantity_value`, `unxts.api.unit`) nor
    #: ``__check_init__`` run. Both converters are `plum`-dispatched, so the
    #: checked constructor -- and `replace`, which calls it -- costs ~50us
    #: against ~1us here.
    #:
    #: Callers must pass an already-normalised value and unit; the theorem that
    #: makes that safe belongs at the call site, and `revalue` is the vetted way
    #: to state it. Do not reach for `_mk` directly without one.
    #:
    #: Bound as the classmethod *object* so ``cls`` follows the class it is
    #: called on -- ``_mk = __make__`` is a `NameError` in a class body, and
    #: ``_mk = SupportsUncheckedMake.__make__`` would build the mixin.
    #: `StaticQuantity` overrides this back to the checked constructor, whose
    #: converter is load-bearing rather than redundant.
    _mk = quax_blocks.SupportsUncheckedMake.__dict__["__make__"]

    @classmethod
    @dispatch.abstract
    def from_(
        cls: "type[AbstractQuantity]",
        *args: Any,
        **kwargs: Any,
    ) -> "AbstractQuantity":
        raise NotImplementedError  # pragma: no cover

    # See below for additional constructors

    # ===============================================================
    # Quantity API

    def uconvert(self, u: Any, /) -> "AbstractQuantity":
        """Convert the quantity to the given units.

        See Also
        --------
        `unxt.uconvert` : convert a quantity to a new unit.

        Examples
        --------
        >>> import unxt as u

        >>> q = u.Q(1, "m")
        >>> q.uconvert("cm")
        Quantity(Array(100., dtype=float32, ...), unit='cm')

        """
        return uapi.uconvert(u, self)

    def ustrip(self, u: Any, /) -> Array:
        """Return the value in the given units.

        See Also
        --------
        `unxt.ustrip` : strip the units from a quantity.

        Examples
        --------
        >>> import unxt as u

        >>> q = u.Q(1, "m")
        >>> q.ustrip("cm")
        Array(100., dtype=float32, weak_type=True)

        """
        return uapi.ustrip(u, self)

    # ===============================================================
    # Quax API

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the array."""
        return self.value.shape

    def materialise(self) -> NoReturn:
        msg = f"Refusing to materialise `{type(self).__name__}`."
        raise RuntimeError(msg)

    def aval(self) -> jax.core.ShapedArray:
        value = self.value
        if isinstance(value, StaticValue):
            # Use the raw array: ``jax.typeof`` reads its shape/canonical dtype
            # directly. ``jnp.asarray`` here would *stage* the array (jax >=0.11
            # routes it through ``lax.stage``), which requires an active trace --
            # but ``aval`` is called outside any trace (quax caches it at tracer
            # construction), so staging raised ``'NoneType' has no stage_value``.
            value = value.array
        return jax.typeof(value)

    def enable_materialise(self, _: bool = True) -> "Self":  # noqa: FBT001, FBT002
        return type(self)._mk(value=self.value, unit=self.unit)  # noqa: SLF001

    # ===============================================================
    # Plum API

    #: This tells `plum` that this type can be efficiently cached.
    __faithful__: ClassVar[bool] = True

    # ===============================================================
    # Array API

    def __array_namespace__(self, *, api_version: Any = None) -> ModuleType:
        """Return the namespace for the array API.

        Here we return the `quaxed.numpy` module, which is a drop-in replacement
        for `jax.numpy`, but allows for array-ish objects to be used in place of
        `jax` arrays. See `quax` for more information.

        """
        return jnp  # quaxed.numpy

    # ---------------------------------------------------------------
    # attributes

    @property
    def dtype(self) -> jax.numpy.dtype:
        """Data type of the array.

        Examples
        --------
        >>> import unxt as u
        >>> u.Q(1, "m").dtype
        dtype('int32')

        """
        return self.value.dtype

    @property
    def device(self) -> jax.Device:
        """Device where the array is located.

        Examples
        --------
        >>> import unxt as u
        >>> u.Q(1, "m").device
        CpuDevice(id=0)

        """
        return self.value.devices().pop()

    @property
    def mT(self) -> "AbstractQuantity":  # noqa: N802
        """Matrix transpose of the array.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([[0, 1], [2, 3]], "m")
        >>> q.mT
        Quantity(Array([[0, 2],
                                  [1, 3]], dtype=int32), unit='m')

        It also works for a ``StaticQuantity``:

        >>> u.StaticQuantity([[0, 1], [2, 3]], "m").mT.value.tolist()
        [[0, 2], [1, 3]]

        """
        # Use ``self.value.mT`` (like ``.T``) rather than
        # ``jnp.matrix_transpose(self.value)``: the latter rejects a
        # ``StaticValue`` (StaticQuantity's value), while ``.mT`` delegates to
        # the wrapped NumPy/JAX array for both quantity kinds.
        return revalue(self, self.value.mT)

    @property
    def ndim(self) -> int:
        """Number of dimensions.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([[1]], "m")
        >>> q.ndim
        2

        """
        return self.value.ndim

    @property
    def size(self) -> int:
        """Total number of elements.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.size
        3

        """
        return self.value.size

    @property
    def T(self) -> "AbstractQuantity":  # noqa: N802
        """Transpose of the array.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([[0, 1], [1, 2]], "m")
        >>> q.T
        Quantity(Array([[0, 1],
                                  [1, 2]], dtype=int32), unit='m')

        """
        return revalue(self, self.value.T)

    # ---------------------------------------------------------------
    # methods

    def __bool__(self) -> bool:
        """Convert a zero-dimensional array to a Python bool object.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([0, 1], "m")

        >>> bool(q[0])
        False

        >>> bool(q[1])
        True

        """
        return bool(self.value)

    def __complex__(self) -> complex:
        """Convert the array to a Python complex object.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "")
        >>> complex(q)
        (1+0j)

        """
        return complex(uapi.ustrip("", self))

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        """Export the array for consumption as a DLPack capsule."""
        raise NotImplementedError

    def __dlpack_device__(self, *args: Any, **kwargs: Any) -> Any:
        """Return device type and device ID in DLPack format."""
        raise NotImplementedError

    def __float__(self) -> float:
        """Convert the array to a Python float object.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "")
        >>> float(q)
        1.0

        """
        return float(uapi.ustrip("", self))

    def __getitem__(self, key: Any) -> "AbstractQuantity":
        """Get an item from the array.

        This is a simple wrapper around the `__getitem__` method of the array,
        calling `replace` to only update the value. A `AbstractQuantity` key
        (e.g. a boolean mask produced by `isfinite`) is stripped to its
        dimensionless array before indexing.

        Examples
        --------
        >>> import quaxed.numpy as jnp
        >>> import unxt as u

        >>> q = u.Q([1.0, 2.0, jnp.inf, 4.0], "m")
        >>> q[jnp.isfinite(q)]
        Quantity(Array([1., 2., 4.], dtype=float32), unit='m')

        """
        if isinstance(key, AbstractQuantity):
            key = uapi.ustrip("", key)
        return revalue(self, self.value[key])

    def __index__(self) -> int:
        """Convert a zero-dimensional integer array to a Python int object.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "")
        >>> q.__index__()
        1

        """
        return uapi.ustrip("", self).__index__()

    def __int__(self) -> int:
        """Convert a zero-dimensional array to a Python int object.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "")
        >>> int(q)
        1

        """
        return int(uapi.ustrip("", self))

    def __setitem__(self, key: Any, value: Any) -> None:
        """Set an item in the array.

        This is a simple wrapper around the `__setitem__` method of the array.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> try:
        ...     q[0] = 2
        ... except Exception as e:
        ...     print("jax arrays do not support in-place item assignment")
        jax arrays do not support in-place item assignment

        """
        self.value[key] = value

    def to_device(self, device: jax.Device | None = None) -> "AbstractQuantity":
        """Move the array to a new device.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "m")
        >>> q.to_device(None)
        Quantity(Array(1, dtype=int32...), unit='m')

        """
        return revalue(self, self.value.to_device(device))

    # ===============================================================
    # JAX API

    def __len__(self) -> int:
        """Length of the leading axis; a 0-d quantity has no length.

        Mirrors NumPy/JAX (and ``__iter__`` below): ``len`` of a scalar raises
        ``TypeError`` rather than returning ``0`` (the ``quax_blocks.LaxLenMixin``
        default), which made a scalar look empty to ``len(q) == 0`` guards.

        Examples
        --------
        >>> import unxt as u
        >>> len(u.Q([1, 2, 3], "m"))
        3

        >>> try:
        ...     len(u.Q(1.0, "m"))
        ... except TypeError as e:
        ...     print(e)
        len() of unsized object

        """
        # ``np.ndim`` (not ``self.value.ndim``): during a ``jax.tree`` map the
        # value can transiently be a plain list, and it handles tracers,
        # NumPy/JAX arrays and ``StaticValue`` alike -- matching ``__iter__``.
        if np.ndim(self.value) == 0:
            msg = "len() of unsized object"
            raise TypeError(msg)
        return int(np.shape(self.value)[0])

    def __iter__(self) -> Any:
        """Iterate over the quantity's value.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> [x for x in q]
        [Quantity(Array(1, dtype=int32), unit='m'),
         Quantity(Array(2, dtype=int32), unit='m'),
         Quantity(Array(3, dtype=int32), unit='m')]

        """
        # NB: this is deliberately *not* a generator function. A generator
        # would make ``iter(q)`` succeed even for a 0-d quantity (the body only
        # runs on the first ``next()``), so ``np.iterable(0-d q)`` returned True
        # -- unlike numpy/jax/astropy -- breaking scalar plotting in matplotlib.
        # Validate eagerly and return the iterator.
        # ``np.ndim`` rather than ``self.value.ndim``: during a ``jax.tree`` map
        # the value can transiently be a plain list (which has no ``.ndim``),
        # and it also handles tracers, NumPy/JAX arrays and ``StaticValue``.
        if np.ndim(self.value) == 0:
            msg = "iteration over a 0-d array"
            raise TypeError(msg)
        return (self[i] for i in range(len(self.value)))

    def argmax(self, *args: Any, **kwargs: Any) -> Array:
        """Return the indices of the maximum value.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.argmax()
        Array(2, dtype=int32)

        """
        return self.value.argmax(*args, **kwargs)

    def argmin(self, *args: Any, **kwargs: Any) -> Array:
        """Return the indices of the minimum value.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.argmin()
        Array(0, dtype=int32)

        """
        return self.value.argmin(*args, **kwargs)

    def astype(self, *args: Any, **kwargs: Any) -> "AbstractQuantity":
        """Copy the array and cast to a specified dtype.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.dtype
        dtype('int32')

        >>> q.astype(float)
        Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

        """
        return revalue(self, self.value.astype(*args, **kwargs))

    @ft.partial(property, doc=jax.Array.at.__doc__)
    def at(self) -> "_QuantityIndexUpdateHelper":
        return _QuantityIndexUpdateHelper(self)  # type: ignore[arg-type]

    def block_until_ready(self) -> "AbstractQuantity":
        """Block until the array is ready.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "m")
        >>> q.block_until_ready() is q
        True

        """
        _ = self.value.block_until_ready()
        return self

    def devices(self) -> set[jax.Device]:
        """Return the devices where the array is located.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "m")
        >>> q.devices()
        {CpuDevice(id=0)}

        """
        return self.value.devices()

    def flatten(self) -> "AbstractQuantity":
        """Return a flattened version of the array.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([[1, 2], [3, 4]], "m")
        >>> q.flatten()
        Quantity(Array([1, 2, 3, 4], dtype=int32), unit='m')

        """
        return revalue(self, self.value.flatten())

    def max(self, *args: Any, **kwargs: Any) -> "AbstractQuantity":
        """Return the maximum value.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.max()
        Quantity(Array(3, dtype=int32), unit='m')

        """
        return revalue(self, self.value.max(*args, **kwargs))

    def mean(self, *args: Any, **kwargs: Any) -> "AbstractQuantity":
        """Return the mean value.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.mean()
        Quantity(Array(2., dtype=float32), unit='m')

        """
        return revalue(self, self.value.mean(*args, **kwargs))

    def min(self, *args: Any, **kwargs: Any) -> "AbstractQuantity":
        """Return the minimum value.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.min()
        Quantity(Array(1, dtype=int32), unit='m')

        """
        return revalue(self, self.value.min(*args, **kwargs))

    def ravel(self) -> "AbstractQuantity":
        """Return a flattened version of the array.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([[1, 2], [3, 4]], "m")
        >>> q.ravel()
        Quantity(Array([1, 2, 3, 4], dtype=int32), unit='m')

        """
        return revalue(self, self.value.ravel())

    def reshape(self, *args: Any, order: str = "C") -> "AbstractQuantity":
        """Return a reshaped version of the array.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3, 4], "m")
        >>> q.reshape(2, 2)
        Quantity(Array([[1, 2],
                                  [3, 4]], dtype=int32), unit='m')

        """
        __tracebackhide__ = True  # pylint: disable=unused-variable
        return revalue(self, self.value.reshape(*args, order=order))

    def round(self, *args: Any, **kwargs: Any) -> "AbstractQuantity":
        """Round the array to the given number of decimals.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1.1, 2.2, 3.3], "m")
        >>> q.round(0)
        Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

        """
        return revalue(self, self.value.round(*args, **kwargs))

    @property
    def sharding(self) -> Any:
        """Return the sharding configuration of the array.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3], "m")
        >>> q.sharding
        SingleDeviceSharding(device=..., memory_kind=...)

        """
        return self.value.sharding

    def squeeze(self, *args: Any, **kwargs: Any) -> "AbstractQuantity":
        """Return the array with all single-dimensional entries removed.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([[[1], [2], [3]]], "m")
        >>> q.squeeze()
        Quantity(Array([1, 2, 3], dtype=int32), unit='m')

        """
        return revalue(self, self.value.squeeze(*args, **kwargs))

    # ===============================================================
    # Python stuff

    @override
    def __eq__(self, other: object, /) -> object:  # type: ignore[override]
        """Element-wise equality, with a scalar-bool fast path for StaticValue.

        When both operands carry a `StaticValue`, structural (scalar bool)
        equality is returned so that the quantity can be used safely as a
        ``static_argnames`` argument in `jax.jit`; this comparison is
        **unit-blind** -- the operands are equal only when their unit labels
        match, with no unit conversion (see below). In all other cases the
        element-wise `NumpyEqMixin` behaviour is preserved.

        Examples
        --------
        >>> import numpy as np
        >>> import unxt as u

        Normal array quantities return element-wise boolean arrays:

        >>> q1 = u.Q([1, 2, 3], "m")
        >>> q2 = u.Q([1, 0, 3], "m")
        >>> q1 == q2
        Quantity(Array([ True, False,  True], dtype=bool), unit='')

        When both quantities carry a `StaticValue`, a scalar `bool` is returned,
        which is required for use as ``static_argnames`` in `jax.jit`:

        >>> sv1 = u.quantity.StaticValue(np.array([1.0, 2.0]))
        >>> sv2 = u.quantity.StaticValue(np.array([1.0, 2.0]))
        >>> u.Q(sv1, "m") == u.Q(sv2, "m")
        True

        >>> sv3 = u.quantity.StaticValue(np.array([3.0, 4.0]))
        >>> u.Q(sv1, "m") == u.Q(sv3, "m")
        False

        For `StaticValue`-backed quantities this comparison is **unit-blind**:
        they are equal only when their unit labels match (unlike the
        array-backed path above, which returns an element-wise mask after unit
        conversion). Unit-aware equality (``1000 m == 1 km``) is incompatible
        with using a static quantity as a ``jax.jit`` ``static_argnames``
        argument, where distinct units must remain distinct compilation cache
        keys; it would also break the ``__eq__``/``__hash__`` contract, since the
        hash is unit-label sensitive. Convert first if you want to compare
        across units (e.g. ``a == b.uconvert(a.unit)``).

        >>> sv_km = u.quantity.StaticValue(np.array([0.001, 0.002]))
        >>> u.Q(sv1, "m") == u.Q(sv_km, "km")
        False

        >>> sv_s = u.quantity.StaticValue(np.array([1.0, 2.0]))
        >>> u.Q(sv1, "m") == u.Q(sv_s, "s")
        False

        """
        if self._is_static_backed(other):
            return bool(
                same_unit_label(self.unit, other.unit)
                and np.array_equal(self.value.array, other.value.array)
            )

        return quax_blocks.NumpyEqMixin.__eq__(self, other)

    def __ne__(self, other: object, /) -> Any:
        """Return inequality, mirroring :meth:`__eq__`.

        For two `StaticValue`-backed quantities this returns the scalar-`bool`
        negation of the unit-blind equality, so ``==`` and ``!=`` stay
        consistent (and usable as ``jax.jit`` static args). Otherwise it defers
        to the element-wise NumPy comparison.
        """
        if self._is_static_backed(other):
            return not self.__eq__(other)
        return quax_blocks.NumpyNeMixin.__ne__(self, other)

    def _is_static_backed(self, other: object, /) -> bool:
        """Whether ``self`` and ``other`` are both `StaticValue`-backed."""
        return (
            isinstance(self.value, StaticValue)
            and isinstance(other, AbstractQuantity)
            and isinstance(other.value, StaticValue)
        )

    def is_equivalent(self, other: "AbstractQuantity", /) -> Any:
        """Whether ``self`` and ``other`` are physically equal (unit-aware).

        The method form of `unxt.equivalent`; unlike ``==`` (which is unit-blind
        for `StaticValue`-backed quantities) this accounts for unit conversion.

        Examples
        --------
        >>> import unxt as u
        >>> u.Q(1000.0, "m").is_equivalent(u.Q(1.0, "km"))
        Quantity(Array(True, dtype=bool...), unit='')

        """
        from .register_compare import equivalent  # noqa: PLC0415

        return equivalent(self, other)

    def __hash__(self) -> int:
        """Return the hash of the quantity.

        This is the hash of the value and the unit, however since the value is
        generally not hashable this will generally raise an exception.
        Defining the `__hash__` method is required for the `AbstractQuantity` to
        be considered immutable, e.g. by `dataclasses.dataclass`.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(1, "m")
        >>> try:
        ...     hash(q)
        ... except TypeError as e:
        ...     print(e)
        unhashable type: 'jaxlib...ArrayImpl'

        """
        return hash((self.value, self.unit))

    # ---------------------------------------------------------------
    # Arithmetic with foreign (astropy) quantities
    #
    # When an ``astropy.units.Quantity`` is the right operand, ``quax`` would
    # materialise it via ``__array__`` -- stripping it to a bare array in its
    # own unit -- so ``*``/``/`` silently dropped its unit and ``+``/``-`` saw
    # it as dimensionless. Convert such an operand to an ``unxt`` quantity first
    # so units combine correctly.
    #
    # No reflected counterparts: they cannot help. Astropy's own
    # ``__array_ufunc__`` handles ``astropy_q <op> unxt_q`` eagerly, and under
    # ``jax.jit`` the unit is already destroyed before any code here runs.
    # See the "Mixing Astropy and unxt Quantities Under jit" sharp bit, and the
    # strict-xfail ``TestReflectedMixedArithmeticUnderJit``.

    def __mul__(self, other: Any) -> Any:
        return super().__mul__(_coerce_foreign_quantity(other))

    def __truediv__(self, other: Any) -> Any:
        return super().__truediv__(_coerce_foreign_quantity(other))

    def __add__(self, other: Any) -> Any:
        return super().__add__(_coerce_foreign_quantity(other))

    def __sub__(self, other: Any) -> Any:
        return super().__sub__(_coerce_foreign_quantity(other))

    def __floordiv__(self, other: Any) -> Any:
        return super().__floordiv__(_coerce_foreign_quantity(other))

    def __mod__(self, other: Any) -> Any:
        return super().__mod__(_coerce_foreign_quantity(other))

    def __pow__(self, other: Any) -> Any:
        return super().__pow__(_coerce_foreign_quantity(other))

    def __matmul__(self, other: Any) -> Any:
        return super().__matmul__(_coerce_foreign_quantity(other))

    def __pdoc__(
        self,
        *,
        named_unit: bool = True,
        short_arrays: bool | Literal["compact"] = True,
        use_short_name: bool = False,
        **kwargs: Any,
    ) -> wl.AbstractDoc:
        """Return the Wadler-Lindig representation of this class.

        This is used for the `__repr__` and `__str__` methods or when using the
        `wadler_lindig` library.

        Parameters
        ----------
        named_unit
            If `True`, the unit is included in the representation as a named
            argument. If `False`, the unit is included as a positional argument.
            For example, ``Quantity(<array>, unit='m')`` versus
            ``Quantity(<array>, 'm')``.
        short_arrays
            If 'compact', the array is printed in a compact form,
            ``Quantity(Array([1., 2.], dtype=float32), unit='')`` to
            ``Quantity([1., 2.], unit='')``. If `True` or `False` it uses the
            default `wadler_lindig` behavior.
        use_short_name
            If `True` and the class has a ``short_name`` class variable, use the
            short name instead of the full class name. For example, ``Q(...)``
            instead of ``Quantity(...)``.
        kwargs
            Additional keyword arguments ``wadler_lindig.pdoc`` method for
            formatting the value, stringified unit, and other fields.

        Examples
        --------
        >>> import unxt as u
        >>> import wadler_lindig as wl

        >>> q = u.quantity.Quantity([1, 2, 3], "m")

        The default pretty printing:

        >>> wl.pprint(q)
        Quantity(i32[3], unit='m')

        The `str` method uses this as well:

        >>> print(q)
        Quantity([1, 2, 3], unit='m')

        Arrays can be printed in full:

        >>> wl.pprint(q, short_arrays=False)
        Quantity(Array([1, 2, 3], dtype=int32), unit='m')

        The `repr` method uses this setting:

        >>> print(repr(q))
        Quantity(Array([1, 2, 3], dtype=int32), unit='m')

        The units can be turned from a named argument to a positional argument
        by setting `named_unit=False`:

        >>> wl.pprint(q, named_unit=False)
        Quantity(i32[3], 'm')

        The arrays can be printed in a compact but informative form by setting
        ``short_arrays="compact"``:

        >>> wl.pprint(q, short_arrays="compact")
        Quantity([1, 2, 3], unit='m')

        The class short name can be used if available:

        >>> wl.pprint(q, use_short_name=True)
        Q(i32[3], unit='m')

        """
        # Class Name
        if use_short_name and getattr(self, "short_name", None) is not None:
            cls_name = wl.TextDoc(self.short_name)
        else:
            cls_name = wl.TextDoc(type_nonparametric(self).__name__)

        # Object fields
        fs = dict(field_items(self))
        del fs["value"]
        del fs["unit"]

        # Customize value representation.
        # If the value is a tracer, then we ALWAYS use the short array
        # representation since we only have the dtype and shape at trace-time
        # and trying to print out the values will error.
        if isinstance(self.value, jax.core.Tracer):
            short_arrays = True
        match short_arrays:
            case "compact":
                kwargs["custom"] = _chain_custom(
                    kwargs.get("custom", _no_custom), custom_pdoc_noarray
                )
            case True:
                kwargs["custom"] = _chain_custom(
                    kwargs.get("custom", _no_custom), custom_pdoc_no_kind
                )
                kwargs["short_arrays"] = True
            case _:  # False
                kwargs["short_arrays"] = False

        # Make the pdocs for the base and extra fields.
        base_fields = [
            wl.pdoc(self.value, **kwargs),
            wl.TextDoc("unit=" if named_unit else "")
            + wl.pdoc(self.unit.to_string(), **kwargs),
        ]
        dataclass_fields = self.__dataclass_fields__
        extra_fields = wl.named_objs(
            [
                (str(k), v)
                for k, v in fs.items()
                if (  # filter out repr=False and value=default fields
                    k not in dataclass_fields
                    or (
                        dataclass_fields[k].repr
                        and _is_different_from_default(v, dataclass_fields[k].default)
                    )
                )
            ],
            **kwargs,
        )

        # Construct and return the Wadler-Lindig document.
        return cls_name + wl.bracketed(
            begin=wl.TextDoc("("),
            docs=base_fields + extra_fields,
            sep=wl.comma,
            end=wl.TextDoc(")"),
            indent=kwargs.get("indent", 2),
        )

    def __repr__(self) -> str:
        return _render_configured(self, config.quantity_repr)

    def __str__(self) -> str:
        return _render_configured(self, config.quantity_str)

    def __format__(self, format_spec: str, /) -> str:
        """Format the quantity.

        An empty spec preserves the default :meth:`__str__` representation. A
        registered alias, or a
        ``<markup>-<array>-<separator>-<unit>`` combination (see
        `wadler_lindig_parts.pspec`), selects a named rendering. Any other spec is
        applied to the value and the unit is appended (as in
        `astropy.units.Quantity`); a dimensionless quantity has no unit suffix.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q(3.14159, "m")
        >>> f"{q:.2f}"
        '3.14 m'
        >>> format(q, ".3e")
        '3.142e+00 m'
        >>> format(u.Q(3.14159, ""), ".2f")
        '3.14'

        The presets give the string-like renderings:

        >>> qs = u.Q([1.0, 2, 3], "m")
        >>> f"{qs:mul}"
        '[1., 2., 3.] * m'
        >>> f"{qs:type-mul}"
        'f32[3] * m'
        >>> f"{qs:compact}"
        "Q([1., 2., 3.], unit='m')"

        Markup, array, separator, and unit compose, e.g. HTML without the
        multiplication sign, or a per-element precision paired with the
        unit's long name. A value spec goes last, after every keyword:

        >>> f"{qs:html-bare}"
        '<span>[1., 2., 3.]</span> <span>m</span>'

        >>> f"{u.Q([1.234, 2.345], 'm'):mul-name-.2f}"
        '[1.23, 2.35] * meter'

        """
        return wlp.pspec(self, format_spec)


#: The unchecked ``_mk``. `revalue`'s debug assertion compares against this to
#: tell a class that took the fast path from one that opted back out of it (see
#: `unxt.quantity.StaticQuantity`), whose converter makes the check moot.
_UNCHECKED_MK = quax_blocks.SupportsUncheckedMake.__dict__["__make__"].__func__


def revalue(q: AbstractQuantity, value: Any, /) -> AbstractQuantity:
    """Rebuild ``q`` around a new ``value``, keeping its class and unit.

    This is `replace` with the checked constructor taken out:
    `AbstractQuantity._mk` writes the fields directly, so the two
    `plum`-dispatched field converters and ``__check_init__`` never run. That is
    ~55x -- 50us to 0.9us -- and it sits on the return path of every `quax`
    primitive rule and every Array-API method that reshapes a quantity.

    Skipping the converters is sound only where they are redundant, which is why
    this is not spelled `replace`. Callers must satisfy two conditions:

    1. ``value`` is already what `convert_to_quantity_value` would return -- a
       `jax.Array` or tracer. The output of any `jax.lax` operation qualifies,
       but the output of a *multi-output* primitive does not: those hand back a
       `list` of arrays, and the converter is what folds it into one.
    2. The unit is ``q``'s own, unchanged. That is what makes skipping
       ``__check_init__`` safe: the one invariant it guards,
       `AbstractParametricQuantity`'s dimension, is a function of the unit.

    A rule whose unit *changes* must keep the ordinary
    ``type_np(q)(value, unit=...)`` constructor, and not only for the
    converters: on an `AbstractParametricQuantity` that call is what re-infers
    the type parameter from the new unit, which writing the fields directly
    would not do.

    `StaticQuantity` opts back out of the shortcut -- its converter materialises
    concrete JAX arrays to NumPy and rejects traced ones, so it is load-bearing
    rather than redundant -- which is why this reads ``_mk`` off the instance's
    own class instead of calling `AbstractQuantity._mk` directly.

    The unit is read with `object.__getattribute__` because `equinox.Module`
    installs a ``__getattribute__`` that re-wraps bound methods on *every*
    attribute access; at this call volume that one lookup is ~40% of what is
    left. For the same reason this is a module-level function rather than a
    method: ``q._revalue`` would pay the wrapper twice.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> from unxt._src.quantity.base import revalue

    >>> q = u.Q([1.0, 2.0], "m")
    >>> revalue(q, jnp.asarray([3.0, 4.0]))
    Quantity(Array([3., 4.], dtype=float32), unit='m')

    """
    mk = type(q)._mk  # noqa: SLF001
    # Debug-only: condition 1 above, enforced rather than merely documented. A
    # `jax.Array` covers tracers too, so this is one `isinstance` on the happy
    # path, and `python -O` drops it entirely. It is what catches a new rule
    # that hands over a `list` from a multi-output primitive, or a NumPy scalar
    # -- both of which the converter would have folded into an array, and both
    # of which would otherwise be stored raw and fail much later.
    assert isinstance(value, jax.Array) or mk.__func__ is not _UNCHECKED_MK, (  # noqa: S101
        f"revalue() requires an already-converted value, got {type(value).__name__}; "
        f"use the checked constructor when that does not hold"
    )
    return mk(value=value, unit=object.__getattribute__(q, "unit"))


def _is_different_from_default(value: Any, default: Any) -> bool:
    """Check if value differs from default using equality when safe."""
    with contextlib.suppress(Exception):
        eq_result = value == default
        # If equality returns a bool, use it
        if eq_result is True or eq_result is False:
            return not eq_result

    # Fall back to identity comparison
    return value is not default


# -----------------------------------------------
# Register additional constructors


@AbstractQuantity.from_.dispatch
def from_(
    cls: type[AbstractQuantity],
    value: ArrayLike | ArrayLikeSequence,
    unit: Any,
    /,
    *,
    dtype: Any = None,
) -> AbstractQuantity:
    """Construct a `unxt.AbstractQuantity` from an array-like value and a unit.

    :param value: The array-like value.
    :param unit: The unit of the value.
    :param dtype: The data type of the array (keyword-only).

    Examples
    --------
    For this example we'll use the `Quantity` class. The same applies to
    any subclass of `AbstractQuantity`.

    >>> import jax.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.array([1.0, 2, 3])
    >>> u.Q.from_(x, "m")
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    >>> u.Q.from_([1.0, 2, 3], "m")
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    >>> u.Q.from_((1.0, 2, 3), "m")
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    """
    # Dispatch on both arguments.
    # Construct using the standard `__init__` method.
    return cls(jnp.asarray(value, dtype=dtype), unit)


@AbstractQuantity.from_.dispatch
def from_(
    cls: type[AbstractQuantity],
    value: ArrayLike | ArrayLikeSequence,
    /,
    *,
    unit: Any,
    dtype: Any = None,
) -> AbstractQuantity:
    """Make a `unxt.AbstractQuantity` from an array-like value and a unit kwarg.

    Examples
    --------
    For this example we'll use the `unxt.Quantity` class. The same applies
    to any subclass of `unxt.AbstractQuantity`.

    >>> import unxt as u
    >>> u.Q.from_([1.0, 2, 3], unit="m")
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    """
    # Dispatch on the `value` only. Dispatch to the full constructor.
    return cls.from_(value, unit, dtype=dtype)


@AbstractQuantity.from_.dispatch
def from_(
    cls: type[AbstractQuantity], *, value: Any, unit: Any, dtype: Any = None
) -> AbstractQuantity:
    """Construct a `AbstractQuantity` from value and unit kwargs.

    Examples
    --------
    For this example we'll use the `Quantity` class. The same applies to
    any subclass of `AbstractQuantity`.

    >>> import unxt as u
    >>> u.Q.from_(value=[1.0, 2, 3], unit="m")
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    """
    # Dispatched on no argument. Dispatch to the full constructor.
    return cls.from_(value, unit, dtype=dtype)


@AbstractQuantity.from_.dispatch
def from_(cls: type[AbstractQuantity], mapping: Mapping[str, Any]) -> AbstractQuantity:
    """Construct a quantity from a Mapping.

    Examples
    --------
    For this example we'll use the `Quantity` class. The same applies to
    any subclass of `AbstractQuantity`.

    >>> import jax.numpy as jnp
    >>> import unxt as u

    >>> x = jnp.array([1.0, 2, 3])
    >>> q = u.Q.from_({"value": x, "unit": "m"})
    >>> q
    Quantity(Array([1., 2., 3.], dtype=float32), unit='m')

    >>> u.Q.from_({"value": q, "unit": "km"})
    Quantity(Array([0.001, 0.002, 0.003], dtype=float32), unit='km')

    """
    # Dispatch on both arguments.
    # Construct using the standard `__init__` method.
    return cls.from_(**mapping)


@AbstractQuantity.from_.dispatch
def from_(
    cls: type[AbstractQuantity],
    value: AbstractQuantity,
    unit: Any,
    /,
    *,
    dtype: Any = None,
) -> AbstractQuantity:
    """Construct a quantity from another quantity.

    The `value` is converted to the new `unit`.

    Examples
    --------
    >>> import unxt as u

    >>> q = u.Q(1, "m")
    >>> u.Q.from_(q, "cm")
    Quantity(Array(100., dtype=float32, ...), unit='cm')

    """
    value = jnp.asarray(uapi.uconvert(unit, value), dtype=dtype)
    return cls(uapi.ustrip(unit, value), unit)


@AbstractQuantity.from_.dispatch
def from_(
    cls: type[AbstractQuantity],
    value: AbstractQuantity,
    unit: None,
    /,
    *,
    dtype: Any = None,
) -> AbstractQuantity:
    """Construct a quantity from another quantity.

    The `value` is converted to the new `unit`.

    Examples
    --------
    >>> import unxt as u

    >>> q = u.Q(1, "m")
    >>> u.Q.from_(q, None)
    Quantity(Array(1, dtype=int32...), unit='m')

    """
    value = jnp.asarray(value, dtype=dtype)
    unit = uapi.unit_of(value)
    return cls(uapi.ustrip(unit, value), unit)


@AbstractQuantity.from_.dispatch
def from_(
    cls: type[AbstractQuantity],
    value: AbstractQuantity,
    /,
    *,
    unit: Any | None = None,
    dtype: Any = None,
) -> AbstractQuantity:
    """Construct a quantity from another quantity.

    The unit is unchanged.
    """
    unit = value.unit if unit is None else unit
    value = jnp.asarray(uapi.uconvert(unit, value), dtype=dtype)
    return cls(uapi.ustrip(unit, value), unit)


# -----------------------------------------------
# Promotion rules

add_promotion_rule(AbstractQuantity, AbstractQuantity, AbstractQuantity)


# ===============================================================
# Support for ``at``.


# `_QuantityIndexUpdateHelper` is defined up here because it is used in the
# runtime-checkable type annotation in `AbstractQuantity.at`.
# `_QuantityIndexUpdateRef` is defined after `AbstractQuantity` because it
# references `AbstractQuantity` in its runtime-checkable type annotations.
class _QuantityIndexUpdateHelper(_IndexUpdateHelper):
    def __getitem__(self, index: Any) -> "_IndexUpdateRef":
        return _QuantityIndexUpdateRef(self.array, index)

    def __repr__(self) -> str:
        """Return a string representation of the object.

        Examples
        --------
        >>> import unxt as u
        >>> q = u.Q([1, 2, 3, 4], "m")
        >>> q.at
        _QuantityIndexUpdateHelper(Quantity(Array([1, 2, 3, 4], dtype=int32), unit='m'))

        """
        return f"_QuantityIndexUpdateHelper({self.array!r})"


def _exact_ratio(factor: float, /) -> Fraction | None:
    """Return the fraction that a conversion factor stands for, if it is simple.

    A factor such as 0.001, as from m to km, is not exact as a float.

    >>> _exact_ratio(0.001), _exact_ratio(1 / 3.6)
    (Fraction(1, 1000), Fraction(5, 18))

    >>> _exact_ratio(3.141592653589793 / 180) is None
    True

    """
    options = [Fraction(factor).limit_denominator(10_000), Fraction(round(factor))]
    if factor < 1:
        options.append(Fraction(1, round(1 / factor)))
    close = (x for x in options if np.isclose(float(x), factor, rtol=1e-14, atol=0))
    return next(close, None)


def update_value(name: str, operand: AbstractQuantity, updates: Any, /) -> ArrayLike:
    """Return the value of ``updates`` in the unit of ``operand``.

    ``x.at[...]`` keeps the dtype of ``x``. An integer ``x`` would cut 1.5 km to
    1 km, so there an update that is not a whole number raises an error. Under
    `jax.jit` the values are not known, so there the conversion itself must keep
    whole numbers whole, as from km to m. A check when the compiled function runs
    would need a host callback, which `jax.export` cannot export.
    """
    unit_x, unit_y = operand.unit, getattr(updates, "unit", None)
    if (
        unit_y is None
        or unit_x == unit_y
        or not jnp.issubdtype(operand.dtype, jnp.integer)
    ):
        return uapi.ustrip(unit_x, updates)

    msg = (
        f"{name}: an integer quantity in {unit_x.to_string()!r} cannot hold this "
        f"update in {unit_y.to_string()!r} exactly. Convert the quantity to a float "
        "dtype first."
    )
    value = uapi.ustrip(updates)
    traced = (known := known_value(value)) is None
    if not traced:
        value = known
    traced_msg = (
        f"{msg} The update is not known under `jax.jit` or `jax.vmap`, so it cannot "
        "be checked."
    )
    plain = isinstance(unit_x, AbstractUnit) and isinstance(unit_y, AbstractUnit)
    if jnp.issubdtype(value.dtype, jnp.inexact) or not plain:
        if traced:
            raise TypeError(traced_msg)
        converted = np.asarray(uapi.uconvert_value(unit_x, unit_y, value))
        value = np.round(converted)
        # the conversion itself may be off by a rounding error
        tol = 4 * np.finfo(value.dtype).eps * np.abs(converted)
        inexact = ~(np.abs(converted - value) <= tol)
    else:
        # in integers, as float32 is not exact above 2**24
        value = value.astype(jnp.promote_types(value.dtype, operand.dtype))
        ratio = _exact_ratio(float(uapi.uconvert_value(unit_x, unit_y, 1.0)))
        if (
            ratio is None
            or ratio.numerator > jnp.iinfo(operand.dtype).max
            or ratio.denominator > jnp.iinfo(value.dtype).max
        ):
            raise TypeError(msg)
        if ratio.denominator == 1:  # always exact, so no check at run time
            return (value * ratio.numerator).astype(operand.dtype)
        if traced:
            raise TypeError(traced_msg)
        inexact = value % ratio.denominator != 0
        value = value // ratio.denominator * ratio.numerator

    if np.any(inexact):
        raise ValueError(msg)
    return value.astype(operand.dtype)


class _QuantityIndexUpdateRef(_IndexUpdateRef):
    # This is a subclass of `_IndexUpdateRef` that is used to implement the `at`
    # attribute of `AbstractQuantity`. See also `_QuantityIndexUpdateHelper`.

    array: AbstractQuantity  # type: ignore[assignment]

    def __repr__(self) -> str:
        return super().__repr__().replace("_IndexUpdateRef", "_QuantityIndexUpdateRef")

    @override
    def get(  # type: ignore[override]
        self, *, fill_value: AbstractQuantity | None = None, **kw: Any
    ) -> AbstractQuantity:
        # TODO: by quaxified super
        if fill_value is not None:
            fv = uapi.ustrip(self.array.unit, fill_value)
            # JAX treats ``fill_value`` as a *static* scalar and hashes it, so it
            # must be a concrete Python scalar. A traced value cannot be static;
            # detect it and raise a clear error rather than letting ``.item()``
            # fail with a cryptic concretization error.
            if isinstance(fv, jax.core.Tracer):
                msg = (
                    "Quantity.at[...].get(fill_value=...) requires a concrete "
                    "scalar fill value; a traced Quantity cannot be used "
                    "because JAX treats fill_value as a static scalar."
                )
                raise TypeError(msg)
            # ``fv`` is always a 0-d array; coerce it to a Python scalar.
            fill_value = fv.item()
        value = self.array.value.at[self.index].get(fill_value=fill_value, **kw)
        return revalue(self.array, value)

    @override
    def set(self, values: AbstractQuantity, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        # TODO: by quaxified super
        value = self.array.value.at[self.index].set(
            update_value("x.at[...].set", self.array, values), **kw
        )
        return revalue(self.array, value)

    @override
    def apply(self, func: Any, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        msg = (
            "Quantity.at[...].apply is not implemented: the applied function "
            "would have to be unit-aware. Strip the units, apply the function "
            "to the raw array, and re-wrap: "
            "`u.Q(q.ustrip(q.unit).at[...].apply(func), q.unit)`."
        )
        raise NotImplementedError(msg)

    @override
    def add(self, values: AbstractQuantity, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        # TODO: by quaxified super
        value = self.array.value.at[self.index].add(
            update_value("x.at[...].add", self.array, values), **kw
        )
        return revalue(self.array, value)

    # Not `@override`: older JAX versions have no `_IndexUpdateRef.subtract`.
    def subtract(self, values: AbstractQuantity, **kw: Any) -> AbstractQuantity:
        return self.add(-values, **kw)

    @override
    def multiply(self, values: ArrayLike, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        values = eqx.error_if(
            values,
            isinstance(values, AbstractQuantity),
            "values cannot be a Quantity (strip units first)",
        )  # TODO: can permit dimensionless quantities.

        # TODO: by quaxified super
        value = self.array.value.at[self.index].multiply(values, **kw)
        return revalue(self.array, value)

    mul = multiply  # type: ignore[assignment]

    @override
    def divide(self, values: ArrayLike, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        values = eqx.error_if(
            values,
            isinstance(values, AbstractQuantity),
            "values cannot be a Quantity (strip units first)",
        )  # TODO: can permit dimensionless quantities.

        # TODO: by quaxified super
        value = self.array.value.at[self.index].divide(values, **kw)
        return revalue(self.array, value)

    @override
    def power(self, values: ArrayLike, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        msg = (
            "Quantity.at[...].power is not supported: raising only some elements "
            "to a power would give them different units from the rest of the "
            "array, which a Quantity (one unit for all elements) cannot "
            "represent."
        )
        raise NotImplementedError(msg)

    @override
    def min(self, values: AbstractQuantity, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        # TODO: by quaxified super
        value = self.array.value.at[self.index].min(
            uapi.ustrip(self.array.unit, values), **kw
        )
        return revalue(self.array, value)

    @override
    def max(self, values: AbstractQuantity, **kw: Any) -> AbstractQuantity:  # type: ignore[override]
        # TODO: by quaxified super
        value = self.array.value.at[self.index].max(
            uapi.ustrip(self.array.unit, values), **kw
        )
        return revalue(self.array, value)


# This is public!
def is_any_quantity(obj: Any, /) -> TypeGuard[AbstractQuantity]:
    """Check if an object is an instance of `unxt.quantity.AbstractQuantity`.

    Examples
    --------
    >>> import unxt as u

    >>> q = u.Q(1, "m")
    >>> is_any_quantity(q)
    True

    """
    return isinstance(obj, AbstractQuantity)


def _no_custom(obj: Any, /) -> None:
    """Decline every object, as `wadler_lindig`'s own default hook does.

    Used as the ``kwargs.get`` default so `_chain_custom` never has to test for
    a missing hook -- a direct ``__pdoc__`` call omits ``custom`` entirely,
    whereas one routed through `wadler_lindig.pformat` always carries wl's
    equivalent default.
    """
    return


def _chain_custom(
    caller: Callable[[Any], wl.AbstractDoc | None],
    ours: Callable[[Any], wl.AbstractDoc | None],
    /,
) -> Callable[[Any], wl.AbstractDoc | None]:
    """Try the caller's ``custom=`` pdoc hook first, then ours."""

    def chained(obj: Any) -> wl.AbstractDoc | None:
        doc = caller(obj)
        return ours(obj) if doc is None else doc

    return chained


@StaticValue.from_.dispatch
def from_(cls: type[StaticValue], value: AbstractQuantity, /) -> StaticValue:
    """Disallow conversion of `AbstractQuantity` to a value."""
    msg = (
        f"Cannot convert '{type(value).__name__}' to a value. "
        "For a Quantity, use the `.from_` constructor instead."
    )
    raise TypeError(msg)


@dispatch
def convert_to_quantity_value(obj: AbstractQuantity, /) -> NoReturn:
    """Disallow conversion of `AbstractQuantity` to a value.

    >>> import unxt as u
    >>> from unxt.quantity import convert_to_quantity_value

    >>> try:
    ...     convert_to_quantity_value(u.Q(1, "m"))
    ... except TypeError as e:
    ...     print(e)
    Cannot convert 'Quantity' to a value.
    For a Quantity, use the `.from_` constructor instead.

    """
    msg = (
        f"Cannot convert '{type(obj).__name__}' to a value. "
        "For a Quantity, use the `.from_` constructor instead."
    )
    raise TypeError(msg)


# ===================================================================
# String formatting
#
# `AbstractQuantity` is a *consumer* of `wadler_lindig_parts`: the engine knows
# nothing about quantities, and everything quantity-specific is registered
# from here.


@wlp.pparts.dispatch  # type: ignore[misc]
def pparts(
    obj: AbstractQuantity,
    /,
    *,
    markup: str = "text",
    short_arrays: Any = "compact",
    value_spec: str | None = None,
    unit_style: str = "symbol",
    **kw: Any,
) -> tuple[Any, ...]:
    """Decompose a quantity into ``value``, a ``mul`` separator, and ``unit``.

    Examples
    --------
    >>> import unxt as u
    >>> from wadler_lindig_parts import pparts, parts_to_markup

    >>> parts_to_markup(pparts(u.Q([1.0, 2, 3], "m")))
    '[1., 2., 3.] * m'

    A dimensionless quantity drops both the separator and the unit:

    >>> parts_to_markup(pparts(u.Q([1.0, 2, 3], "")))
    '[1., 2., 3.]'

    ``value_spec`` formats each element; ``unit_style`` picks the spelling:

    >>> parts_to_markup(pparts(u.Q([1.234, 2.345], "m"), value_spec=".2f"))
    '[1.23, 2.35] * m'

    >>> parts_to_markup(pparts(u.Q(1.0, "m"), unit_style="name"))
    '1. * meter'

    """
    value = wlp.pvalue(
        obj.value, markup=markup, short_arrays=short_arrays, value_spec=value_spec
    )
    parts: tuple[Any, ...] = (wlp.doc_part("value", value, "markup"),)
    if unit_parts := wlp.pparts(obj.unit, markup=markup, unit_style=unit_style):
        parts = (*parts, wlp.PPart("mul", " * ", "sep"), *unit_parts)
    return parts
