"""Tests for `quax` registrations that the array-API suites do not reach."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from astropy.units import UnitConversionError
from jax import lax

import quaxed.numpy as qnp

import unxt as u
from unxt._src.quantity.register_primitives import JAX_VERSION, cond_p_q
from unxt.quantity import AllowValue


def _cond(p, x):
    return lax.cond(p, lambda v: 2 * v, lambda v: v, x)


@pytest.mark.parametrize("jit", [False, True])
def test_cond_on_a_quantity_operand_keeps_its_unit(jit):
    """An array predicate with a quantity operand keeps the operand's unit."""
    f = quax.quaxify(jax.jit(_cond) if jit else _cond)
    got = f(jnp.ones((), dtype=bool), u.Q(1.0, "m"))
    assert u.ustrip("m", got) == 2.0


@pytest.mark.parametrize("jit", [False, True])
def test_cond_on_a_quantity_predicate(jit):
    """A comparison of quantities can be the predicate."""
    f = lambda x, lim: _cond(x > lim, x)
    f = quax.quaxify(jax.jit(f) if jit else f)
    lim = u.Q(1.0, "km")
    assert u.ustrip("m", f(u.Q(2000.0, "m"), lim)) == 4000.0
    assert u.ustrip("m", f(u.Q(500.0, "m"), lim)) == 500.0


def test_cond_on_a_quantity_predicate_without_operands():
    """The branches need not take any operands."""
    f = quax.quaxify(lambda p: lax.cond(p, lambda: 1, lambda: 2))
    assert int(f(u.Q(1.0, "m") > u.Q(0.0, "m"))) == 1


def test_cond_on_a_dimensionful_index_is_refused():
    """A dimensionful index has no meaning and is refused."""
    with pytest.raises(UnitConversionError):
        cond_p_q(u.Q(1, "m"), u.Q(1.0, "m"), branches=())


def _switch(i, x):
    return lax.switch(i, [lambda v: v, lambda v: 3 * v], x)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize(("index", "want"), [(0, 2.0), (1, 6.0), (5, 6.0)])
def test_switch_on_a_dimensionless_quantity_index(jit, index, want):
    """A dimensionless integer quantity is a ``lax.switch`` index, clamped to range."""
    f = quax.quaxify(jax.jit(_switch) if jit else _switch)
    assert u.ustrip("m", f(u.Q(index, ""), u.Q(2.0, "m"))) == want


def test_clamp_dimensionless_quantity_between_arrays():
    """A scaled-dimensionless quantity is clamped in true units."""
    got = quax.quaxify(lax.clamp)(0.0, u.Q(150.0, "percent"), 1.0)
    assert u.ustrip("", got) == 1.0


def test_clamp_dimensionful_quantity_between_arrays_is_refused():
    """Array bounds are dimensionless, so a dimensionful quantity is refused."""
    with pytest.raises(UnitConversionError):
        quax.quaxify(lax.clamp)(0, u.Q(1, "m"), 2)


def test_angle_divided_by_angle_is_dimensionless():
    """``Angle / Angle`` degrades to a plain, dimensionless `Quantity`."""
    a = u.Angle(1.0, "deg")
    got = qnp.divide(a, a)
    assert isinstance(got, u.quantity.Quantity)
    assert got.unit == u.unit("")
    assert np.isclose(np.asarray(got.value), 1.0)


_ANGLE = u.Angle([0.0, 1.0], "rad")


@pytest.mark.parametrize(
    "op",
    [
        qnp.isfinite,
        qnp.any,
        qnp.cosh,
        qnp.sinh,
        qnp.tanh,
        lambda a: qnp.linalg.qr(qnp.stack([a, a[::-1]]))[0],
    ],
    ids=["isfinite", "any", "cosh", "sinh", "tanh", "qr-Q"],
)
def test_angle_dimensionless_result_degrades_to_quantity(op):
    """A dimensionless result from an `Angle` degrades to a plain `Quantity`."""
    got = op(_ANGLE)
    assert type(got) is u.quantity.Quantity
    assert got.unit == u.unit("")


def test_angle_allclose():
    """``allclose`` on `Angle` works (GalacticDynamics/unxt#945)."""
    assert qnp.allclose(_ANGLE, _ANGLE, atol=u.Q(1e-8, "rad"))


def test_isfinite_staticquantity_under_jit():
    """Under ``jit`` a `StaticQuantity` result degrades to a plain `Quantity`."""
    got = jax.jit(qnp.isfinite)(u.StaticQuantity([1.0], "m"))
    assert type(got) is u.quantity.Quantity
    assert bool(got.value.all())


def test_scatter_add_quantity_operand_and_updates():
    """``scatter_add`` with quantity operand *and* updates keeps the unit."""
    dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(),
        inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,),
    )
    got = quax.quaxify(lax.scatter_add)(
        u.Q(jnp.ones(4), "m"), jnp.asarray([[1]]), u.Q(jnp.asarray([9.0]), "m"), dnums
    )
    assert got.unit == u.unit("m")
    assert np.allclose(np.asarray(got.value), [1.0, 10.0, 1.0, 1.0])


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("dtype", [float, int])
def test_dynamic_update_slice_converts_the_update(dtype, jit):
    """The update's unit was dropped, so 500 m was written as 500 km."""
    fn = lambda x, y: lax.dynamic_update_slice(x, y, (1,))
    f = quax.quaxify(jax.jit(fn) if jit else fn)
    x = u.Q(jnp.asarray([1, 2, 3], dtype), "km")
    got = f(x, u.Q(jnp.asarray([500], dtype), "m"))
    assert got.unit == u.unit("km")
    np.testing.assert_allclose(np.asarray(got.value), [1.0, 0.5, 3.0])


def test_dynamic_update_slice_refuses_incompatible_units():
    """A time cannot be written into an array of lengths."""
    x = u.Q(jnp.ones(3), "km")
    with pytest.raises(UnitConversionError):
        quax.quaxify(lax.dynamic_update_slice)(x, u.Q(jnp.ones(1), "s"), (0,))


@pytest.mark.parametrize(
    "shift", [lax.shift_left, lax.shift_right_arithmetic, lax.shift_right_logical]
)
@pytest.mark.parametrize(
    "amount",
    [jnp.array([1, 2], jnp.int32), u.Q(jnp.array([1, 2], jnp.int32), ""), 1],
    ids=["array", "quantity", "int"],
)
@pytest.mark.parametrize("unit", ["", "%", "m"])
def test_shift_quantity_keeps_unit(shift, amount, unit):
    """Shifting an int quantity by any amount shifts its stored ints (#952).

    The unit is kept, including a scaled one like ``%``: a shift multiplies or
    divides by ``2**n``, which commutes with the unit's scale.
    """
    x = jnp.array([4, 8], jnp.int32)

    got = quax.quaxify(shift)(u.Q(x, unit), amount)

    assert got.unit == u.unit(unit)
    assert np.array_equal(
        np.asarray(got.value), shift(x, u.ustrip(AllowValue, "", amount))
    )


@pytest.mark.parametrize(
    ("select", "want"),
    [
        (
            lambda q, *_: lax.select_n(
                jnp.array([0, 2]), q, jnp.ones(2), jnp.full(2, 3.0)
            ),
            [0.5, 3.0],
        ),
        (
            lambda q, *_: lax.select_n(
                jnp.array([1, 3]), jnp.ones(2), q, q, jnp.full(2, 3.0)
            ),
            [0.5, 3.0],
        ),
        (
            lambda q, lo, hi: jnp.select([q < lo, q < hi], [q, jnp.ones(2)]),
            [0.5, 1.0],
        ),
    ],
    ids=["select_n-3", "select_n-4", "jnp.select"],
)
def test_select_n_mixed_quantity_and_arrays(select, want):
    """>2 cases mixing quantities and raw arrays select like the 2-case rules (#954).

    As there, a raw case is taken to be in the quantity's unit.
    """
    q = u.Q(jnp.array([0.5, 2.0]), "km")

    got = quax.quaxify(select)(q, u.Q(1.0, "km"), u.Q(3.0, "km"))

    assert got.unit == u.unit("km")
    assert np.array_equal(np.asarray(got.value), want)


_TABLE = jnp.array([10.0, 20.0, 30.0])


def test_gather_array_with_quantity_indices():
    """A plain array indexed by a dimensionless quantity gives a plain array (#953)."""
    idx = u.Q(jnp.array([1, 2], jnp.int32), "")

    got = quax.quaxify(lambda a, i: a[i])(_TABLE, idx)

    assert not isinstance(got, u.quantity.AbstractQuantity)
    assert np.array_equal(np.asarray(got), [20.0, 30.0])


def test_gather_quantity_with_quantity_indices():
    """A quantity indexed by a dimensionless quantity keeps its unit."""
    idx = u.Q(jnp.array([1, 2], jnp.int32), "")

    got = quax.quaxify(lambda a, i: a[i])(u.Q(_TABLE, "m"), idx)

    assert got.unit == u.unit("m")
    assert np.array_equal(np.asarray(got.value), [20.0, 30.0])


@pytest.mark.parametrize(
    "operand", [_TABLE, u.Q(_TABLE, "m")], ids=["array", "quantity"]
)
def test_gather_with_scaled_dimensionless_indices_raises(operand):
    """A ``%`` int index converts to a float in true units, so it is rejected.

    It must never be read in its own unit, which would silently select element
    100 for ``Q(100, "%")``.
    """
    idx = u.Q(jnp.array([100], jnp.int32), "%")
    with pytest.raises(TypeError):
        quax.quaxify(lambda a, i: a[i])(operand, idx)


def test_gather_with_dimensionful_indices_raises():
    """An index with a dimension has no meaning."""
    idx = u.Q(jnp.array([1, 2], jnp.int32), "m")
    with pytest.raises(UnitConversionError):
        quax.quaxify(lambda a, i: a[i])(_TABLE, idx)


def test_bitcast_dimensionless_uses_true_value():
    """Equal dimensionless values bitcast to equal bits, with unit '' (#958)."""
    bitcast = quax.quaxify(lambda q: lax.bitcast_convert_type(q, jnp.int32))

    got = bitcast(u.Q(jnp.array([50.0]), "%"))

    assert got.unit == u.unit("")
    assert np.array_equal(
        np.asarray(got.value), lax.bitcast_convert_type(jnp.array([0.5]), jnp.int32)
    )


_NP_AXES = (np.int64(1),)


@pytest.mark.parametrize(
    ("bind", "want"),
    [
        (
            lambda q: lax.argmax_p.bind(q, axes=_NP_AXES, index_dtype=jnp.int32),
            [1, 0],
        ),
        (
            lambda q: lax.argmin_p.bind(q, axes=_NP_AXES, index_dtype=jnp.int32),
            [0, 1],
        ),
        (lambda q: lax.reduce_prod_p.bind(q, axes=_NP_AXES), [1.0, 3.0]),
    ],
    ids=["argmax", "argmin", "reduce_prod"],
)
def test_numpy_integer_axes(bind, want):
    """JAX can bind axis params as NumPy integers; the rules accept them (#956)."""
    q = u.Q(jnp.array([[0.5, 2.0], [3.0, 1.0]]), "")

    got = quax.quaxify(bind)(q)

    assert np.allclose(np.asarray(u.ustrip(AllowValue, "", got)), want)


@pytest.mark.skipif(not hasattr(lax, "stack_p"), reason="`stack_p` is JAX >= 0.10.1")
@pytest.mark.parametrize(
    ("quantity_first", "unit"),
    # A raw array may only be stacked with a dimensionless quantity.
    [(True, "m"), (False, "")],
    ids=["qq", "vq"],
)
def test_stack_numpy_integer_axis(quantity_first, unit):
    """``stack_p`` accepts a NumPy-integer ``axis`` in both overloads (#956)."""
    a, b = jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0])
    first = u.Q(a, unit) if quantity_first else a
    stack = quax.quaxify(lambda x, y: lax.stack_p.bind(x, y, axis=np.int64(0)))

    got = stack(first, u.Q(b, unit))

    assert got.unit == u.unit(unit)
    assert np.array_equal(np.asarray(got.value), [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize(
    "op",
    [
        jnp.less,
        jnp.less_equal,
        jnp.greater,
        jnp.greater_equal,
        jnp.equal,
        jnp.not_equal,
    ],
)
@pytest.mark.parametrize("quantity_first", [True, False], ids=["qv", "vq"])
def test_compare_scaled_dimensionless_with_raw(op, quantity_first):
    """A raw operand compares to the quantity's true dimensionless value (#965)."""
    q = u.Q(jnp.array([50.0, 50.0, 50.0]), "%")  # == 0.5
    raw = jnp.array([0.25, 0.5, 4.65])
    f = (lambda q: op(q, raw)) if quantity_first else (lambda q: op(raw, q))
    want = op(jnp.full(3, 0.5), raw) if quantity_first else op(raw, jnp.full(3, 0.5))

    got = quax.quaxify(f)(q)

    assert got.unit == u.unit("")
    assert np.array_equal(np.asarray(got.value), want)


def test_signbit_copysign_on_dimensionful_quantity():
    """Sign bit tricks ignore the unit; copysign keeps ``x``'s unit (#973)."""
    q = u.Q(jnp.array([1.5, -2.0]), "m")

    sb = quax.quaxify(jnp.signbit)(q)
    assert sb.unit == u.unit("")
    assert np.array_equal(np.asarray(sb.value), [False, True])

    cs = quax.quaxify(jnp.copysign)(q, u.Q(jnp.array([-1.0, 1.0]), "s"))
    assert cs.unit == u.unit("m")
    assert np.array_equal(np.asarray(cs.value), [-1.5, 2.0])


def test_dimensionful_integer_bits_to_bool_and_logical_shift():
    """Bool cast of dimensionful int bits is a plain array; also for static (#973)."""
    bits = u.Q(jnp.array([1, 0]), "m")
    got = quax.quaxify(lambda q: lax.convert_element_type(q, jnp.bool_))(bits)
    assert got.unit == u.unit("")
    assert np.array_equal(np.asarray(got.value), [True, False])

    static = u.StaticQuantity(np.array([1, 0]), "m")
    got = quax.quaxify(lambda q: lax.convert_element_type(q, jnp.bool_))(static)
    assert got.unit == u.unit("")
    assert np.array_equal(np.asarray(got.value), [True, False])

    shifted = quax.quaxify(lambda q: lax.shift_right_logical(q, 1))(
        u.Q(jnp.array([4, 8]), "m")
    )
    assert shifted.unit == u.unit("m")
    assert np.array_equal(np.asarray(shifted.value), [2, 4])


_RAW_CMP = {
    "Q == x": qnp.equal,
    "x == Q": lambda q, x: qnp.equal(x, q),
    "Q != x": qnp.not_equal,
    "x != Q": lambda q, x: qnp.not_equal(x, q),
    "Q < x": qnp.less,
    "x < Q": lambda q, x: qnp.less(x, q),
    "Q <= x": qnp.less_equal,
    "x <= Q": lambda q, x: qnp.less_equal(x, q),
    "Q > x": qnp.greater,
    "x > Q": lambda q, x: qnp.greater(x, q),
    "Q >= x": qnp.greater_equal,
    "x >= Q": lambda q, x: qnp.greater_equal(x, q),
}


@pytest.mark.parametrize("form", list(_RAW_CMP))
@pytest.mark.parametrize("raw", [jnp.inf, -jnp.inf, 0.0], ids=["inf", "-inf", "0"])
def test_compare_dimensionful_with_unit_independent_raw(form, raw):
    """Every comparison accepts 0 and ±inf against a dimensionful quantity.

    Both are unit-independent, so all forms must agree with plain arrays
    (#978 for ``==``/``!=``; the ordering comparisons likewise).
    """
    v = jnp.array([1.0, raw])
    raw = jnp.asarray(raw)
    want = _RAW_CMP[form](v, raw)

    got = _RAW_CMP[form](u.Q(v, "m"), raw)

    assert np.array_equal(np.asarray(got.value), np.asarray(want))


@pytest.mark.parametrize("form", list(_RAW_CMP))
@pytest.mark.parametrize("raw", [jnp.inf, -jnp.inf, 0.0], ids=["inf", "-inf", "0"])
def test_compare_unit_independent_raw_under_compile_time_eval(form, raw):
    """0 and ±inf are still accepted inside ``jax.ensure_compile_time_eval``.

    There JAX runs the ``pure_callback`` in an untaken ``lax.cond`` branch,
    so an ``eqx.error_if`` with a False predicate raised anyway. NumPyro runs
    its constraint checks (``x != inf``) in this context.
    """
    v = jnp.array([1.0, raw])
    raw = jnp.asarray(raw)
    want = _RAW_CMP[form](v, raw)

    with jax.ensure_compile_time_eval():
        got = _RAW_CMP[form](u.Q(v, "m"), raw)

    assert np.array_equal(np.asarray(got.value), np.asarray(want))


@pytest.mark.parametrize("form", list(_RAW_CMP))
def test_compare_finite_raw_under_compile_time_eval_raises(form):
    """A nonzero finite raw number is still refused inside compile-time eval."""
    with (
        jax.ensure_compile_time_eval(),
        pytest.raises(eqx.EquinoxRuntimeError, match="Cannot compare"),
    ):
        _RAW_CMP[form](u.Q(jnp.array([1.0, 2.0]), "m"), jnp.asarray(2.0))


def test_compare_convertible_quantities_under_compile_time_eval():
    """Quantity-vs-Quantity comparisons work inside compile-time eval."""
    with jax.ensure_compile_time_eval():
        got = qnp.less(u.Q(1.0, "km"), u.Q(2000.0, "m"))

    assert bool(got.value)


@pytest.mark.parametrize("form", list(_RAW_CMP))
def test_compare_dimensionful_with_mixed_zero_and_inf_raw(form):
    """A raw array mixing 0 and ±inf is accepted: each element is unit-independent."""
    v = jnp.array([0.0, jnp.inf, -jnp.inf, 1.0])
    raw = jnp.array([0.0, jnp.inf, -jnp.inf, jnp.inf])

    got = _RAW_CMP[form](u.Q(v, "m"), raw)

    assert np.array_equal(np.asarray(got.value), np.asarray(_RAW_CMP[form](v, raw)))


@pytest.mark.parametrize("form", list(_RAW_CMP))
def test_compare_dimensionful_with_finite_raw_raises(form):
    """A nonzero finite raw number depends on the unit, so it is still refused."""
    with pytest.raises(eqx.EquinoxRuntimeError, match="Cannot compare"):
        _RAW_CMP[form](u.Q(jnp.array([1.0, 2.0]), "m"), jnp.asarray(2.0))


_FLOATS = jnp.array([1.5, -2.0, 1000.0])


@pytest.mark.parametrize("unit", ["m", ""])
def test_spacing_keeps_unit(unit):
    """``spacing`` (``nextafter`` toward inf) works and keeps the unit (#973)."""
    got = quax.quaxify(jnp.spacing)(u.Q(_FLOATS, unit))

    assert got.unit == u.unit(unit)
    assert np.array_equal(np.asarray(got.value), np.asarray(jnp.spacing(_FLOATS)))


@pytest.mark.parametrize("unit", ["m", ""])
def test_quaxed_spacing_keeps_unit(unit):
    """``quaxed.numpy.spacing`` works on a quantity (quaxed>=0.10.6 quaxifies it)."""
    got = qnp.spacing(u.Q(_FLOATS, unit))

    assert got.unit == u.unit(unit)
    assert np.array_equal(np.asarray(got.value), np.asarray(jnp.spacing(_FLOATS)))


@pytest.mark.parametrize("target", [jnp.inf, -jnp.inf], ids=["inf", "-inf"])
def test_nextafter_dimensionful_toward_raw_inf(target):
    """Stepping toward ±inf is unit-independent, so it is allowed (#973)."""
    got = quax.quaxify(lambda q: lax.nextafter(q, jnp.full_like(_FLOATS, target)))(
        u.Q(_FLOATS, "m")
    )

    assert got.unit == u.unit("m")
    assert np.array_equal(
        np.asarray(got.value),
        np.asarray(lax.nextafter(_FLOATS, jnp.full_like(_FLOATS, target))),
    )


def test_nextafter_scaled_dimensionless_toward_raw():
    """A raw target is dimensionless: 1.0 is 100% in the quantity's own unit."""
    x = jnp.array([50.0])

    got = quax.quaxify(lambda q: lax.nextafter(q, jnp.array([1.0])))(u.Q(x, "%"))

    assert got.unit == u.unit("%")
    assert np.array_equal(
        np.asarray(got.value), np.asarray(lax.nextafter(x, jnp.array([100.0])))
    )


def test_nextafter_dimensionful_toward_finite_raw_raises():
    """A finite raw target's direction depends on the unit, so it is refused."""
    with pytest.raises(eqx.EquinoxRuntimeError, match="nextafter"):
        quax.quaxify(lambda q: lax.nextafter(q, jnp.full_like(_FLOATS, 2.0)))(
            u.Q(_FLOATS, "m")
        )


@pytest.mark.skipif(JAX_VERSION < (0, 12, 0), reason="`polynomial_p`: JAX 0.12.0")
def test_polynomial_converts_each_coefficient():
    """Coefficient ``k`` is converted to the result unit over ``x``'s unit**k."""
    polynomial = quax.quaxify(lax.polynomial)
    got = polynomial(u.Q(1.0, "min"), [u.Q(3.0, "m"), u.Q(2.0, "m/s")])
    assert got.unit == u.unit("m")
    assert np.isclose(np.asarray(got.value), 123.0)

    # Raw `x`: every coefficient shares the result unit.
    got = qnp.polyval(u.Q([2.0, 3.0], "km"), 1.0)
    assert got.unit == u.unit("km")
    assert np.isclose(np.asarray(got.value), 5.0)

    with pytest.raises(UnitConversionError):
        polynomial(u.Q(1.0, "s"), [u.Q(3.0, "m"), u.Q(2.0, "m")])


@pytest.mark.skipif(JAX_VERSION < (0, 12, 0), reason="`polynomial_p`: JAX 0.12.0")
def test_polynomial_promotes_after_unit_conversion():
    """Converted coefficients can be float; an int ``x`` must not truncate them."""
    got = qnp.polyval(u.Q([1, 1], ""), u.Q(50, "%"))
    assert np.isclose(np.asarray(got.value), 1.5)

    polynomial = quax.quaxify(lax.polynomial)
    got = polynomial(u.Q(1, "s"), [u.Q(0, "m"), u.Q(1, "m/min")])
    assert got.unit == u.unit("m")
    assert np.isclose(np.asarray(got.value), 1 / 60)


@pytest.mark.skipif(JAX_VERSION < (0, 12, 0), reason="`polynomial_p`: JAX 0.12.0")
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_polynomial_static_constant_term_gives_quantity(jit):
    """A `StaticQuantity` constant term gives a `Quantity`, also under `jit`."""
    polynomial = quax.quaxify(lax.polynomial)
    if jit:
        polynomial = jax.jit(polynomial)
    got = polynomial(u.Q(2.0, "m"), [u.StaticQuantity(1.0, "m2"), u.Q(1.0, "m")])
    assert type(got) is u.Q
    assert got.unit == u.unit("m2")
    assert np.isclose(np.asarray(got.value), 3.0)


@pytest.mark.parametrize("fn", [lax.tanh, lax.asin, lax.acos, lax.atanh])
def test_trig_jvp_inside_quaxify(fn):
    """These JVPs use `one_minus_square_p` since JAX 0.11.2."""
    got = quax.quaxify(jax.grad(fn))(u.Q(0.5, ""))
    assert got.unit == u.unit("")
    assert np.isclose(np.asarray(got.value), jax.grad(fn)(0.5))


def _scan_sum(init, xs):
    return lax.scan(lambda c, x: (c + x, None), init, xs)[0]


def _scan_sum_squares(init, xs):
    return lax.scan(lambda c, x: (c + x * x, None), init, xs)[0]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("fn", "unit", "want"),
    [
        (_scan_sum, "m", 6.0),
        (_scan_sum, "km", 6e-3),
        (_scan_sum_squares, "m2", 14.0),
    ],
)
def test_scan_from_a_quantity_over_quantities_keeps_units(fn, unit, want, jit):
    """The carry's unit was dropped, and the loop ran on bare numbers."""
    f = quax.quaxify(jax.jit(fn) if jit else fn)
    got = f(u.Q(0.0, unit), u.Q(jnp.asarray([1.0, 2.0, 3.0]), "m"))
    assert isinstance(got, u.Q)
    assert got.unit == u.unit(unit)
    assert np.isclose(np.asarray(got.value), want)


def test_scan_checks_units_inside_the_body():
    """``m + m2`` in the body ran on bare numbers and gave a plain array."""
    with pytest.raises(UnitConversionError):
        quax.quaxify(_scan_sum_squares)(u.Q(0.0, "m"), u.Q(jnp.arange(3.0), "m"))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("cls", [u.Q, u.Angle])
@pytest.mark.parametrize(
    ("step", "power", "want"),
    [
        (lambda c, x: (x, c), 1, [0.0, 1.0, 2.0]),
        (lambda c, x: (x, c * x), 2, [0.0, 2.0, 6.0]),
        (lambda c, x: (x, c * c), 2, [0.0, 1.0, 4.0]),
    ],
    ids=["previous", "times_previous", "previous_squared"],
)
def test_scan_from_a_plain_carry_gives_its_outputs_units(step, power, want, cls, jit):
    """The body saw a plain carry, so outputs made from it had the wrong unit."""

    def fn(xs):
        return lax.scan(step, 0.0, xs)

    f = quax.quaxify(jax.jit(fn) if jit else fn)
    last, ys = f(cls(jnp.asarray([1.0, 2.0, 3.0]), "rad"))
    assert isinstance(last, cls)
    assert last.unit == u.unit("rad")
    assert ys.unit == u.unit("rad") ** power
    np.testing.assert_allclose(np.asarray(ys.value), want)


def test_scan_from_a_plain_carry_adopts_the_unit():
    """A plain start is in the carry's unit, like a plain branch of `jnp.where`."""
    fn = lambda xs: lax.scan(lambda c, x: (x, c), 5.0, xs)[1]
    got = quax.quaxify(fn)(u.Q(jnp.asarray([1.0, 2.0]), "km"))
    assert got.unit == u.unit("km")
    np.testing.assert_array_equal(np.asarray(got.value), [5.0, 1.0])


def _fill_set(xs):
    return lax.fori_loop(0, 3, lambda i, b: b.at[i].set(xs[i]), jnp.zeros(3))


def _fill_slice(xs):
    def body(i, b):
        return lax.dynamic_update_slice(b, xs[i][None], (i,))

    return lax.fori_loop(0, 3, body, jnp.zeros(3))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("cls", [u.Q, u.Angle])
@pytest.mark.parametrize("fn", [_fill_set, _fill_slice], ids=["set", "slice"])
def test_filling_a_plain_buffer_in_a_loop_gives_it_the_unit(fn, cls, jit):
    """A `jnp.zeros` buffer takes the unit of the quantities written into it."""
    f = quax.quaxify(jax.jit(fn) if jit else fn)
    got = f(cls(jnp.asarray([1.0, 2.0, 3.0]), "rad"))
    assert isinstance(got, cls)
    assert got.unit == u.unit("rad")
    np.testing.assert_array_equal(np.asarray(got.value), [1.0, 2.0, 3.0])


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_scatter_converts_the_updates(jit):
    """``x.at[i].set(y)`` writes ``y`` in the unit of ``x``."""
    fn = lambda x, y: x.at[1].set(y)
    f = quax.quaxify(jax.jit(fn) if jit else fn)
    x = u.Q(jnp.asarray([1.0, 2.0, 3.0]), "km")
    got = f(x, u.Q(500.0, "m"))
    assert got.unit == u.unit("km")
    np.testing.assert_allclose(np.asarray(got.value), [1.0, 0.5, 3.0])
    with pytest.raises(UnitConversionError):
        f(x, u.Q(500.0, "s"))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    "fn",
    [
        lambda q: jnp.where(jnp.asarray([True, True, False]), q, 0.0),
        jnp.ones(3).at[:].set,
        lambda q: lax.dynamic_update_slice(jnp.ones(3), q, (0,)),
    ],
    ids=["where", "set", "slice"],
)
def test_static_quantity_with_a_plain_array_gives_a_quantity(fn, jit):
    """The result may be traced, which a `StaticQuantity` cannot hold."""
    q = u.StaticQuantity([1.0, 2.0, 0.0], "m")
    f = quax.quaxify(fn)
    got = (jax.jit(f) if jit else f)(q)
    assert type(got) is u.Q
    assert got.unit == u.unit("m")
    np.testing.assert_array_equal(np.asarray(got.value), [1.0, 2.0, 0.0])


def test_scatter_refuses_a_unit_per_entry():
    """Entries would move without their units; `unxts.linalg` has such a class."""
    q = u.Q._mk(value=jnp.ones(2), unit=(u.unit("m"), u.unit("s")))
    with pytest.raises(NotImplementedError, match="a unit for each entry"):
        quax.quaxify(jnp.zeros(2).at[::-1].set)(q)


@pytest.mark.parametrize("method", ["scan", "scan_unrolled", "sort", "compare_all"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_converts_units(method, side):
    """``searchsorted`` compares with ``lt_to`` and ``le_to``, and a unit each."""
    edges = jnp.asarray([0.0, 1.0, 2.0])
    x = jnp.asarray([-1.0, 0.0, 0.5, 1.0, 3.0])

    def f(a, v):
        return jnp.searchsorted(a, v, side=side, method=method)

    got = quax.quaxify(f)(u.Q(edges, "km"), u.Q(1000 * x, "m"))
    np.testing.assert_array_equal(
        np.asarray(u.ustrip(AllowValue, "", got)), f(edges, x)
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted_refuses_incompatible_units(side):
    """Lengths cannot be sorted into times."""
    with pytest.raises(Exception, match=r"Cannot compare|not convertible"):
        qnp.searchsorted(u.Q(jnp.arange(3.0), "s"), u.Q(1.0, "m"), side=side)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("unit", ["", "%"])
@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x + (1 + 2j),
        lambda x: (1 + 2j) - x,
        lambda x: lax.complex(x, jnp.ones_like(x.real) * 2),
        lambda x: lax.complex(jnp.float32(2), x),
    ],
    ids=["add", "rsub", "imag_array", "real_array"],
)
def test_complex_from_a_quantity_and_an_array(fn, unit, jit):
    """Real-with-complex arithmetic builds `complex_p` from one part of each."""
    f = quax.quaxify(jax.jit(fn) if jit else fn)
    got = f(u.Q(0.5, "").uconvert(unit))
    assert got.unit == u.unit("")
    assert np.isclose(np.asarray(got.value), fn(jnp.float32(0.5)))


@pytest.mark.parametrize(
    "args", [(u.Q(1.0, "m"), 2.0), (2.0, u.Q(1.0, "m"))], ids=["qv", "vq"]
)
def test_complex_refuses_a_dimensionful_quantity_with_an_array(args):
    """A length and a bare number are not two parts of one complex number."""
    with pytest.raises(UnitConversionError):
        quax.quaxify(lax.complex)(*args)


@pytest.mark.skipif(JAX_VERSION < (0, 12, 1), reason="`sinpi_p`: JAX 0.12.1")
@pytest.mark.parametrize("cls", [u.Q, u.Angle])
@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
def test_trigpi_reads_its_operand_like_trig(name, cls):
    """``sinpi(x)`` is ``sin(pi * x)`` with the same unit handling."""
    x = cls(20.0, "deg")
    got = quax.quaxify(getattr(lax, f"{name}pi"))(x)
    assert type(got) is u.Q
    assert got.unit == u.unit("")
    want = quax.quaxify(getattr(lax, name))(jnp.pi * x)
    assert np.isclose(np.asarray(got.value), np.asarray(want.value))


@pytest.mark.skipif(JAX_VERSION < (0, 12, 1), reason="`sinpi_p`: JAX 0.12.1")
def test_sinpi_refuses_a_length():
    """Only angles and dimensionless quantities have a sine."""
    with pytest.raises(UnitConversionError):
        quax.quaxify(lax.sinpi)(u.Q(1.0, "m"))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("q", [u.Q(25.0, "%"), u.Q(250.0, "m/km")], ids=str)
def test_sinc_scaled_dimensionless(q, jit):
    """JAX 0.12's `jnp.sinc` rounds its stored value, so it must get true units."""
    sinc = jax.jit(qnp.sinc) if jit else qnp.sinc
    got = sinc(q)
    assert np.isclose(np.asarray(u.ustrip("", got)), jnp.sinc(0.25))


def test_round_scaled_dimensionless_keeps_unit():
    """Only `jnp.sinc` converts to true units; `round` rounds the stored value."""
    got = qnp.round(u.Q(25.4, "%"))
    assert got.unit == u.unit("%")
    assert np.isclose(np.asarray(got.value), 25.0)
