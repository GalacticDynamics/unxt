"""Results that used to have a wrong value or unit, or to raise by mistake."""

import operator

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.units import UnitConversionError, km

import quaxed.lax as qlax
import quaxed.numpy as qnp
import quaxed.scipy.special as qsp

import unxt as u
from unxt._src.quantity import register_ufuncs

M = u.Q([1.0, 2.0, 3.0], "m")


@pytest.mark.parametrize(
    ("func", "exp"),
    [
        (lambda p: 2.0**p, 2**0.5),
        (lambda p: qsp.betainc(1.0, 1.0, p), 0.5),
        (lambda p: qsp.zeta(p + 1.5, 1.0), np.pi**2 / 6),
    ],
    ids=["pow", "betainc", "zeta"],
)
def test_a_percentage_gives_a_plain_dimensionless_result(func, exp):
    got = func(u.Q(50.0, "%"))
    assert got.unit == u.unit("")
    assert float(got.ustrip("")) == pytest.approx(exp, rel=1e-5)


def test_fft_is_linear_in_the_unit():
    """Scaling before or after the transform gives the same quantity."""
    dt = u.Q(2.0, "s")
    before, after = qnp.fft.fft(dt * M), dt * qnp.fft.fft(M)
    assert before.unit == after.unit == u.unit("m s")
    np.testing.assert_allclose(before.value, after.value)
    assert qnp.fft.ifft(qnp.fft.fft(M)).unit == u.unit("m")


@pytest.mark.parametrize(
    "func", [lambda q: qlax.cumlogsumexp(q, axis=0), lambda q: qsp.zeta(q, 1.0)]
)
def test_functions_that_need_a_dimensionless_operand(func):
    with pytest.raises(UnitConversionError):
        func(M)


# =============================================================================
# NumPy functions


def test_numpy_linalg_functions_use_their_own_submodule():
    """``np.linalg.trace`` acts on the last two axes, ``np.trace`` on the first."""
    x = np.arange(18.0).reshape(2, 3, 3)
    q = u.Q(x, "m")
    np.testing.assert_allclose(np.linalg.trace(q).value, np.linalg.trace(x))
    np.testing.assert_allclose(np.linalg.diagonal(q).value, np.linalg.diagonal(x))
    np.testing.assert_allclose(np.trace(q).value, np.trace(x))
    assert np.linalg.norm(u.Q([3.0, 4.0], "m")).unit == u.unit("m")
    assert np.fft.fft(M).unit == u.unit("m")


def test_a_numpy_function_that_jax_lacks_raises_type_error():
    with pytest.raises(TypeError, match="no implementation found"):
        np.busday_count(M, M)


# =============================================================================
# Integers in different units


@pytest.mark.parametrize(
    ("func", "exp"),
    [
        (qnp.maximum, 1000),
        (qnp.minimum, 5),
        (lambda a, b: qnp.clip(a, a, b), 5),
        (lambda a, b: qnp.concatenate([a[None], b[None]]), [5, 1000]),
        (lambda a, b: qnp.stack([a, b]), [5, 1000]),
        (lambda a, b: b // a, 200),
        (lambda a, b: -b // (3 * a), -67),
        (lambda a, b: b % (3 * a), 10),
    ],
    ids=[
        "maximum",
        "minimum",
        "clip",
        "concatenate",
        "stack",
        "div",
        "negative",
        "mod",
    ],
)
def test_integers_in_different_units(func, exp):
    got = func(u.Q(5, "m"), u.Q(1, "km"))
    got = got.ustrip("" if got.unit.is_equivalent("") else "m")
    np.testing.assert_allclose(got, exp, rtol=1e-5)


def test_static_integers_in_different_units():
    ratio = qlax.div(u.StaticQuantity(1, "km"), u.StaticQuantity(5, "m"))
    assert ratio == u.StaticQuantity(200, "")


# =============================================================================
# Angles


@pytest.mark.parametrize(
    ("func", "unit"),
    [
        (qnp.square, "deg2"),
        (qnp.var, "deg2"),
        (qnp.std, "deg"),
        (qlax.rsqrt, "deg(-1/2)"),
        (lambda a: a ** u.Q(2, ""), "deg2"),
        (qnp.fft.fft, "deg"),
    ],
    ids=["square", "var", "std", "rsqrt", "pow", "fft"],
)
def test_functions_of_an_angle(func, unit):
    angle = u.Angle([1.0, 2.0, 4.0], "deg")
    got, exp = func(angle), func(u.Q(angle.value, "deg"))
    assert got.unit == exp.unit == u.unit(unit)
    np.testing.assert_allclose(got.value, exp.value)


# =============================================================================
# Updates and unit systems


def test_at_subtract():
    got = M.at[1].subtract(u.Q(100.0, "cm"))
    np.testing.assert_allclose(got.ustrip("m"), [1, 1, 3])
    with pytest.raises(UnitConversionError):
        M.at[1].subtract(u.Q(1.0, "s"))


def test_derived_units_are_cached():
    usys = u.unitsystem("m", "s", "kg", "rad")
    assert usys["speed"] is usys["speed"]
    assert u.unitsystem("km", "s", "kg", "rad")["speed"] == u.unit("km / s")


# =============================================================================
# Static quantities

BIG = 2**40


def static(value, unit="m"):
    return u.StaticQuantity(np.int64(value), unit)


@pytest.mark.skipif(jax.config.jax_enable_x64, reason="JAX keeps 64 bits itself")
@pytest.mark.parametrize(
    ("func", "exp"),
    [
        (lambda q: -q, -BIG),
        (abs, BIG),
        (lambda q: q + static(5), BIG + 5),
        (lambda q: q - static(5), BIG - 5),
        (lambda q: q * 2, 2 * BIG),
        (lambda q: 2 * q, 2 * BIG),
        (lambda q: qnp.minimum(q, static(2 * BIG)), BIG),
        (lambda q: qnp.square(q / static(2**20, "")), 2**40),
        (lambda q: q * static(1, "1 / m") + 5, BIG + 5),
        (lambda q: 5 - q * static(1, "1 / m"), 5 - BIG),
    ],
)
def test_static_values_keep_64_bits(func, exp):
    got = func(static(BIG))
    assert isinstance(got, u.StaticQuantity)
    assert int(got.value.array) == exp


FINE = 1 + 2.0**-40  # 1 in 32 bits
ODD = 2**40 + 1  # 2**40 in float32, and 1 in int32
OPERATORS = {
    np.add: operator.add,
    np.subtract: operator.sub,
    np.multiply: operator.mul,
    np.divide: operator.truediv,
}
needs_x32 = pytest.mark.skipif(
    jax.config.jax_enable_x64, reason="JAX keeps 64 bits itself"
)


def _static(value, unit="m"):
    return u.StaticQuantity(np.array([value, value]), unit)


@needs_x32
@pytest.mark.parametrize("func", [np.add, np.subtract, np.multiply, np.divide])
@pytest.mark.parametrize("value", [np.array([1.1, 3.3]), np.array([ODD, 3])], ids=str)
@pytest.mark.parametrize(
    "other",
    [
        3,
        0.1,
        True,
        0.1 + 0.3j,
        np.float64(0.1),
        np.float32(0.1),
        np.int64(ODD),
        np.array([0.1, 0.7]),
        np.array([2, 5], np.int8),
    ],
    ids=repr,
)
def test_arithmetic_with_a_plain_number_is_that_of_numpy(func, value, other):
    """Exactly, so `other` keeps its 64 bits too."""
    op = OPERATORS[func]
    unit = "" if func in (np.add, np.subtract) else "m"
    q = u.StaticQuantity(value, unit)
    for got, exp in (
        (op(q, other), func(value, other)),
        (op(other, q), func(other, value)),
        (func(q, other), func(value, other)),
        (func(other, q), func(other, value)),
    ):
        assert isinstance(got, u.StaticQuantity)
        assert got.dtype == exp.dtype
        assert np.array_equal(got.value.array, exp)
    assert op(q, other).unit == u.unit(unit)
    assert op(other, q).unit == u.unit("1 / m" if func is np.divide else unit)


@needs_x32
def test_a_sum_with_a_plain_number_needs_a_dimensionless_quantity():
    got = _static(FINE, "km / m") + 0.1
    assert got.unit == u.unit("")
    assert np.all(got.value.array == 1000 * FINE + 0.1)
    for func in (operator.add, operator.sub):
        for args in ((_static(1.0), 0.1), (0.1, _static(1.0))):
            with pytest.raises(UnitConversionError):
                func(*args)


@needs_x32
@pytest.mark.parametrize(
    ("func", "value", "exp"),
    [
        (np.max, FINE, FINE),
        (np.min, FINE, FINE),
        (np.mean, FINE, FINE),
        (np.mean, ODD, float(ODD)),
        (lambda q: np.sum(q, axis=0, keepdims=True), FINE, 2 * FINE),
        (lambda q: np.sum(q, 0), FINE, 2 * FINE),
        (lambda q: np.concatenate([q, q])[3], FINE, FINE),
        (
            lambda q: np.concatenate((q, _static(FINE, "km")), axis=0)[3],
            FINE,
            1000 * FINE,
        ),
    ],
)
def test_numpy_functions_keep_64_bits(func, value, exp):
    got = func(_static(value))
    assert isinstance(got, u.StaticQuantity)
    assert got.dtype == np.float64
    assert np.all(got.value.array == exp)


@needs_x32
@pytest.mark.parametrize(
    "func",
    [
        np.median,
        np.argmax,
        np.isinf,
        np.nansum,
        lambda q: np.clip(q, q[0], q[1]),
        lambda q: np.where(np.array([True, False]), q, q),
        lambda q: np.sum(q, where=np.array([True, False])),
        lambda q: np.multiply(q, 2.0),
        np.sum,
    ],
)
def test_a_numpy_function_leaves_jax_in_32_bits(func):
    """Nothing in 64 bits escapes into JAX, now or in a later use of `q`."""
    q = _static(FINE)
    got = func(q)
    if not isinstance(got, u.StaticQuantity):
        assert got.dtype in (np.float32, np.int32, bool)
    assert jnp.asarray(q.value.array).dtype == np.float32
    for later in (q * jnp.ones(2), q / jnp.ones(2), q + u.Q(jnp.ones(2), "m")):
        assert later.dtype == np.float32


@pytest.mark.parametrize("func", [np.sum, np.max])
def test_a_bare_start_value_of_a_reduction_is_refused(func):
    with pytest.raises(UnitConversionError):
        func(_static(FINE), initial=9.0)


def test_other_ufunc_arguments_and_methods_are_not_ignored():
    q = _static(1.0)
    assert np.add.reduce(q).unit == u.unit("m")
    for kw in ({"out": np.zeros(2)}, {"where": np.array([True, False])}):
        with pytest.raises(NotImplementedError):
            np.multiply(q, 2.0, **kw)


@pytest.mark.skipif(
    np.dtype(np.longdouble) == np.float64, reason="long double is float64"
)
def test_a_long_double_operand_is_refused():
    with pytest.raises((TypeError, ValueError), match=r"float128|longdouble"):
        _static(1.0) * np.longdouble(2)


def test_an_argmax_of_a_static_quantity_is_an_index():
    assert jnp.arange(5)[np.argmax(_static(FINE))] == 0


def test_a_registered_ufunc_handler_goes_first(monkeypatch):
    monkeypatch.setitem(
        register_ufuncs._UFUNC_REGISTRY, np.multiply, lambda *_, **__: "handler"
    )
    q = _static(1.0)
    assert np.multiply(q, 2.0) == "handler"
    assert np.ones(2) * q == "handler"


@pytest.mark.parametrize("dtype", ["uint64", "complex128"])
def test_every_wide_dtype_keeps_64_bits(dtype):
    q = u.StaticQuantity(np.array([2**40 + 1, 3], dtype=dtype), "m")
    for got in (q * np.array(3, dtype=dtype), np.max(q) * np.array(3, dtype=dtype)):
        assert got.value.array.dtype == dtype
        assert got.value.array.flat[0] == (2**40 + 1) * 3


@needs_x32
def test_a_32_bit_static_quantity_stays_32_bit():
    q = u.StaticQuantity(np.array([1.0, 2.0], dtype=np.float32), "m")
    for got in (2.0 * q, q / 2, np.sum(q), np.concatenate([q, q])):
        assert got.dtype == np.float32


@needs_x32
def test_a_jax_operand_leaves_the_precision_to_jax():
    q, x = _static(FINE), u.Q(jnp.ones(2), "m")
    for got in (q + x, np.concatenate([q, x]), np.multiply(q, jnp.ones(2))):
        assert got.dtype == np.float32


def test_a_foreign_quantity_keeps_its_unit():
    got = _static(1.0) * (np.ones(2) * km)
    assert u.unit_of(got) == u.unit("m km")


def test_a_numpy_function_checks_the_units():
    with pytest.raises(UnitConversionError):
        np.concatenate([_static(1.0), _static(1.0, "s")])


@pytest.mark.skipif(jax.config.jax_enable_x64, reason="the traced x has 32 bits")
def test_static_times_a_python_number_under_jit():
    q = u.StaticQuantity(np.array([1.0, 2.0]), "m")
    got = jax.jit(lambda x: x * u.ustrip("m", 2.0 * q))(jnp.ones(2))
    assert np.array_equal(got, [2.0, 4.0])


@pytest.mark.parametrize(
    ("func", "exp"),
    [
        (lambda a, b: a < b, False),
        (lambda a, b: a <= b, False),
        (lambda a, b: a > b, True),
        (lambda a, b: a >= b, True),
        (qnp.equal, False),
        (qnp.not_equal, True),
    ],
)
def test_static_comparisons_keep_64_bits(func, exp):
    assert bool(func(static(BIG), static(5))) is exp
    # Equal in their lowest 32 bits.
    assert bool(func(static(BIG), static(0))) is exp


def test_static_value_operators_keep_64_bits():
    a, b = u.quantity.StaticValue(np.int64(BIG)), u.quantity.StaticValue(np.int64(1))
    assert int((a + b).array) == BIG + 1
    assert int((a - b).array) == BIG - 1


@pytest.mark.parametrize(
    ("value", "exp"), [(0.0, False), (1.0, True), ([0.0], False), ([2.0], True)]
)
def test_static_truth_value(value, exp):
    assert bool(u.StaticQuantity(value, "m")) is exp
    assert bool(u.Q(value, "m")) is exp


@pytest.mark.parametrize(
    ("a", "b"), [(1, 1.0), (0.0, -0.0), (np.float32(1), np.float64(1))]
)
def test_static_quantities_that_hash_apart_are_unequal(a, b):
    qa, qb = u.StaticQuantity(a, "m"), u.StaticQuantity(b, "m")
    assert qa != qb
    assert len({qa, qb}) == 2


def test_a_static_nan_compiles_once():
    traces = []

    def func(q):
        traces.append(q)
        return jnp.zeros(())

    jitted = jax.jit(func, static_argnums=0)
    for _ in range(3):
        jitted(u.StaticQuantity(np.nan, "m"))
    assert len(traces) == 1


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("x", "y"),
    [
        (u.Q(5.0, "km"), u.Q(300.0, "m")),
        (u.Q(-5.0, "km"), u.Q(300.0, "m")),
        (u.Q(5000.0, "m"), u.Q(0.3, "km")),
        (u.Q(jnp.array([5.0, -7.0]), "km"), u.Q(-300.0, "m")),
        (u.Angle(5.0, "rad"), u.Angle(10.0, "deg")),
    ],
    ids=["positive", "negative", "small-unit", "array", "angle"],
)
def test_floor_division_of_floats_in_different_units(x, y, wrap):
    check_floor_division(x, y, wrap)


def test_floor_division_of_static_floats_in_different_units():
    """Not under `jax.jit`, where a `StaticQuantity` cannot hold the result."""
    x, y = u.StaticQuantity(5.0, "km"), u.StaticQuantity(300.0, "m")
    check_floor_division(x, y, lambda f: f)


def check_floor_division(x, y, wrap):
    """The quotient is a whole number, and the parts make up ``x`` again."""
    base = "rad" if x.unit == u.unit("rad") else "m"
    exp = np.floor(np.asarray(u.ustrip(base, x)) / np.asarray(u.ustrip(base, y)))
    for got in (
        wrap(operator.floordiv)(x, y),
        wrap(qnp.floor_divide)(x, y),
        wrap(divmod)(x, y)[0],
        wrap(lambda a, b: qnp.floor(a / b))(x, y),
    ):
        assert got.unit == u.unit("")
        np.testing.assert_allclose(got.value, exp)
    quotient, rest = divmod(x, y)
    np.testing.assert_allclose(
        u.ustrip(base, quotient * y + rest), u.ustrip(base, x), rtol=1e-5
    )


def test_rounding_keeps_a_chosen_unit():
    """Only a ratio is reduced. Percent and lengths are rounded as they are."""
    for unit in ("%", "m", "km / s"):
        got = qnp.round(u.Q(12.3, unit))
        assert got.unit == u.unit(unit)
        np.testing.assert_allclose(got.value, 12)
    got = qnp.ceil(u.Q(5.0, "km") / u.Q(300.0, "m"))
    assert got.unit == u.unit("")
    np.testing.assert_allclose(got.value, 17)


UPDATES = [
    pytest.param(lambda x, y: x.at[0].set(y), id="at-set"),
    pytest.param(lambda x, y: x.at[0].add(y), id="at-add"),
    pytest.param(lambda x, y: qnp.asarray(x).at[0].set(y), id="quaxed-at-set"),
    pytest.param(
        lambda x, y: qlax.scatter(x, *SCATTER_0, y[None], DNUMS), id="scatter"
    ),
    pytest.param(
        lambda x, y: qlax.scatter_add(x, *SCATTER_0, y[None], DNUMS), id="scatter-add"
    ),
]
SCATTER_0 = (jnp.array([[0]]),)
DNUMS = jax.lax.ScatterDimensionNumbers((), (0,), (0,))


@pytest.mark.parametrize("update", UPDATES)
def test_integer_update_that_does_not_fit_raises(update):
    x = u.Q(jnp.array([0, 2]), "km")
    with pytest.raises(ValueError, match="cannot hold this update in 'm' exactly"):
        update(x, u.Q(jnp.array(1500), "m"))


@pytest.mark.parametrize("update", UPDATES)
@pytest.mark.parametrize("value", [2000, 2000.0])
def test_integer_update_of_unknown_value_raises_when_jit_compiles(update, value):
    """A check at run time would need a callback, which `jax.export` rejects."""
    x, y = u.Q(jnp.array([0, 2]), "km"), u.Q(jnp.array(value), "m")
    with pytest.raises(TypeError, match=r"not known under `jax\.jit`"):
        jax.jit(update)(x, y)


def test_integer_update_by_a_constant_is_checked_when_jit_compiles():
    x = u.Q(jnp.array([0, 2]), "km")
    got = jax.jit(lambda x: x.at[0].set(u.Q(2000, "m")))(x)
    np.testing.assert_array_equal(got.value, [2, 2])
    with pytest.raises(ValueError, match="exactly"):
        jax.jit(lambda x: x.at[0].set(u.Q(1500, "m")))(x)


@pytest.mark.parametrize("update", UPDATES)
@pytest.mark.parametrize(
    ("value", "unit_y", "unit_x", "exp"),
    [
        (2000, "m", "km", 2),
        (-2000, "m", "km", -2),
        (36, "km / h", "m / s", 10),  # a factor of 5 / 18
        (3_000_000, "mm", "km", 3),
        (16779, "m", "mm", 16779000),
    ],
)
def test_integer_update_that_fits_is_exact(update, value, unit_y, unit_x, exp):
    x = u.Q(jnp.array([0, 2]), unit_x)
    got = update(x, u.Q(jnp.array(value), unit_y))
    assert got.dtype == x.dtype
    assert got.unit == x.unit
    np.testing.assert_array_equal(got.value, [exp, 2])


@pytest.mark.parametrize("update", UPDATES)
def test_integer_update_by_a_whole_factor_works_under_jit(update):
    x, y = u.Q(jnp.array([0, 2]), "mm"), u.Q(jnp.array(16779), "m")
    np.testing.assert_array_equal(jax.jit(update)(x, y).value, [16779000, 2])


def test_integer_update_is_not_rounded_through_floats():
    """float32 cannot tell 20000001 m from 20000000 m."""
    x = u.Q(jnp.array([0, 2]), "km")
    assert x.at[0].set(u.Q(20_000_000, "m")).value[0] == 20_000
    with pytest.raises(ValueError, match="exactly"):
        x.at[0].set(u.Q(20_000_001, "m"))


def test_integer_update_under_vmap():
    x = u.Q(jnp.array([0, 2]), "km")
    got = jax.vmap(x.at[0].set)(u.Q(jnp.array([1, 5]), "Mm"))
    np.testing.assert_array_equal(got.value, [[1000, 2], [5000, 2]])


def test_float_update_of_an_integer_quantity():
    x = u.Q(jnp.array([0, 2]), "m")
    got = x.at[0].set(u.Q(0.3, "km"))
    assert got.dtype == x.dtype
    np.testing.assert_array_equal(got.value, [300, 2])
    with pytest.raises(ValueError, match="exactly"):
        x.at[0].set(u.Q(0.3, "cm"))


@pytest.mark.parametrize("dtype", ["int8", "int16"])
def test_integer_update_in_a_smaller_dtype_does_not_overflow(dtype):
    x = u.Q(jnp.array([0, 2]), "m")
    got = x.at[0].set(u.Q(jnp.array(5, dtype), "km"))
    np.testing.assert_array_equal(got.value, [5000, 2])


@pytest.mark.parametrize(
    ("dtype", "unit"), [("int8", "km"), ("int8", "mm"), ("int32", "lyr")]
)
def test_integer_update_with_a_factor_too_big_for_the_dtype_raises(dtype, unit):
    x = u.Q(jnp.array([0, 2], dtype), "m")
    with pytest.raises(TypeError, match="cannot hold this update"):
        x.at[0].set(u.Q(jnp.array(1, dtype), unit))


@pytest.mark.parametrize(
    ("x", "unit_y"), [(jnp.array([0, 2]), "km"), (jnp.array([0.0, 2.0]), "mm")]
)
def test_update_can_be_exported(x, unit_y):

    def func(x, y):
        return u.Q(x, "m").at[0].set(u.Q(y, unit_y)).value

    exported = jax.export.export(jax.jit(func))(x, jnp.array(5))
    np.testing.assert_allclose(exported.call(x, jnp.array(5)), func(x, 5))


def test_integer_update_with_an_irrational_factor_raises():
    with pytest.raises(TypeError, match="cannot hold this update"):
        u.Q(jnp.array([0, 2]), "rad").at[0].set(u.Q(180, "deg"))


def test_other_updates_convert_as_before():
    ints, floats = u.Q(jnp.array([1, 2]), "km"), u.Q([1.0, 2.0], "km")
    np.testing.assert_array_equal(ints.at[0].set(u.Q(7, "km")).value, [7, 2])
    np.testing.assert_allclose(floats.at[0].set(u.Q(1500, "m")).value, [1.5, 2])
    with pytest.raises(UnitConversionError):
        ints.at[0].set(u.Q(7, "s"))
