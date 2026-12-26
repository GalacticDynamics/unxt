"""Quantities over `dwax` double-word values.

`dwax` is not a dependency of `unxt`; these run in the weekly ecosystem job and
skip elsewhere. Known gaps are strict xfails, so a fix on either side fails the
job and the marker can be dropped.

The supported nesting is units inside, double words outside: `quax.quaxify`
unwraps the `DoubleWord`, and the function it wraps attaches the units.
"""

import operator

import jax
import numpy as np
import pytest
import quax
from astropy.units import UnitConversionError

import quaxed.numpy as jnp

import unxt as u

dwax = pytest.importorskip("dwax")

# Not representable in float32, so a result that lost `lo` misses RTOL by 1e6.
rng = np.random.default_rng(0)
a = rng.uniform(0.5, 2.0, 7)
b = rng.uniform(1.1, 3.3, 7)

RTOL = 5e-14  # float32 pairs carry ~48 bits, float32 alone ~1e-7


def apply(fn, *args, jit=False):
    """Call ``fn`` on ``(float64 array, unit)`` args held as double words."""
    values, units = zip(*args, strict=True)

    def on_values(*vs):
        return fn(*(u.Q(v, unit) for v, unit in zip(vs, units, strict=True)))

    on_values = quax.quaxify(on_values)
    on_values = jax.jit(on_values) if jit else on_values
    return on_values(*map(dwax.DoubleWord.from_, values))


def check(got, want, unit):
    """``got`` is a Quantity in ``unit``, still at double-word precision."""
    assert isinstance(got, u.Q)
    assert got.unit == u.unit(unit)
    assert isinstance(got.value, dwax.DoubleWord)
    np.testing.assert_allclose(got.value.to_numpy(), want, rtol=RTOL)


def scan_sum(x):
    return jax.lax.scan(lambda c, y: (c + y, None), 0 * x[0], x)[0]


def grad_sum_cubes(x):
    return u.experimental.grad(lambda q: jnp.sum(q**3), units=("m",))(x)


# (function, args, expected value, expected unit)
CASES = [
    pytest.param(operator.add, [(a, "m"), (b, "m")], a + b, "m", id="add"),
    pytest.param(operator.add, [(a, "m"), (b, "km")], a + 1e3 * b, "m", id="add_km"),
    pytest.param(operator.mul, [(a, "m"), (b, "s")], a * b, "m s", id="mul"),
    pytest.param(operator.truediv, [(a, "m"), (b, "s")], a / b, "m / s", id="div"),
    pytest.param(operator.matmul, [(a, "m"), (b, "s")], a @ b, "m s", id="matmul"),
    pytest.param(jnp.sqrt, [(a, "m2")], np.sqrt(a), "m", id="sqrt"),
    pytest.param(jnp.sum, [(a, "m")], a.sum(), "m", id="sum"),
    pytest.param(jnp.sin, [(a, "rad")], np.sin(a), "", id="sin"),
    pytest.param(jnp.exp, [(a, "")], np.exp(a), "", id="exp"),
    pytest.param(jnp.linalg.norm, [(a, "m")], np.linalg.norm(a), "m", id="norm"),
    pytest.param(grad_sum_cubes, [(a, "m")], 3 * a**2, "m2", id="grad"),
    pytest.param(jax.vmap(lambda x: x * x), [(a, "m")], a * a, "m2", id="vmap"),
    pytest.param(scan_sum, [(a, "m")], a.sum(), "m", id="scan"),
]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(("fn", "args", "want", "unit"), CASES)
def test_precision_and_units(fn, args, want, unit, jit):
    """Units propagate and the result keeps double-word precision."""
    check(apply(fn, *args, jit=jit), want, unit)


def test_comparison_converts_units():
    """Comparing km with m converts first."""
    got = apply(operator.lt, (a, "km"), (1e3 * b, "m"))
    np.testing.assert_array_equal(u.ustrip("", got), a < b)


def test_incompatible_units_raise():
    """Adding a length to a time is an error, not a silent strip."""
    with pytest.raises(UnitConversionError):
        apply(operator.add, (a, "m"), (b, "s"))


@pytest.mark.xfail(
    raises=AssertionError,
    reason="without x64 an inexact unit factor (1/1000, pi/180) is rounded to float32",
)
@pytest.mark.parametrize(
    ("fn", "arg", "want", "unit"),
    [
        pytest.param(lambda x: x.uconvert("km"), (a, "m"), a / 1e3, "km", id="m_to_km"),
        pytest.param(jnp.sin, (a, "deg"), np.sin(np.deg2rad(a)), "", id="sin_deg"),
    ],
)
def test_inexact_unit_factor(fn, arg, want, unit):
    """A conversion factor float32 cannot represent keeps full precision."""
    check(apply(fn, arg), want, unit)


@pytest.mark.filterwarnings("ignore:'quax.ArrayValue' subclass 'DoubleWord'")
@pytest.mark.xfail(
    raises=TypeError, reason="Quantity rules bind lax primitives on the raw value"
)
def test_double_word_as_quantity_value():
    """Arithmetic on a Quantity that holds a DoubleWord, with no wrapper."""
    q = u.Q(dwax.DoubleWord.from_(a), "m")
    check(q * q, a * a, "m2")
