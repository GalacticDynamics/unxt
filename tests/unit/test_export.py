"""Functions of quantities work with `jax.export`."""

import operator

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest

import quaxed.numpy as qnp

import unxt as u
from unxt._src.quantity.register_export import unit_from_json, unit_to_json

Q = u.Q([1.0, -2.0, 3.0], "m")


def roundtrip(func, *args):
    """Export, save, load and call ``func``."""
    data = jax.export.export(jax.jit(func))(*args).serialize()
    return jax.export.deserialize(data).call(*args)


@pytest.mark.parametrize("other", [0, 0.0, np.inf, -np.inf, np.zeros(3), jnp.zeros(3)])
@pytest.mark.parametrize("name", ["eq", "ne", "lt", "le", "gt", "ge"])
def test_comparison_with_a_unit_independent_constant(name, other):
    """The constant is checked while JAX compiles, so there is no callback."""
    op = getattr(operator, name)
    np.testing.assert_array_equal(
        roundtrip(lambda q: op(q, other), Q).value, op(Q, other).value
    )
    np.testing.assert_array_equal(
        roundtrip(lambda q: op(other, q), Q).value, op(other, Q).value
    )


def test_constant_made_inside_the_function():
    got = roundtrip(lambda q: q > jnp.zeros(3), Q)
    np.testing.assert_array_equal(got.value, [True, False, True])


@pytest.mark.parametrize(
    "func", [lambda q: q > 1, lambda q: qnp.nextafter(q, jnp.array(1.0))]
)
def test_constant_of_the_wrong_dimension_raises_when_jit_compiles(func):
    with pytest.raises(RuntimeError, match="Cannot"):
        jax.make_jaxpr(func)(Q)


def test_unknown_value_is_still_checked():
    func = jax.jit(lambda q, x: q > x)
    np.testing.assert_array_equal(func(Q, jnp.zeros(3)).value, [True, False, True])
    with pytest.raises((RuntimeError, ValueError), match="Cannot compare"):
        jax.block_until_ready(func(Q, jnp.ones(3)))


@pytest.mark.parametrize(
    "q",
    [
        Q,
        u.Angle([1.0, 2.0], "deg"),
        u.Q(1.0, "kpc(1/2) / s"),
        u.Q(1.0, "dex(K)"),
        u.Q(1.0, 3.0856775814913674e19 * u.unit("m")),  # its text has 6 digits
    ],
)
def test_saved_function_keeps_type_and_unit(q):
    got = roundtrip(lambda q: {"out": q}, q)["out"]
    assert type(got) is type(q)
    assert got.unit == q.unit
    np.testing.assert_array_equal(got.value, q.value)


def test_saved_function_rejects_another_unit():
    data = jax.export.export(jax.jit(lambda q: q))(Q).serialize()
    with pytest.raises(ValueError, match="pytree"):
        jax.export.deserialize(data).call(u.Q([1.0, 2.0, 3.0], "km"))


def test_unit_parts_are_exact():
    unit = u.unit("kpc3 / (Msun s2)").decompose()
    assert unit_from_json(unit_to_json(unit)) == unit


NAN_MODE = u.config.runtime_checks.override


@pytest.mark.parametrize(
    "func",
    [
        lambda q: qnp.pad(q, 1),
        lambda q: qnp.fmax(q, 0),
        lambda q: qnp.isin(q, 0),
        qnp.spacing,
    ],
    ids=["pad", "fmax", "isin", "spacing"],
)
def test_functions_that_jax_compiles_itself_export_in_nan_mode(func):
    """There unxt cannot see the constant, so the check waits until run time."""
    exp = func(Q)  # also compiles with the other mode
    with NAN_MODE(on_error="nan"):
        got = roundtrip(func, Q)
    assert got.unit == exp.unit
    np.testing.assert_array_equal(got.value, exp.value)


@pytest.mark.parametrize("dtype", [int, float])
@pytest.mark.parametrize("name", ["eq", "ne", "lt", "le", "gt", "ge"])
@pytest.mark.parametrize("swap", [False, True])
def test_comparison_in_nan_mode(name, dtype, swap):
    op = getattr(operator, name)
    q = u.Q(jnp.array([1, -2], dtype), "m")

    def func(q, x):
        return op(x, q) if swap else op(q, x)

    with NAN_MODE(on_error="nan"):
        good = roundtrip(func, q, jnp.zeros(2, dtype))
        bad = roundtrip(func, q, jnp.ones(2, dtype))
    np.testing.assert_array_equal(good.value, func(q, 0).value)
    np.testing.assert_array_equal(bad.value, [name == "ne"] * 2)


def test_wrong_padding_in_nan_mode():
    def func(q):
        return qnp.pad(q, 1, constant_values=5)

    with NAN_MODE(on_error="nan"):
        np.testing.assert_array_equal(
            roundtrip(func, Q[:1]).value, [np.nan, 1.0, np.nan]
        )
        ints = roundtrip(func, u.Q(jnp.array([1]), "m"))
    top = np.iinfo(ints.dtype).max  # integers have no NaN
    np.testing.assert_array_equal(ints.value, [top, 1, top])


@pytest.mark.parametrize("set_globally", [False, True])
def test_a_compiled_function_does_not_keep_the_check_of_the_other_mode(set_globally):
    func, bad = jax.jit(lambda q, x: q > x), jnp.ones(3)

    if set_globally:
        u.config.runtime_checks.on_error = "nan"
        try:
            got = func(Q, bad)
        finally:
            u.config.runtime_checks.on_error = "raise"
    else:
        with u.config.override(runtime_checks__on_error="nan"):
            got = func(Q, bad)

    np.testing.assert_array_equal(got.value, [False] * 3)
    with pytest.raises((RuntimeError, ValueError), match="Cannot compare"):
        jax.block_until_ready(func(Q, bad))


def test_same_mode_keeps_compiled_functions() -> None:
    """An override that does not change the mode does not clear JAX's caches."""
    n_traces = 0

    @jax.jit
    def func(x):
        nonlocal n_traces
        n_traces += 1
        return x + 1

    func(1.0)
    with u.config.runtime_checks.override(on_error="raise"):
        func(1.0)
    assert n_traces == 1

    with NAN_MODE(on_error="nan"):
        func(1.0)
    assert n_traces == 2
