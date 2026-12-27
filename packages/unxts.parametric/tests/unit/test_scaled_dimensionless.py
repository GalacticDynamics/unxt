"""Rules with a raw operand read a percentage as its true value."""

import jax.numpy as jnp
import pytest
from unxts.parametric import ParametricQuantity

import quaxed.lax as qlax

import unxt as u


@pytest.mark.parametrize(
    ("func", "value", "exp"),
    [
        (lambda q: 2.0**q, 50.0, 2**0.5),
        (lambda q: q % 1.0, 150.0, 0.5),
        (
            lambda q: qlax.clamp(ParametricQuantity(0.0, ""), q, jnp.asarray(1.0)),
            50.0,
            0.5,
        ),
    ],
    ids=["pow", "rem", "clamp"],
)
def test_percentage(func, value, exp):
    got = func(ParametricQuantity(value, "%"))
    assert isinstance(got, ParametricQuantity)
    assert got.unit == u.unit("")
    assert float(got.value) == pytest.approx(exp)


def test_rem_takes_the_sign_of_the_dividend():
    """`lax.rem` truncates; the ``%`` operator rounds down."""
    q = ParametricQuantity(-5.0, "")
    assert float(qlax.rem(q, 3.0).value) == -2
    assert float((q % 3.0).value) == 1
