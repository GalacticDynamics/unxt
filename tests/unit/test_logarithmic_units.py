"""Sums and differences of logarithmic units, like ``mag(AB)``."""

import operator

import astropy.units as apyu
import jax
import numpy as np
import pytest

import quaxed.numpy as qnp

import unxt as u

ADD, SUB = operator.add, operator.sub


@pytest.mark.parametrize(
    ("cls", "jit"),
    [(u.Q, False), (u.Q, True), (u.StaticQuantity, False)],
    ids=["eager", "jit", "static"],
)
@pytest.mark.parametrize(
    ("op", "x", "y", "value", "unit"),
    [
        (SUB, (20.0, "mag(AB)"), (19.0, "mag(AB)"), 1.0, "mag"),
        (SUB, (4.5, "dex(cm/s2)"), (4.0, "dex(cm/s2)"), 0.5, "dex"),
        (SUB, (20.0, "mag(AB)"), (1.0, "mag"), 19.0, "mag(AB)"),
        (ADD, (19.0, "mag(AB)"), (1.0, "mag"), 20.0, "mag(AB)"),
        (ADD, (1.0, "mag"), (19.0, "mag(AB)"), 20.0, "mag(AB)"),
        (ADD, (19.0, "mag(AB)"), (1.0, "mag(1)"), 20.0, "mag(AB)"),
        # 1 dex is -2.5 mag.
        (ADD, (19.0, "mag(AB)"), (1.0, "dex"), 16.5, "mag(AB)"),
        # No reference level, so these are ordinary units.
        (ADD, (2.0, "mag"), (1.0, "mag"), 3.0, "mag"),
        (SUB, (2.0, "mag"), (1.0, "mag"), 1.0, "mag"),
    ],
)
def test_sum_and_difference(cls, jit, op, x, y, value, unit) -> None:
    """The value and unit agree with astropy's."""
    got = (jax.jit(op) if jit else op)(cls(*x), cls(*y))

    assert got.unit == u.unit(unit)
    np.testing.assert_allclose(np.asarray(got.value), value, rtol=1e-6)

    want = op(x[0] * apyu.Unit(x[1]), y[0] * apyu.Unit(y[1]))
    np.testing.assert_allclose(want.to_value(unit), value, rtol=1e-6)


def test_difference_converts_the_reference() -> None:
    """The references differ by a factor of 1000, which is 7.5 mag."""
    got = u.Q(20.0, "mag(Jy)") - u.Q(19.0, "mag(mJy)")
    assert got.unit == u.unit("mag")
    np.testing.assert_allclose(np.asarray(got.value), -6.5, rtol=1e-6)


@pytest.mark.parametrize(
    ("op", "x", "y"),
    [
        (ADD, "mag(AB)", "Jy"),
        (ADD, "Jy", "mag(AB)"),
        (SUB, "mag(AB)", "Jy"),
        (SUB, "Jy", "mag(AB)"),
        (ADD, "mag(AB)", ""),
        # A difference minus a position has the inverse reference.
        (SUB, "mag", "mag(AB)"),
    ],
)
def test_mixing_scales_raises(op, x, y) -> None:
    """A magnitude does not combine with a flux or a plain number."""
    with pytest.raises(apyu.UnitConversionError, match="reference level"):
        op(u.Q(20.0, x), u.Q(3.0, y))


def test_averages_keep_the_reference() -> None:
    """Averages of magnitudes are magnitudes, however they are spelled."""
    m = u.Q([18.0, 20.0], "mag(AB)")
    for got in (
        (m[0] + m[1]) / 2,
        0.5 * m[0] + 0.5 * m[1],
        qnp.mean(m),
        qnp.median(m),
    ):
        assert got.unit == u.unit("mag(AB)")
        np.testing.assert_allclose(np.asarray(got.value), 19.0, rtol=1e-6)


def test_spread_is_a_difference() -> None:
    """``diff`` and ``std`` of magnitudes have no reference level."""
    m = u.Q([18.0, 20.0], "mag(AB)")
    assert qnp.diff(m).unit == u.unit("mag")
    std = qnp.std(m)
    assert std.unit == u.unit("mag")
    np.testing.assert_allclose(np.asarray(std.value), 1.0, rtol=1e-6)
