"""Functions of a `QuantityMatrix` work with `jax.export`."""

import jax
import jax.export
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from unxts.linalg import QuantityMatrix, UnitsMatrix, det

import unxt as u


@pytest.mark.parametrize("units", [["m", "s"], [["m", "s"], ["kg", "km"]]])
def test_saved_function_keeps_units(units):
    m = QuantityMatrix(jnp.eye(2), UnitsMatrix(units))
    data = jax.export.export(jax.jit(lambda x: x))(m).serialize()
    got = jax.export.deserialize(data).call(m)
    assert isinstance(got, QuantityMatrix)
    assert got.unit == m.unit
    np.testing.assert_array_equal(got.value, m.value)


def test_det_can_be_saved():
    m = QuantityMatrix(3 * jnp.eye(2), UnitsMatrix([["m", "s"], ["m", "s"]]))
    data = jax.export.export(jax.jit(quax.quaxify(det)))(m).serialize()
    got = jax.export.deserialize(data).call(m)
    assert got.unit == u.unit("m s")
    assert got.value == pytest.approx(9.0)


def test_det_with_incompatible_units_exports_in_nan_mode():
    units = UnitsMatrix([["m", "s"], ["kg", "km"]])

    def func(x):
        return quax.quaxify(det)(QuantityMatrix(x, units)).value

    good, bad = 3 * jnp.eye(2), jnp.ones((2, 2))
    with u.config.runtime_checks.override(on_error="nan"):
        data = jax.export.export(jax.jit(func))(good).serialize()
    exported = jax.export.deserialize(data)
    assert exported.call(good) == pytest.approx(9.0)
    assert np.isnan(exported.call(bad))
