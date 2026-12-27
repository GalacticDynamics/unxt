"""Writing a `QuantityMatrix` into another array would lose track of its units."""

import jax.numpy as jnp
import pytest
import quax
import unxts.linalg as ul
from jax import lax


@pytest.mark.parametrize(
    "fn",
    [
        jnp.zeros(4).at[:2].set,
        jnp.zeros(2).at[::-1].set,
        lambda q: q.at[::-1].set(q),
        lambda q: lax.dynamic_update_slice(jnp.zeros(4), q, (0,)),
    ],
    ids=["set", "set_reversed", "set_quantity", "slice"],
)
def test_writing_a_quantity_matrix_raises(fn):
    """The entries would move, and the unit of each would stay behind."""
    q = ul.QM(jnp.asarray([1.0, 2.0]), ("m", "s"))
    with pytest.raises(NotImplementedError, match="a unit for each entry"):
        quax.quaxify(fn)(q)
