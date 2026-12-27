"""An entry of a `QuantityMatrix` keeps its own unit, or the call raises."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from astropy.units import UnitConversionError
from unxts.linalg import QM, UnitsMatrix, det

import quaxed.lax as qlax
import quaxed.numpy as qnp

import unxt as u

qdet = quax.quaxify(det)


@pytest.fixture
def mixed():
    return QM(jnp.array([1.0, 2.0]), unit=("m", "km"))


@pytest.fixture
def uniform():
    return QM(jnp.array([3.0, 1.0]), unit=("m", "m"))


@pytest.fixture
def matrix():
    return QM(jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "s"), ("kg", "km")))


@pytest.fixture
def batch():
    """Two vectors, along a leading batch axis."""
    return QM(jnp.array([[1.0, 5.0], [3.0, 2.0]]), unit=("m", "s"))


def check(got, value, unit):
    assert got.unit == u.unit(unit)
    np.testing.assert_allclose(got.value, value, rtol=1e-6)


# =============================================================================
# Units that move with their entries


@pytest.mark.parametrize("func", [qnp.flip, lambda x: qnp.roll(x, 1)])
def test_moving_entries(mixed, func):
    check(func(mixed), [2, 1], ("km", "m"))


def test_flip_matrix(matrix):
    check(qnp.flip(matrix, axis=1), [[2, 1], [4, 3]], (("s", "m"), ("km", "kg")))


def test_matrix_transpose_property(matrix):
    check(matrix.mT, [[1, 3], [2, 4]], (("m", "kg"), ("s", "km")))


def test_concatenate_split_and_stack(mixed, uniform):
    joined = qnp.concatenate([mixed, uniform])
    check(joined, [1, 2, 3, 1], ("m", "km", "m", "m"))
    first, second = qnp.split(joined, 2)
    check(first, mixed.value, ("m", "km"))
    check(second, uniform.value, ("m", "m"))
    check(qnp.stack([uniform, mixed]), [[3, 1], [1, 2000]], ("m", "m"))
    with pytest.raises(NotImplementedError):
        qnp.stack([mixed, mixed], axis=1)


def test_batch_split_and_concatenate(batch):
    first, second = qnp.split(batch, 2)
    check(first, [[1, 5]], ("m", "s"))
    other = second.uconvert(UnitsMatrix(("km", "ms")))
    check(qnp.concatenate([first, other]), batch.value, ("m", "s"))


def test_concatenate_a_vector_and_a_matrix(batch, matrix):
    with pytest.raises(ValueError, match="vectors with matrices"):
        qnp.concatenate([batch, matrix])


def test_prod(mixed, batch):
    check(qnp.prod(mixed), 2, "m km")
    check(qnp.prod(batch, axis=0), [3, 10], ("m2", "s2"))
    check(qnp.prod(batch), 30, "m2 s2")


def test_sum_and_mean(mixed):
    check(qnp.sum(mixed), 2001, "m")
    check(mixed.mean(), 1000.5, "m")


# =============================================================================
# Operations that need one unit

NEED_ONE_UNIT = {
    "sort": qnp.sort,
    "argsort": qnp.argsort,
    "argmax": qnp.argmax,
    "argmin": qnp.argmin,
    "max": qnp.max,
    "min": qnp.min,
    "cumsum": qnp.cumsum,
    "fft": qnp.fft.fft,
    "pad": lambda x: qnp.pad(x, 1),
    "top_k": lambda x: qlax.top_k(x, 1),
    "dynamic_slice": lambda x: qlax.dynamic_slice(x, (0,), (1,)),
    ".max": lambda x: x.max(),
    ".min": lambda x: x.min(),
    ".argmax": lambda x: x.argmax(),
    ".argmin": lambda x: x.argmin(),
}


@pytest.mark.parametrize("name", NEED_ONE_UNIT)
def test_needs_one_unit(mixed, uniform, name):
    func = NEED_ONE_UNIT[name]
    with pytest.raises(NotImplementedError, match="Convert it to one unit first"):
        func(mixed)

    # With one unit it does what a `Quantity` does.
    got, exp = func(uniform), func(u.Q(uniform.value, "m"))
    for g, e in zip(
        jax.tree.leaves(got, is_leaf=lambda x: isinstance(x, u.AbstractQuantity)),
        jax.tree.leaves(exp, is_leaf=lambda x: isinstance(x, u.AbstractQuantity)),
        strict=True,
    ):
        if isinstance(g, QM):
            assert g.unit == UnitsMatrix.full(g.shape, "m")
            np.testing.assert_allclose(g.value, e.value)
        elif isinstance(g, u.Q):
            check(g, e.value, "m")
        else:
            np.testing.assert_allclose(g, e)


@pytest.mark.parametrize("name", ["ravel", "flatten"])
def test_flattening(matrix, name):
    with pytest.raises(NotImplementedError):
        getattr(matrix, name)()
    same = QM(matrix.value, unit=(("m", "m"), ("m", "m")))
    check(getattr(same, name)(), [1, 2, 3, 4], ("m",) * 4)


def test_reshape_and_squeeze(matrix, mixed):
    with pytest.raises(NotImplementedError):
        matrix.reshape(4)
    same = QM(matrix.value, unit=(("m", "m"), ("m", "m")))
    check(same.reshape((1, 4)), [[1, 2, 3, 4]], (("m",) * 4,))
    # Only a batch axis comes and goes.
    check(mixed.reshape(1, 2), [[1, 2]], ("m", "km"))
    check(mixed.reshape(1, 2).squeeze(), [1, 2], ("m", "km"))
    check(qnp.broadcast_to(mixed, (3, 2)), [[1, 2]] * 3, ("m", "km"))


@pytest.mark.parametrize(
    ("func", "exp"),
    [
        (qnp.sort, [[1, 2], [3, 5]]),
        (qnp.max, [3, 5]),
        (qnp.cumsum, [[1, 5], [4, 7]]),
        (qnp.flip, [[3, 2], [1, 5]]),
    ],
)
def test_batch_axes_are_free(batch, func, exp):
    check(func(batch, axis=0), exp, ("m", "s"))


def test_batch_argmax_and_pad(batch):
    np.testing.assert_array_equal(qnp.argmax(batch, axis=0), [1, 0])
    np.testing.assert_array_equal(qnp.argmin(batch, axis=0), [0, 1])
    padded = qnp.pad(batch, ((1, 0), (0, 0)))
    check(padded, [[0, 0], [1, 5], [3, 2]], ("m", "s"))
    check(qlax.dynamic_slice(batch, (1, 0), (1, 2)), [[3, 2]], ("m", "s"))


def test_pad_with_a_quantity(uniform, mixed):
    pad = quax.quaxify(lambda x, v: jax.lax.pad(x, v, [(0, 1, 0)]))
    check(pad(uniform, u.Q(1.0, "km")), [3, 1, 1000], ("m",) * 3)
    with pytest.raises(NotImplementedError):
        pad(mixed, u.Q(1.0, "km"))


def test_decompositions(matrix):
    value = jnp.array([[4.0, 1.0], [1.0, 3.0]])
    same = QM(value, unit=(("m2", "m2"), ("m2", "m2")))

    lower = qnp.linalg.cholesky(same)
    check(lower, jnp.linalg.cholesky(value), (("m", "m"), ("m", "m")))
    _, r = qnp.linalg.qr(same)
    check(r, jnp.linalg.qr(value)[1], (("m2", "m2"), ("m2", "m2")))
    s = qnp.linalg.svd(same, compute_uv=False)
    check(s, jnp.linalg.svd(value, compute_uv=False), "m2")

    for func in (qnp.linalg.cholesky, qnp.linalg.qr, qnp.linalg.svd):
        # `cholesky` first adds the transpose, which already fails.
        with pytest.raises((NotImplementedError, UnitConversionError)):
            func(matrix)


def test_scatter_add_refuses(mixed):
    add = quax.quaxify(jnp.zeros(4).at[jnp.array([1, 0])].add)
    with pytest.raises(NotImplementedError, match="a unit for each entry"):
        add(mixed)


# =============================================================================
# det


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit])
def test_det_converts_compatible_units(wrap):
    m = QM(jnp.array([[1.0, 2.0], [3.0, 4.0]]), unit=(("m", "m"), ("m", "km")))
    got = wrap(qdet)(m)
    assert got.unit == u.unit("m km")
    # In metres the matrix is [[1, 2], [3, 4000]].
    np.testing.assert_allclose(got.ustrip("m2"), 3994, rtol=1e-6)


def test_det_with_row_and_column_units():
    """The units are ``row * col``, scaled differently in every entry."""
    si = np.array([[2.0, 1.0, 0.5], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]])
    base = UnitsMatrix((("m2", "m s", "m"), ("m s", "s2", "s"), ("m", "s", "")))
    other = UnitsMatrix(
        (("km2", "m s", "cm"), ("m min", "s2", "min"), ("km", "ms", ""))
    )
    m = QM(jnp.asarray(si), unit=base).uconvert(other)
    np.testing.assert_allclose(qdet(m).ustrip("m2 s2"), np.linalg.det(si), rtol=1e-5)


def test_det_of_a_diagonal_matrix_accepts_any_units(matrix):
    diagonal = QM(jnp.diag(jnp.array([2.0, 3.0])), unit=matrix.unit)
    check(qdet(diagonal), 6, "m km")
    with pytest.raises(Exception, match="only defined if the matrix is diagonal"):
        qdet(matrix)


# =============================================================================
# Labels, and the short cuts for equal units


def test_equal_units_matrices_have_equal_hashes():
    a, b = UnitsMatrix(("J",)), UnitsMatrix(("m2 kg / s2",))
    assert a != b
    assert len({a, b}) == 2
    assert a == UnitsMatrix(("J",))
    assert hash(a) == hash(UnitsMatrix(("J",)))


def test_uconvert_relabels():
    got = QM(jnp.array([2.0]), unit=("J",)).uconvert(UnitsMatrix(("m2 kg / s2",)))
    assert got.unit == UnitsMatrix(("m2 kg / s2",))
    np.testing.assert_allclose(got.value, [2])


@pytest.mark.parametrize(
    ("value", "units", "to", "exp"),
    [
        ([-2.5, 3.0], ("mag(ct / s)", "km"), ("dex(ct / s)", "m"), [1.0, 3000.0]),
        (
            [[-2.5, 3.0], [1.0, -5.0]],
            (("mag(ct / s)", "km"), ("s", "mag(ct / s)")),
            (("dex(ct / s)", "m"), ("ms", "dex(ct / s)")),
            [[1.0, 3000.0], [1000.0, 2.0]],
        ),
    ],
    ids=["vector", "matrix"],
)
def test_uconvert_logarithmic_units(value, units, to, exp):
    """A logarithmic unit is not a factor away from another, unlike km from m."""
    got = QM(jnp.array(value), unit=units).uconvert(UnitsMatrix(to))
    assert got.unit == UnitsMatrix(to)
    np.testing.assert_allclose(got.value, exp, rtol=1e-6)


def test_uconvert_to_another_shape_raises(mixed):
    with pytest.raises(ValueError, match="their shapes differ"):
        mixed.uconvert(UnitsMatrix(("m",)))


def test_adding_equal_units_does_not_convert(uniform):
    jaxpr = jax.make_jaxpr(quax.quaxify(jnp.add))(uniform, uniform)
    assert len(jaxpr.eqns) == 1


@pytest.mark.parametrize("dtype", [int, float, complex])
def test_products_with_equal_units_match_plain_ones(dtype):
    a = jnp.array([[1, 2], [3, 4]], dtype=dtype)
    if dtype is complex:
        a = a + 1j
    m = QM(a, unit=(("m", "m"), ("m", "m")))
    v = QM(a[0], unit=("m", "m"))
    np.testing.assert_allclose((m @ m).value, a @ a)
    np.testing.assert_allclose((m @ v).value, a @ a[0])
    np.testing.assert_allclose((v @ m).value, jnp.vecmat(a[0], a))
    np.testing.assert_allclose((v @ v).value, jnp.vecdot(a[0], a[0]))


def test_unit_of_a_units_matrix_is_itself():
    units = UnitsMatrix(("m", "s"))
    assert u.unit_of(units) is units
