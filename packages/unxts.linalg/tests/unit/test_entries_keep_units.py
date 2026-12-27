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
# Operations that compare or add entries

COMBINE = {
    "sort": qnp.sort,
    "argsort": qnp.argsort,
    "argmax": qnp.argmax,
    "argmin": qnp.argmin,
    "max": qnp.max,
    "min": qnp.min,
    "sum": qnp.sum,
    "cumsum": qnp.cumsum,
    "fft": qnp.fft.fft,
    "rfft": qnp.fft.rfft,
    "top_k": lambda x: qlax.top_k(x, 1),
    "dynamic_slice": lambda x: qlax.dynamic_slice(x, (1,), (1,)),
    ".max": lambda x: x.max(),
    ".min": lambda x: x.min(),
    ".argmax": lambda x: x.argmax(),
    ".argmin": lambda x: x.argmin(),
}


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit], ids=["eager", "jit"])
@pytest.mark.parametrize("name", COMBINE)
def test_combining_converts_to_the_first_unit(mixed, name, wrap):
    """The result is that of a `Quantity` with the same entries, in one unit."""
    func = wrap(COMBINE[name])
    got, exp = func(mixed), func(u.Q(jnp.array([1.0, 2000.0]), "m"))
    is_q = lambda x: isinstance(x, u.AbstractQuantity)
    for g, e in zip(
        jax.tree.leaves(got, is_leaf=is_q),
        jax.tree.leaves(exp, is_leaf=is_q),
        strict=True,
    ):
        if isinstance(g, QM):
            check(g, e.value, ("m",) * g.shape[-1])
        elif isinstance(g, u.Q):
            check(g, e.value, "m")
        else:
            np.testing.assert_allclose(g, e)


@pytest.mark.parametrize("name", COMBINE)
def test_combining_inconvertible_units_raises(name):
    x = QM(jnp.array([1.0, 2.0]), unit=("m", "s"))
    with pytest.raises(UnitConversionError, match="must be convertible"):
        COMBINE[name](x)


def test_combining_along_one_axis_needs_no_more():
    """Along the columns only the units within each column must agree."""
    x = QM(jnp.array([[2.0, 5.0], [1.0, 3000.0]]), unit=(("m", "s"), ("km", "ms")))
    unit = (("m", "s"), ("m", "s"))
    check(qnp.sort(x, axis=0), [[2, 3], [1000, 5]], unit)
    check(qnp.cumsum(x, axis=0), [[2, 5], [1002, 8]], unit)
    check(qnp.max(x, axis=0), [1000, 5], ("m", "s"))
    np.testing.assert_array_equal(qnp.argmax(x, axis=0), [1, 0])
    with pytest.raises(UnitConversionError):
        qnp.sort(x, axis=1)


# =============================================================================
# Reshaping


def test_reshape_moves_the_units(matrix, mixed):
    units = ("m", "s", "kg", "km")
    check(matrix.ravel(), [1, 2, 3, 4], units)
    check(matrix.flatten(), [1, 2, 3, 4], units)
    check(matrix.reshape(4, order="F"), [1, 3, 2, 4], ("m", "kg", "s", "km"))
    check(matrix.reshape((1, 4)), [[1, 2, 3, 4]], (units,))
    check(matrix.ravel().reshape(2, 2), matrix.value, (("m", "s"), ("kg", "km")))
    # Only a batch axis comes and goes.
    check(mixed.reshape(1, 2), [[1, 2]], ("m", "km"))
    check(mixed.reshape(1, 2).squeeze(), [1, 2], ("m", "km"))
    check(qnp.broadcast_to(mixed, (3, 2)), [[1, 2]] * 3, ("m", "km"))


def test_reshape_and_squeeze_to_a_quantity():
    one = QM(jnp.array([[3.0]]), unit=(("m",),))
    check(one.reshape(()), 3, "m")
    check(one.squeeze(), 3, "m")
    check(one.squeeze(0), [3], ("m",))


def test_reshape_keeps_the_batch_axes_apart():
    x = QM(jnp.arange(8.0).reshape(2, 2, 2), unit=(("m", "s"), ("kg", "km")))
    check(x.reshape(2, 4), x.value.reshape(2, 4), ("m", "s", "kg", "km"))


def test_reshape_into_batch_axes(batch, mixed):
    """There one unit must do for all entries."""
    both = qnp.stack([mixed, mixed])
    check(both.ravel(), [1, 2000, 1, 2000], ("m",) * 4)
    with pytest.raises(UnitConversionError, match="must be convertible"):
        batch.ravel()


def test_broadcast_along_a_new_logical_axis(matrix):
    column = QM(jnp.array([1.0, 2.0]), unit=("m", "s"))
    check(qnp.expand_dims(column, 1), [[1], [2]], (("m",), ("s",)))
    into = quax.quaxify(lambda x: jax.lax.broadcast_in_dim(x, (2, 3), (0,)))
    check(into(column), [[1] * 3, [2] * 3], (("m",) * 3, ("s",) * 3))
    # The units would depend on the first of three axes.
    into = quax.quaxify(lambda x: jax.lax.broadcast_in_dim(x, (2, 1, 1), (0,)))
    with pytest.raises(UnitConversionError):
        into(column)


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


def test_pad(mixed, matrix):
    check(qnp.pad(mixed, 1), [0, 1, 2000, 0], ("m",) * 4)
    pad = quax.quaxify(lambda x, v: jax.lax.pad(x, v, [(0, 1, 0)]))
    check(pad(mixed, u.Q(1.0, "km")), [1, 2000, 1000], ("m",) * 3)
    with pytest.raises(UnitConversionError):
        qnp.pad(matrix, 1)


# =============================================================================
# Decompositions

SCALE = np.array([1.0, 1000.0, 60.0])  # of "m", "km" and "min" in SI


def test_cholesky_has_the_unit_of_the_row():
    si = np.array([[4.0, 2.0, 1.0], [2.0, 10.0, 3.0], [1.0, 3.0, 6.0]])
    names = ("m", "km", "min")
    x = QM(
        jnp.asarray(si / np.outer(SCALE, SCALE)),
        unit=tuple(tuple(f"{a} {b}" for b in names) for a in names),
    )
    lower = qnp.linalg.cholesky(x)
    assert lower.unit == UnitsMatrix(tuple((n,) * 3 for n in names))
    np.testing.assert_allclose(
        lower.value * SCALE[:, None], np.linalg.cholesky(si), rtol=1e-5
    )
    back = (lower @ lower.T).uconvert(x.unit)
    np.testing.assert_allclose(back.value, x.value, rtol=1e-5)


def test_cholesky_with_other_units_raises():
    x = QM(jnp.eye(2), unit=(("m2", "kg"), ("kg", "s2")))
    with pytest.raises(UnitConversionError, match=r"row\[i\] \* row\[j\]"):
        qnp.linalg.cholesky(x)


@pytest.mark.parametrize("shape", [(3, 2), (2, 2), (2, 3)])
def test_qr_and_lu_have_the_units_of_the_columns(shape):
    si = np.array([[1.0, 2.0, 5.0], [4.0, 3.0, 1.0], [2.0, 7.0, 3.0]])
    si = si[: shape[0], : shape[1]]
    cols = ("m", "s", "kg")[: shape[1]]
    # The second row is in other, but convertible, units.
    rows = [cols] * shape[0]
    rows[1] = ("km", "ms", "g")[: shape[1]]
    value = si.copy()
    value[1] /= np.array([1e3, 1e-3, 1e-3])[: shape[1]]
    x = QM(jnp.asarray(value), unit=tuple(rows))
    k = min(shape)

    q, r = qnp.linalg.qr(x)
    assert q.unit == u.unit("")
    assert r.unit == UnitsMatrix((cols,) * k)
    np.testing.assert_allclose(q.value @ r.value, si, rtol=1e-5)

    packed, _, perm = quax.quaxify(jax.lax.linalg.lu)(x)
    exp = tuple(
        tuple("" if j < i else c for j, c in enumerate(cols)) for i in range(shape[0])
    )
    assert packed.unit == UnitsMatrix(exp)
    lower = np.tril(packed.value, -1)[:, :k] + np.eye(shape[0], k)
    upper = np.triu(packed.value)[:k]
    np.testing.assert_allclose(lower @ upper, si[np.asarray(perm)], rtol=1e-5)


@pytest.mark.parametrize("name", ["qr", "svd", "eigh"])
def test_orthonormal_factors_need_convertible_units(name):
    func = getattr(qnp.linalg, name)
    with pytest.raises(UnitConversionError):
        func(QM(jnp.eye(2), unit=(("m2", "m s"), ("m s", "s2"))))


def test_svd_and_eigh_convert_to_one_unit():
    si = jnp.array([[4.0, 1000.0], [1000.0, 3e6]])
    x = QM(jnp.array([[4.0, 1.0], [1.0, 3.0]]), unit=(("m2", "m km"), ("m km", "km2")))
    s = qnp.linalg.svd(x, compute_uv=False)
    np.testing.assert_allclose(s.ustrip("m2")[0], jnp.linalg.svd(si)[1][0], rtol=1e-5)
    w, _ = qnp.linalg.eigh(x)
    np.testing.assert_allclose(
        w.ustrip("m2")[-1], jnp.linalg.eigh(si)[0][-1], rtol=1e-5
    )


# =============================================================================
# Scatter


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
