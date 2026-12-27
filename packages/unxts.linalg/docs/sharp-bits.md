# The linalg sharp bits

`QuantityMatrix` covers the common heterogeneous-unit vector and matrix cases, but a few restrictions follow from its design. This page collects them and explains where each one comes from.

```{code-block} python
>>> import jax.numpy as jnp
>>> import quaxed.numpy as qnp
>>> import unxt as u
>>> import unxts.linalg as ul
```

## Only 1-D and 2-D structures

The unit structure is limited to 1-D (vector) and 2-D (matrix); there is no support for higher-rank _logical_ structures. (Leading **batch** dimensions on the value array are fine — only the trailing one or two axes are logical.)

```{code-block} python
>>> from unxts.linalg import UnitsMatrix
>>> try:
...     UnitsMatrix(jnp.zeros((2, 2, 2)))
... except (TypeError, ValueError) as e:
...     print("rejected")
rejected
```

## `det` and `inv` and their unit assumptions

`det` returns the product of the **main-diagonal** units, after converting the entries so that every product in the sum has that unit. This needs the units to have the form `row[i] * col[j]`, as those of a coordinate metric do. Other units are accepted only for a diagonal matrix, and `det` raises an error if an off-diagonal entry is not zero. `inv` requires a **uniform** unit that it can reciprocate — it raises `ValueError` on a heterogeneous-unit matrix, because a matrix inverse mixes entries and the per-element reciprocal would be wrong. Both require a 2-D matrix:

```{code-block} python
>>> import quax
>>> v = ul.QM(jnp.array([1.0, 2.0]), unit=("m", "s"))
>>> try:
...     quax.quaxify(ul.det)(v)
... except ValueError as e:
...     print("needs a 2-D matrix")
needs a 2-D matrix
```

`inv` mixes the matrix entries, so a per-element reciprocal would be wrong unless every entry already shares one unit. It refuses a heterogeneous matrix rather than return a plausible-looking answer:

```{code-block} python
>>> g = ul.QuantityMatrix(jnp.array([[1.0, 0.0], [0.0, 4.0]]),
...                       unit=(("m2", "m2"), ("m2", "m2 / rad2")))
>>> try:
...     quax.quaxify(ul.inv)(g)
... except ValueError as e:
...     print(str(e).split(";")[0])
inv on a QuantityMatrix requires uniform units (all entries equal)
```

## Comparing or adding entries needs convertible units

An entry and its unit belong together, so an operation that moves entries moves their units too. This covers the transpose, `flip`, `roll`, `concatenate`, `split`, `reshape` and `ravel`.

Functions such as `jnp.sort` compare or add entries along an axis. They first convert those entries to the unit of the first one, and raise an error if that is not possible:

```{code-block} python
>>> w = ul.QM(jnp.array([3.0, 2.0]), unit=("m", "km"))
>>> qnp.max(w)
Quantity(Array(2000., dtype=float32), unit='m')
>>> from astropy.units import UnitConversionError
>>> try:
...     qnp.max(ul.QM(jnp.array([3.0, 2.0]), unit=("m", "s")))
... except UnitConversionError:
...     print("metres and seconds do not compare")
metres and seconds do not compare
```

This covers `sort`, `max`, `min`, `argmax`, `argmin`, `sum`, `mean`, `cumsum`, `fft` and `pad`. Only the units along the axis in question matter, and batch axes have no units.

The decompositions differ in what they ask of the units:

- `cholesky` needs units of the form `row[i] * row[j]`, as in a covariance matrix. Row `i` of the factor has the unit `row[i]`.
- `qr` and `lu` need convertible units within each column. `R` and `U` have the units of the columns, and `Q` and `L` are dimensionless.
- `eigh` and `svd` need convertible units throughout, because their vectors are orthonormal.

## `diag` under `jax.jit` needs uniform units

The `.diag()` **method** operates on the static unit structure and works for heterogeneous units, even under `jit`:

```{code-block} python
>>> M = ul.QM(jnp.diag(jnp.array([1.0, 2.0, 3.0])),
...                       unit=(("m", "s", "kg"),
...                             ("m", "s", "kg"),
...                             ("m", "s", "kg")))
>>> M.diag().unit.to_string()
'(m, s, kg)'
```

By contrast `qnp.diag` lowers to a `gather`, whose indices are traced under `jit`; there the unit of each output element cannot be resolved individually, so **all units must be equal**. Prefer the `.diag()` method for heterogeneous-unit matrices.

## The `matmul` _function_ can't do a batched matrix-vector product

A batched vector's value `(B, K)` is shape-indistinguishable from a matrix. The **`@` operator is fine** — `QuantityMatrix.__matmul__` dispatches on the logical rank, so `A @ v` correctly does a (batched) matrix-vector product. But the raw **function** forms `jnp.matmul` / `quaxed.numpy.matmul` infer their contraction from the value shapes and so cannot; they silently succeed only when the sizes coincide and otherwise raise. `unxts.linalg.matmul` refuses a batched vector operand outright, pointing you at `matvec`. Prefer `@`, `ul.matvec`, or `ul.vecmat`. See {ref}`Batches <linalg-batches>`.

## It is a Quax type, not a materialisable array

`QuantityMatrix` is a `quax` array-ish value: it flows through `quax.quaxify`-ed functions but refuses to _materialise_ into a plain array (its elements have no single dtype-plus-unit), so use `.value` / `.unit` to inspect it, and `plum.convert(..., u.Q)` only when every unit is identical (see [`QuantityMatrix`](quantity-matrix)).
