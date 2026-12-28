# How to use JAX functions with quantities

JAX functions accept JAX arrays. A `Quantity` is not one, so a raw JAX call rejects it:

```{code-block} python
>>> import jax.numpy as jnp
>>> import unxt as u

>>> x = u.Q([1., 2., 3.], "m")
>>> y = u.Q([4., 5., 6.], "m")

>>> try: jnp.square(x)
... except TypeError: print("not a pure JAX array")
not a pure JAX array

```

[`quax`](https://docs.kidger.site/quax/) is what bridges the gap. There are two ways to apply it, and they differ only in how much typing you do.

## Quaxify your own function

Decorate the outermost function with [`quax.quaxify`](https://docs.kidger.site/quax/api/quax/#quax.quaxify). Every JAX call _inside_ it then accepts quantities — you keep writing normal JAX:

```{code-block} python
:emphasize-lines: 3

>>> from quax import quaxify

>>> @quaxify
... def func(x, y):
...     return jnp.square(x) + jnp.multiply(x, y)  # normal JAX

>>> func(x, y)
Quantity(Array([ 5., 14., 27.], dtype=float32), unit='m2')

```

Use this when the unit-aware region of your program has a clear entry point, or when you need to pass a quantity into third-party code you do not control.

## Or import the pre-quaxified namespace

[`quaxed`][quaxed] is a drop-in replacement for much of JAX with `quaxify` already applied. If you are writing new code against `unxt`, importing it is less ceremony:

```{code-block} python
>>> import quaxed.numpy as jnp

>>> jnp.square(x) + jnp.multiply(x, y)
Quantity(Array([ 5., 14., 27.], dtype=float32), unit='m2')

```

The same holds for the rest of the namespace — `from quaxed import lax`, `from quaxed.scipy import special`. `quaxed` is entirely optional; it and manual `quaxify` can be mixed freely.

:::{attention}

`Quantity` should support **all** JAX functions. If you find one that does not, please open an issue on the [GitHub repository](https://github.com/GalacticDynamics/unxt).

:::

## Take care with functions that do not track units

Two cases are worth knowing before you hit them. `jnp.deg2rad` and friends rescale the value but leave the unit label alone, and `jnp.where` lets a raw array silently adopt a quantity's unit. Both are covered — with the reasons — in {doc}`../explanation/sharp-bits`.

## JIT it

`jax.jit` works through quantities without any extra step:

```{code-block} python
>>> from jax import jit

>>> jitted_func = jit(func)
>>> jitted_func(x, y)
Quantity(Array([ 5., 14., 27.], dtype=float32), unit='m2')

```

Note that a jitted function specializes per _unit_, not per dimension: calling it with metres and then with kilometres compiles twice. If that matters, convert to a common unit at the boundary — see {doc}`optimize-performance`.

## Differentiate it

Autodiff works the same way. Either wrap the JAX transform in `quaxify`:

```{code-block} python
>>> import jax

>>> def f(x: u.Q["length"], t: u.Q["time"]) -> u.Q["diffusivity"]:
...    return jnp.square(x) / t

>>> xq = u.Q(1.0, "m")
>>> tq = u.Q(4.0, "s")

>>> grad_f = quaxify(jax.grad(f))
>>> grad_f(xq, tq)
Quantity(Array(0.5, dtype=float32...), unit='m / s')

```

or use `quaxed`'s pre-wrapped transforms:

```{code-block} python
>>> import quaxed as qjax

>>> qjax.grad(f)(xq, tq)
Quantity(Array(0.5, dtype=float32...), unit='m / s')

>>> qjax.jacfwd(f)(xq, tq)
Quantity(Array(0.5, dtype=float32...), unit='m / s')

>>> qjax.hessian(f)(xq, tq)
Quantity(Array(0.5, dtype=float32...), unit='1 / s')

```

## Update arrays functionally

Quantities are immutable, as JAX requires. In-place assignment does not work; use the `.at[]` syntax, which converts the incoming value for you:

```{code-block} python
>>> q = u.Q([1., 2, 3, 4], "m")
>>> q.at[2].set(u.Q(30.1, "cm"))
Quantity(Array([1.   , 2.   , 0.301, 4.   ], dtype=float32), unit='m')

```

An update never changes the dtype. An integer quantity in km can therefore take 2000 m, which is exactly 2 km, but 1500 m raises an error, because integers would cut it to 1 km. Under `jax.jit` the value of an argument is not known, so there only conversions by a whole number work, such as km to m. For any other update, convert the quantity to a float dtype first.

For structural edits, `dataclasses.replace` (or `dataclassish.replace`) works on a quantity like any other dataclass:

```{code-block} python
>>> from dataclasses import replace
>>> replace(q, value=q.value.at[0].set(5.0))
Quantity(Array([5., 2., 3., 4.], dtype=float32), unit='m')

```

## Branch on values with JAX control flow

A Python `if` on a traced value fails inside `jit`, exactly as it does for plain JAX arrays. For an element-wise choice, use `jnp.where`:

```{code-block} python
>>> import quaxed.numpy as qnp

>>> @jax.jit
... def clamp(x):
...     return qnp.where(x > u.Q(10.0, "m"), u.Q(10.0, "m"), x)

>>> clamp(u.Q([5.0, 50.0], "m"))
Quantity(Array([ 5., 10.], dtype=float32), unit='m')

```

To choose between whole branches, use `quaxed.lax.cond`. A comparison of quantities returns a dimensionless boolean `Quantity`, and `quaxed.lax.cond` accepts it as the predicate:

```{code-block} python
>>> import quaxed.lax as qlax

>>> @jax.jit
... def double_if_long(x):
...     return qlax.cond(x > u.Q(1.0, "km"), lambda v: 2 * v, lambda v: v, x)

>>> double_if_long(u.Q(2000.0, "m"))
Quantity(Array(4000., dtype=float32, weak_type=True), unit='m')

```

Plain `jax.lax.cond`, `jax.lax.while_loop` and other unit-unaware JAX code (`equinox.error_if`, NumPyro, ...) need a plain boolean array. Strip the predicate with `u.ustrip("", pred)`. `jnp.asarray(pred)` works outside `jit` but fails on a traced value.

```{code-block} python
>>> @jax.jit
... def is_long(x):
...     pred = u.ustrip("", x > u.Q(1.0, "km"))
...     return jax.lax.cond(pred, lambda: 1, lambda: 0)

>>> is_long(u.Q(2000.0, "m"))
Array(1, dtype=int32, weak_type=True)

```

Branching on a _dimension_ is a different matter and is fine: dimensions are static and resolve at trace time, so both `u.dimension_of(x)` comparisons and the branch they select are decided before any tracing of the untaken path.

## See also

- {doc}`../explanation/sharp-bits` — where units and JAX surprise you, and why.
- {doc}`optimize-performance` — keeping the wrapper overhead off your hot path.
- {doc}`../reference/quantity` — the full `Quantity` surface.
- {doc}`register-a-quax-rule` — if a primitive is missing, or you have your own array type.

[quaxed]: https://github.com/GalacticDynamics/quaxed

## Export a function

`jax.export` can save a compiled function that takes or returns a `Quantity`, an `Angle` or a `QuantityMatrix`. The units are saved too, so a loaded function accepts only the units it was exported with. Saving needs the `flatbuffers` package.

```{code-block} python
>>> import jax
>>> import jax.export
>>> import quaxed.numpy as jnp
>>> x = u.Q(jnp.array([1.0, -2.0]), "m")
>>> exported = jax.export.export(jax.jit(lambda x: 2 * x.uconvert("km")))(x)
>>> data = exported.serialize()
>>> jax.export.deserialize(data).call(x)
Quantity(Array([ 0.002, -0.004], dtype=float32), unit='km')

```

JAX cannot export a function that raises an error when it runs. `unxt` needs such a check if a rule depends on a value that JAX does not know yet, such as `x > y`, where `x` is in m and `y` is a plain array that must be 0 or infinite. Comparing with a constant, as in `x > 0`, needs no such check. For the other cases, let a failed check give NaN instead of an error:

```{code-block} python
>>> with u.config.runtime_checks.override(on_error="nan"):
...     exported = jax.export.export(jax.jit(lambda x: jnp.pad(x, 1)))(x)
>>> exported.call(x)
Quantity(Array([ 0.,  1., -2.,  0.], dtype=float32), unit='m')

```

A comparison with NaN is `False`, except `!=`. Integers have no NaN, so an integer result of `pad` gets the largest integer. Changing this setting clears JAX's caches, so set it only around the export.
