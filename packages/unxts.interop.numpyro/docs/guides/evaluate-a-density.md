# Evaluate a density inside a model

A distribution with `Quantity` parameters has no working `log_prob` method, because NumPyro computes on bare numbers. Use the function `log_prob` instead. It takes the distribution, the value and the unit system.

This model draws a distance from a wide proposal and corrects it to the prior with a `factor`:

```python
>>> import jax.numpy as jnp
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from numpyro.infer.util import log_density
>>> import unxt as u
>>> from unxts.interop.numpyro import log_prob, unitful

>>> prior = dist.Normal(u.Q(10.0, "kpc"), u.Q(5.0, "kpc"))
>>> proposal = dist.Normal(u.Q(10.0, "kpc"), u.Q(7000.0, "pc"))

>>> def model():
...     d = numpyro.sample("d", proposal)
...     w = log_prob(prior, d, "galactic") - log_prob(proposal, d, "galactic")
...     numpyro.factor("w", w)

>>> M = unitful(model, "galactic")
>>> logp, _ = log_density(M, (), {}, {"d": jnp.array(12.0)})
>>> print(f"{logp:.3f}")
-2.608

```

If you use the correction as an importance weight, choose a proposal that covers the prior, as here. One that is much narrower rarely draws from the tails of the prior, and the few draws there get very large weights.

The result is the density of the prior:

```python
>>> print(f"{log_prob(prior, u.Q(12.0, 'kpc'), 'galactic'):.3f}")
-2.608

```

The density is per unit of the unit system. Use the one that the model runs under. In a difference of two such densities of one variable the choice cancels, but in a single one it does not. A `VonMises` is the exception: its density is always per radian, so the choice cancels only if the other density is per radian too.

A family with no unit rule, such as `LogNormal`, needs its unit. It must be a dimension or the unit of the unit system, as in {doc}`give-a-site-units`:

```python
>>> r = u.Q(2000.0, "pc")
>>> logp = log_prob(dist.LogNormal(0.0, 1.0), r, "galactic", unit="kpc")
>>> print(f"{logp:.3f}")
-1.852

```
