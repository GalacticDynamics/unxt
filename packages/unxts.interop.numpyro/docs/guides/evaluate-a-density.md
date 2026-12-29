# Evaluate a density inside a model

A distribution with `Quantity` parameters has no working `log_prob` method, because NumPyro computes on bare numbers. Use the function `log_prob` instead. It takes the distribution, the value and the unit system.

This model draws a distance from a narrow proposal and corrects it to a wide prior with a `factor`:

```{code-block} python
>>> import jax.numpy as jnp
>>> import numpyro
>>> import numpyro.distributions as dist
>>> from numpyro.infer.util import log_density
>>> import unxt as u
>>> from unxts.interop.numpyro import log_prob, unitful

>>> prior = dist.Normal(u.Q(10.0, "kpc"), u.Q(5.0, "kpc"))
>>> proposal = dist.Normal(u.Q(10.0, "kpc"), u.Q(1000.0, "pc"))

>>> def model():
...     d = numpyro.sample("d", proposal)
...     w = log_prob(prior, d, "galactic") - log_prob(proposal, d, "galactic")
...     numpyro.factor("w", w)

>>> M = unitful(model, "galactic")
>>> logp, _ = log_density(M, (), {}, {"d": jnp.array(12.0)})
>>> print(f"{logp:.3f}")
-2.608

```

That is the density of the prior:

```{code-block} python
>>> print(f"{log_prob(prior, u.Q(12.0, 'kpc'), 'galactic'):.3f}")
-2.608

```

The density is per unit of the unit system. Use the one that the model runs under. In a difference of two densities the choice cancels, but in a single one it does not.

A family with no unit rule, such as `LogNormal`, needs its unit. It must be the unit of the unit system, as in {doc}`give-a-site-units`:

```{code-block} python
>>> r = u.Q(2000.0, "pc")
>>> logp = log_prob(dist.LogNormal(0.0, 1.0), r, "galactic", unit="kpc")
>>> print(f"{logp:.3f}")
-1.852

```
