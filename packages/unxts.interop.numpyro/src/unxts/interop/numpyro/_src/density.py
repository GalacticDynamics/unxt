"""Evaluate the density of a distribution that has units."""

__all__ = ("log_prob",)

from typing import Any

import numpyro
import numpyro.distributions as dist
from jax import Array
from numpyro import handlers

import unxt as u
from .handler import unitful

_SITE = "log_prob"  # the site name in error messages


def log_prob(
    d: dist.Distribution,
    value: Any,
    /,
    usys: u.AbstractUnitSystem | str,
    *,
    unit: Any = None,
) -> Array:
    """Return the log density of `d` at `value`, per unit of `usys`.

    `d.log_prob` does not work on a distribution with Quantity parameters. This
    treats `d` as an observed site of a model under `unitful`, so the same rules
    and errors apply: `value` is a Quantity of the dimension of `d`, and a
    family with no unit rule, such as `LogNormal`, needs its `unit`, as in the
    ``units=`` of `unitful`.

    The result is a bare array. A log density depends on the unit it is per, so
    use the `usys` of the model for a term that you add to that model.

    Examples
    --------
    >>> import numpyro.distributions as dist
    >>> import unxt as u
    >>> from unxts.interop.numpyro import log_prob

    >>> d = dist.Normal(u.Q(5000.0, "pc"), u.Q(2.0, "kpc"))
    >>> log_prob(d, u.Q(6.0, "kpc"), "galactic").round(4)
    Array(-1.7371, dtype=float32)

    >>> dist.Normal(5.0, 2.0).log_prob(6.0).round(4)
    Array(-1.7371, dtype=float32)

    """
    units = None if unit is None else {_SITE: unit}

    def model() -> None:
        numpyro.sample(_SITE, d, obs=value)

    # The block hides this site from the handlers of a surrounding model.
    with handlers.block():
        site = handlers.trace(unitful(model, usys, units=units)).get_trace()[_SITE]
    return site["fn"].log_prob(site["value"])
