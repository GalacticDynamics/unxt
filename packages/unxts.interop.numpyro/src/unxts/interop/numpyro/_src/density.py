"""Evaluate the density of a distribution that has units."""

__all__ = ("log_prob",)

import re
from typing import Any

import numpyro
import numpyro.distributions as dist
from jax import Array
from numpyro import handlers

import unxt as u
from .handler import unitful
from .rules import UnitfulError, carrying_params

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

    A `VonMises` is the exception: its density is always per radian.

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
    if value is None:  # the site would be a latent one, with a random value
        msg = "log_prob needs a value, got None."
        raise TypeError(msg)
    units = None if unit is None else {_SITE: unit}

    def model() -> None:
        numpyro.sample(_SITE, d, obs=value)

    # The block hides this site from the handlers of a surrounding model.
    try:
        with handlers.block():
            site = handlers.trace(unitful(model, usys, units=units)).get_trace()[_SITE]
    except UnitfulError as e:
        # `unitful` advises its `units=`, which here is this function's `unit=`.
        msg = re.sub(rf"units=\{{'{_SITE}': (.+?)\}}( to unitful)?", r"unit=\1", str(e))
        msg = msg.replace("units=", "unit=")
        if (
            unit is None
            and "expected dimensionless" in msg
            and not carrying_params(d)
            and not getattr(d.support, "is_discrete", False)  # a count has no unit
        ):
            msg += " A family with no unit rule needs its unit: pass unit=."
        raise UnitfulError(msg) from e
    return site["fn"].log_prob(site["value"])
