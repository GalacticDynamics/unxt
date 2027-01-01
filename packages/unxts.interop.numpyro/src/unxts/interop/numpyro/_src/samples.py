"""Give units back to samples, and take them off."""

__all__ = ("attach_units", "strip_units")

from collections.abc import Mapping
from typing import Any

import unxt as u
from .handler import _check_container, _dimensionless, _strip_in, unitful
from .rules import UnitfulError, _is_q


def _site_units(handler: unitful) -> Mapping[str, Any]:
    """Return the units `handler` recorded; raise if it has not run a model."""
    if not handler._ran:  # noqa: SLF001
        msg = "The handler has no recorded sites: run the model first."
        raise UnitfulError(msg)
    return handler.site_units


def attach_units(samples: Mapping[str, Any], handler: unitful, /) -> dict[str, Any]:
    """Wrap the samples of each site `handler` recorded in that site's unit.

    Quantities and keys the handler never saw (for example ``_sig_log_det``
    from MCMC) pass through unchanged. Batched values are wrapped as they are.

    `samples` are site values, as from `MCMC.get_samples`, `Predictive` or SVI
    params. The output of `numpyro.infer.log_likelihood` is log densities, not
    site values, so it does not go through here. `handler` must be the one that
    produced the samples: the values are bare numbers in its `usys`, so another
    handler's units would be wrong without any error.

    Examples
    --------
    >>> import jax
    >>> import numpyro, numpyro.distributions as dist
    >>> from numpyro.infer import Predictive
    >>> import unxt as u
    >>> from unxts.interop.numpyro import attach_units, unitful

    >>> def model():
    ...     numpyro.sample("m", dist.Normal(u.Q(0.0, "pc"), u.Q(3.0, "pc")))

    >>> M = unitful(model, u.unitsystems.galactic)
    >>> s = Predictive(M, num_samples=3)(jax.random.PRNGKey(0))
    >>> attach_units(s, M)["m"].unit
    Unit("kpc")

    """
    units = _site_units(handler)
    return {
        k: u.Q(v, units[k]) if units.get(k) is not None and not _is_q(v) else v
        for k, v in samples.items()
    }


def strip_units(samples: Mapping[str, Any], handler: unitful, /) -> dict[str, Any]:
    """Strip each Quantity to a bare value in the unit `handler` recorded.

    The inverse of `attach_units`, for NumPyro functions that compute on a dict
    of values before any handler sees it, such as
    `numpyro.infer.util.unconstrain_fn`. Bare values and keys the handler never
    saw pass through unchanged. A site recorded without a unit accepts only a
    dimensionless Quantity. A Quantity of another dimension, or a container that
    holds Quantities, raises `UnitfulError`.

    Examples
    --------
    >>> import numpyro, numpyro.distributions as dist
    >>> from numpyro import handlers
    >>> from numpyro.infer.util import unconstrain_fn
    >>> import unxt as u
    >>> from unxts.interop.numpyro import strip_units, unitful

    >>> def model():
    ...     numpyro.sample("m", dist.Uniform(u.Q(1.0, "kpc"), u.Q(5.0, "kpc")))

    >>> M = unitful(model, u.unitsystems.galactic)
    >>> handlers.seed(M, 0)()
    >>> params = strip_units({"m": u.Q(3000.0, "pc")}, M)
    >>> round(float(params["m"]), 3)
    3.0
    >>> round(float(unconstrain_fn(M, (), {}, params)["m"]), 3)
    0.0

    """
    units = _site_units(handler)

    def strip(k: str, v: Any) -> Any:
        if k not in units:
            return v
        _check_container(k, v)
        if not _is_q(v):
            return v
        if units[k] is None:
            return _dimensionless(k, "value", v)
        return _strip_in(k, units[k], v)

    return {k: strip(k, v) for k, v in samples.items()}
