"""Tests for `log_prob`."""

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from numpyro.infer.util import log_density
from unxts.interop.numpyro import UnitfulError, log_prob, unitful

import unxt as u

Q = u.Q


@pytest.mark.parametrize(
    ("d", "bare"),
    [
        (dist.Normal(Q(5e3, "pc"), Q(2.0, "kpc")), dist.Normal(5.0, 2.0)),
        (dist.Uniform(Q(1.0, "kpc"), Q(9.0, "kpc")), dist.Uniform(1.0, 9.0)),
        (dist.HalfNormal(Q(3.0, "kpc")), dist.HalfNormal(3.0)),
        (dist.Gamma(2.0, Q(0.5, "1 / kpc")), dist.Gamma(2.0, 0.5)),
        (
            dist.TruncatedNormal(Q(5.0, "kpc"), Q(2.0, "kpc"), low=Q(0.0, "kpc")),
            dist.TruncatedNormal(5.0, 2.0, low=0.0),
        ),
        (
            dist.Normal(Q(jnp.arange(3.0), "kpc"), Q(2.0, "kpc")).to_event(1),
            dist.Normal(jnp.arange(3.0), 2.0).to_event(1),
        ),
    ],
)
def test_matches_the_bare_distribution(d, bare, usys):
    got = log_prob(d, Q(6e3, "pc"), usys)
    assert not isinstance(got, u.AbstractQuantity)
    np.testing.assert_allclose(got, bare.log_prob(6.0), rtol=1e-6)


def test_the_density_is_per_unit_of_usys():
    d, x = dist.Normal(Q(5.0, "kpc"), Q(2.0, "kpc")), Q(6.0, "kpc")
    si = u.unitsystem("m", "s", "kg", "rad")
    kpc = u.ustrip("m", Q(1.0, "kpc"))
    diff = log_prob(d, x, "galactic") - log_prob(d, x, si)
    np.testing.assert_allclose(diff, np.log(kpc), rtol=1e-5)


def test_bare_distribution_and_value(usys):
    got = log_prob(dist.Normal(0.0, 1.0), 0.5, usys)
    assert got == dist.Normal(0.0, 1.0).log_prob(0.5)


def test_von_mises_is_in_radians():
    usys = u.unitsystem("kpc", "Myr", "Msun", "deg")
    got = log_prob(dist.VonMises(Q(90.0, "deg"), 2.0), Q(60.0, "deg"), usys)
    exp = dist.VonMises(np.pi / 2, 2.0).log_prob(np.pi / 3)
    np.testing.assert_allclose(got, exp, rtol=1e-6)


def test_a_family_without_a_rule_needs_its_unit(usys):
    d, x = dist.LogNormal(0.0, 1.0), Q(2e3, "pc")
    np.testing.assert_allclose(
        log_prob(d, x, usys, unit="kpc"), d.log_prob(2.0), rtol=1e-6
    )
    with pytest.raises(UnitfulError, match=r"expected dimensionless.*pass unit=\."):
        log_prob(d, x, usys)


def test_the_unit_sets_the_dimension(usys):
    d = dist.LogNormal(0.0, 1.0)
    got = log_prob(d, Q(2e3, "kyr"), usys, unit="Myr")
    np.testing.assert_allclose(got, d.log_prob(2.0), rtol=1e-6)


@pytest.mark.parametrize(
    ("d", "x", "match"),
    [
        (dist.Normal(Q(0.0, "kpc"), Q(1.0, "kpc")), 1.0, "value is bare"),
        (dist.Normal(Q(0.0, "kpc"), Q(1.0, "kpc")), Q(1.0, "s"), "has dimension"),
        (dist.Normal(1.0, Q(1.0, "kpc")), Q(1.0, "kpc"), "'loc' is bare"),
    ],
)
def test_errors(d, x, match, usys):
    with pytest.raises(UnitfulError, match=match):
        log_prob(d, x, usys)


@pytest.mark.parametrize(
    ("d", "unit", "match"),
    [
        (dist.LogNormal(0.0, 1.0), "pc", r"pass unit='kpc'\.$"),
        (dist.LogNormal(0.0, 1.0), "nonsense", "unit= takes a dimension or a unit"),
        (dist.LogNormal(Q(0.0, "kpc"), 1.0), None, r"usys and pass unit='kpc'\.$"),
    ],
)
def test_errors_name_the_unit_argument(d, unit, match, usys):
    """The `units=` of `unitful` cannot reach this site."""
    with pytest.raises(UnitfulError, match=match) as e:
        log_prob(d, Q(1.0, "kpc"), usys, unit=unit)
    assert "Site 'log_prob'" in str(e.value)
    assert "units=" not in str(e.value)
    assert "to unitful" not in str(e.value)


@pytest.mark.parametrize("d", [dist.Normal(Q(0.0, "kpc"), Q(1.0, "kpc")), dist.Delta()])
def test_a_missing_value_raises(d, usys):
    """In a seeded model it would be drawn at random."""
    with handlers.seed(rng_seed=0), pytest.raises(TypeError, match="needs a value"):
        log_prob(d, None, usys)


@pytest.mark.parametrize(
    ("d", "unit"),
    [
        (dist.Normal(0.0, 1.0), None),
        (dist.Poisson(3.0), None),
        (dist.LogNormal(0.0, 1.0), "dimensionless"),
    ],
    ids=["has-a-rule", "a-count", "unit-given"],
)
def test_no_advice_to_pass_a_unit_that_cannot_help(d, unit, usys):
    with pytest.raises(UnitfulError, match=r"expected dimensionless\.$"):
        log_prob(d, Q(1.0, "kpc"), usys, unit=unit)


def test_a_missing_unit_system_raises():
    with pytest.raises(TypeError, match=r"usys must be a unit system.*None"):
        log_prob(dist.Normal(0.0, 1.0), 0.5, None)


def test_distribution_and_value_are_positional_only(usys):
    with pytest.raises(TypeError, match="positional-only"):
        log_prob(d=dist.Normal(0.0, 1.0), value=0.5, usys=usys)


def test_unit_is_keyword_only(usys):
    with pytest.raises(TypeError, match="positional"):
        log_prob(dist.LogNormal(0.0, 1.0), Q(1.0, "kpc"), usys, "kpc")


def test_jit_grad_and_vmap(usys):
    d = dist.Normal(Q(5.0, "kpc"), Q(2.0, "kpc"))

    def f(x):
        return log_prob(d, Q(x, "kpc"), usys)

    np.testing.assert_allclose(jax.jit(jax.grad(f))(6.0), -0.25)
    xs = jnp.arange(3.0)
    np.testing.assert_allclose(jax.vmap(f)(xs), dist.Normal(5.0, 2.0).log_prob(xs))


def test_inside_a_model(usys):
    """The correction from a proposal to a prior, in a plate and seen by no handler."""
    prior = dist.Normal(Q(10.0, "kpc"), Q(5.0, "kpc"))
    proposal = dist.Normal(Q(10.0, "kpc"), Q(1.0, "kpc"))

    def model():
        with numpyro.plate("n", 3), handlers.scale(scale=2.0):
            d = numpyro.sample("d", proposal)
            w = log_prob(prior, d, usys) - log_prob(proposal, d, usys)
            assert w.shape == (3,)
            numpyro.factor("w", w)

    x = jnp.array([8.0, 10.0, 12.0])
    got, trace = log_density(unitful(model, usys), (), {}, {"d": x})
    assert set(trace) == {"n", "d", "w"}
    exp = 2 * dist.Normal(10.0, 5.0).log_prob(x).sum()
    np.testing.assert_allclose(got, exp, rtol=1e-6)
