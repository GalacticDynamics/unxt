"""Tests for the unxts.hypothesis strategies."""

import pytest
import unxts.hypothesis
from hypothesis import given, strategies as st

import unxt as u


@given(q=unxts.hypothesis.quantities(unit="km/s"))
def test_a_strategy_produces_a_quantity(q):
    assert q.unit == u.unit("km/s")


@given(dim=unxts.hypothesis.named_dimensions())
def test_named_dimensions_strategy(dim):
    assert u.dimension_of(dim) is dim


@given(unit=unxts.hypothesis.units("length"))
def test_units_strategy(unit):
    assert u.dimension_of(unit) == u.dimension("length")


# The strategy builds a unit system, and beartype (enabled in this suite via
# `UNXT_ENABLE_RUNTIME_TYPECHECKING`) samples container items with the global
# `random`, which Hypothesis deprecates inside a strategy. Not our randomness.
@pytest.mark.filterwarnings("ignore::hypothesis.errors.HypothesisDeprecationWarning")
@given(usys=unxts.hypothesis.unitsystems("m", "s", "kg", "rad"))
def test_unitsystems_strategy(usys):
    assert isinstance(usys, u.AbstractUnitSystem)


@given(angle=unxts.hypothesis.angles())
def test_angles_strategy(angle):
    assert isinstance(angle, u.Angle)


@given(
    angle=unxts.hypothesis.angles(
        wrap_to=st.just((u.Q(0, "deg"), u.Q(360, "deg"))), unit="deg"
    )
)
def test_angles_strategy_wrapped(angle):
    assert 0 <= float(angle.ustrip("deg")) < 360


@given(
    q=unxts.hypothesis.wrap_to(
        unxts.hypothesis.quantities("deg"),
        min=st.just(u.Q(0, "deg")),
        max=st.just(u.Q(360, "deg")),
    )
)
def test_wrap_to_strategy(q):
    assert 0 <= float(q.ustrip("deg")) < 360


@pytest.mark.parametrize("option", [{"max_complexity": 9}, {"integer_powers": True}])
def test_derived_units_deprecated_options(option):
    """The options never did anything, and ``max_complexity=9`` crashed."""

    @given(unit=unxts.hypothesis.derived_units("m", **option))
    def check(unit):
        assert u.dimension_of(unit) == u.dimension("length")

    with pytest.warns(DeprecationWarning, match="never had an effect"):
        check()


@given(unit=unxts.hypothesis.derived_units("m*s*kg*A*K*mol*cd*rad"))
def test_derived_units_when_every_si_base_is_used(unit):
    assert u.dimension_of(unit) == u.dimension_of(u.unit("m*s*kg*A*K*mol*cd*rad"))


@given(unit=unxts.hypothesis.units("magnetic helicity"))
def test_units_when_compose_overflows(unit):
    """Astropy's ``Wb2.compose()`` raises ``OverflowError``."""
    assert u.dimension_of(unit) == u.dimension("magnetic helicity")


@given(
    q=unxts.hypothesis.quantities(
        "m",
        shape=2,
        elements=st.just(2.0),
        static_value=True,
        quantity_cls=u.Quantity,
    )
)
def test_quantities_static_value_and_elements(q):
    """Given elements are used, and ``static_value`` wraps them."""
    assert isinstance(q.value, u.quantity.StaticValue)
    assert (q.value.array == 2.0).all()
