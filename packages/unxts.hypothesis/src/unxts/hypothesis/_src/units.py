"""Unit strategies."""

__all__ = ("derived_units", "units")

import functools
import warnings
from typing import Any

from hypothesis import strategies as st

import unxt as u
from ._utils import draw_if_strategy
from .dimensions import named_dimensions


@functools.cache
def _composed(unit: u.AbstractUnit, /) -> tuple[u.AbstractUnit, ...]:
    """Return the first 20 composed forms of ``unit``, memoized.

    ``compose()`` is deterministic but slow (~2s for an 8-base unit), and
    ``derived_units`` would otherwise redo it on every draw. It can also
    overflow (e.g. Wb2, magnetic helicity); a strategy must not raise, so that
    yields no composed forms.
    """
    try:
        return tuple(unit.compose())[:20]
    except OverflowError:
        return ()


@st.composite
def derived_units(
    draw: st.DrawFn,
    base: str | u.AbstractUnit | st.SearchStrategy[u.AbstractUnit],
    /,
    *,
    integer_powers: bool | None = None,
    max_complexity: int | None = None,
) -> u.AbstractUnit:
    """Generate hypothesis strategy for units from a given base unit.

    This strategy generates units that are dimensionally equivalent to the input
    base unit: the base unit itself, or one of its composed forms.

    Parameters
    ----------
    draw : st.DrawFn
        Hypothesis draw function (automatically provided by @st.composite).
    base : str | u.AbstractUnit | st.SearchStrategy[u.AbstractUnit]
        Base unit (e.g., "m", "s", "kg") or a `hypothesis` strategy that
        generates such units.
    integer_powers, max_complexity : optional
        Deprecated: these never had an effect, and will be removed.

    Returns
    -------
    `unxt.AbstractUnit`
        A unit with the same physical dimension as the input.

    Examples
    --------
    >>> import hypothesis.strategies as st
    >>> from hypothesis import given
    >>> import unxts.hypothesis as ust
    >>> import unxt as u

    Generate units derived from a base unit:

    >>> @given(unit=ust.derived_units("m"))
    ... def test_length_units(unit):
    ...     assert u.dimension_of(unit) == u.dimension("length")

    Generate units from a strategy:

    >>> @given(unit=ust.derived_units(st.sampled_from(["km/s", "m/s^2"])))
    ... def test_velocity_derived(unit):
    ...     assert u.dimension_of(unit) in (
    ...         u.dimension("velocity"),
    ...         u.dimension("acceleration"),
    ...     )

    """
    if integer_powers is not None or max_complexity is not None:
        warnings.warn(
            "`integer_powers` and `max_complexity` never had an effect and are "
            "deprecated.",
            DeprecationWarning,
            stacklevel=2,
        )

    # Convert base to a unit if it's a string or draw from strategy
    base_unit = u.unit(draw_if_strategy(draw, base))

    # Collect all possible unit forms
    # 1. Start with the base unit
    candidates = [base_unit]

    # 2. Add composed forms (limited to first 20 to avoid huge search space)
    candidates.extend(_composed(base_unit))

    # Choose one of the candidate units
    return draw(st.sampled_from(candidates))


@st.composite
def units(
    draw: st.DrawFn,
    dimension: str
    | u.AbstractDimension
    | st.SearchStrategy[u.AbstractDimension] = named_dimensions(),  # noqa: B008
    /,
    **kwargs: Any,
) -> u.AbstractUnit:
    """Generate hypothesis strategy for units with a given physical dimension.

    This strategy generates units that are dimensionally equivalent to the input
    dimension by combining the dimension's base units and discovered composed
    forms.

    Parameters
    ----------
    draw : st.DrawFn
        Hypothesis draw function (automatically provided by @st.composite).
    dimension : str | apyu.PhysicalType
        Physical dimension (e.g., "velocity", "length") or a `hypothesis`
        strategy that generates such dimensions. Default is a strategy sampling
        from the Astropy physical types (see ``named_dimensions``).
    **kwargs : Any
        Additional keyword arguments passed to `derived_units()`.

    Returns
    -------
    unxt.AbstractUnit
        A unit with the same physical dimension as the input.

    Examples
    --------
    >>> import hypothesis.strategies as st
    >>> from hypothesis import given
    >>> import unxts.hypothesis as ust
    >>> import unxt as u

    >>> @given(unit=ust.units("velocity"))
    ... def test_velocity_units(unit):
    ...     assert u.dimension_of(unit) == u.dimension("velocity")

    >>> @given(unit=ust.units("length"))
    ... def test_length_units(unit):
    ...     dim = u.dimension_of(unit)
    ...     assert dim == u.dimension("length")

    The dimension argument can also be a strategy:

    >>> from hypothesis import strategies as st
    >>> @given(unit=ust.units(st.sampled_from(["length", "time", "mass"])))
    ... def test_multiple_dimensions(unit):
    ...     dim = u.dimension_of(unit)
    ...     assert dim in [
    ...         u.dimension("length"),
    ...         u.dimension("time"),
    ...         u.dimension("mass"),
    ...     ]

    Notes
    -----
    The strategy works by:

    1. Getting the canonical unit for the dimension
    2. Decomposing it into base SI units
    3. Finding composed forms using `.compose()`

    """
    # Convert to Dimension object, drawing if necessary
    dimension = u.dimension(draw_if_strategy(draw, dimension))

    # Get the canonical unit for this dimension
    base_unit = dimension._unit  # noqa: SLF001

    return draw(derived_units(base_unit, **kwargs))
