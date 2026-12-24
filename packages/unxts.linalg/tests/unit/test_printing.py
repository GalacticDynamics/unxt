"""Tests for QuantityMatrix printing with wadler-lindig."""

import jax.numpy as jnp
import pytest
import wadler_lindig as wl
from unxts.linalg import QM, QuantityMatrix, UnitsMatrix


class TestQuantityMatrixShortName:
    """Short-name / pretty-printing behavior specific to ``QuantityMatrix``."""

    def test_quantitymatrix_short_name(self):
        """``QuantityMatrix`` (``QM``) has short_name 'QM'."""
        assert hasattr(QuantityMatrix, "short_name")
        assert QuantityMatrix.short_name == "QM"
        assert QM.short_name == "QM"

    def test_uses_full_name_by_default(self):
        """``QuantityMatrix`` uses its full name by default."""
        qv = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "s", "kg"))
        result = wl.pformat(qv)
        assert result.startswith("QuantityMatrix")
        assert not result.startswith("QM(")

    def test_use_short_name_true(self):
        """``QuantityMatrix`` uses its short name 'QM'."""
        qv = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "s", "kg"))
        result = wl.pformat(qv, use_short_name=True)
        assert result.startswith("QM(")
        assert "unit='(m, s, kg)'" in result


class TestUnitsMatrixFormat:
    """``UnitsMatrix`` takes a format spec, which it used to refuse."""

    def test_empty_spec_is_repr(self):
        units = UnitsMatrix(("m", "s", "kg"))
        assert f"{units}" == repr(units) == 'UnitsMatrix("(m, s, kg)")'

    def test_markups_wrap_the_structure(self):
        units = UnitsMatrix((("m", "s"), ("kg", "rad")))
        assert f"{units:bare}" == "((m, s), (kg, rad))"
        assert f"{units:latex}" == "$((m, s), (kg, rad))$"
        assert f"{units:html}" == "<span>((m, s), (kg, rad))</span>"

    def test_bad_spec_raises(self):
        with pytest.raises(ValueError, match="nonsense"):
            f"{UnitsMatrix(('m', 's')):nonsense}"


class TestQuantityMatrixMarkup:
    """The IPython representations route through the ``wadler_lindig_parts`` engine."""

    def test_latex_does_not_eat_characters(self):
        r"""Regression: the old ``[1:-1]`` slice assumed ``$...$`` wrapping.

        ``UnitsMatrix`` has no ``_repr_latex_``, so the fallback ``__repr__``
        was sliced and lost its first and last characters, producing
        ``... \; nitsMatrix("(m, s, kg)"``.
        """
        qm = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "s", "kg"))
        assert qm._repr_latex_() == r"$[1.,~2.,~3.] \; (m, s, kg)$"

    def test_html_shows_the_unit_structure(self):
        qm = QuantityMatrix(jnp.array([1.0, 2.0, 3.0]), unit=("m", "s", "kg"))
        assert qm._repr_html_() == (
            "<span>[1., 2., 3.]</span> * <span>(m, s, kg)</span>"
        )
