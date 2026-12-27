"""Datasets as they come out of NetCDF files."""

import numpy as np
import pytest
import unxts.interop.xarray  # noqa: F401  # registers the .unxt accessor
import xarray as xr

import unxt as u


@pytest.fixture
def ds():
    return xr.Dataset(
        {"t": (("lat", "x"), np.ones((2, 3)), {"units": "K"})},
        coords={
            "lat": ("lat", [10.0, 20.0], {"units": "degrees_north"}),
            "lon": ("x", [1.0, 2.0, 3.0], {"units": "degrees_east"}),
        },
    )


def test_cf_degrees(ds):
    q = ds.unxt.quantify()
    assert q.lon.data.unit == u.unit("deg")
    assert q.t.data.unit == u.unit("K")
    assert ds.lon.attrs == {"units": "degrees_east"}  # the input is unchanged


def test_an_attribute_that_does_not_parse(ds):
    ds.lon.attrs["units"] = "nonsense"
    with pytest.raises(ValueError, match="'nonsense' of 'lon'"):
        ds.unxt.quantify()
    with pytest.raises(ValueError, match="'nonsense' of 'lon'"):
        ds.t.unxt.quantify()
    assert ds.unxt.quantify(lon="deg").lon.data.unit == u.unit("deg")
    assert ds.t.unxt.quantify(lon="deg").lon.data.unit == u.unit("deg")
    assert ds.unxt.quantify(lon=None).lon.attrs == {"units": "nonsense"}


def test_data_attribute_that_does_not_parse():
    da = xr.DataArray([1.0], dims="x", attrs={"units": "nonsense"})
    with pytest.raises(ValueError, match="'nonsense' of the data"):
        da.unxt.quantify()
    assert da.unxt.quantify("m").data.unit == u.unit("m")


@pytest.mark.parametrize("get", [lambda ds: ds, lambda ds: ds.t])
def test_stacked_index_survives(ds, get):
    stacked = get(ds).stack(z=("lat", "x"))
    q = stacked.unxt.quantify()
    assert q.unstack().sizes == {"lat": 2, "x": 3}
    assert q.unxt.dequantify().unstack().sizes == {"lat": 2, "x": 3}


def test_encoding_survives(ds):
    ds.t.encoding = {"dtype": "int16", "scale_factor": 0.1}
    ds.lon.encoding = {"zlib": True}
    for obj in (ds.unxt.quantify(), ds.unxt.quantify().unxt.dequantify()):
        assert obj.t.encoding == {"dtype": "int16", "scale_factor": 0.1}
        assert obj.lon.encoding == {"zlib": True}
    assert ds.t.unxt.quantify().encoding == ds.t.encoding
