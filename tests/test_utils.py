import numpy as np
import pytest
import xarray as xr

from pynanigans.utils import biject, downsample, normalize_time_by, pnchunk, regular_indef_integrate


def test_biject(make_dataset):
    u = make_dataset(x_caa=10, y_aca=8, z_aac=6).u
    assert biject(u).dims == ("x", "y", "z")
    np.testing.assert_array_equal(biject(u).x.values, u.x_caa.values)

    # Only the dimensions along the coordinates given
    assert biject(u, "x", "z").dims == ("x", "y_aca", "z")


def test_biject_windowed_and_other_dimensions():
    """biject names a dimension after its coordinate, also the dimension of a windowed field, and leaves the others"""
    u = xr.DataArray(np.zeros((2, 3, 4, 5)), dims=["time", "z_aac_2", "y_afa", "particle_id"])
    assert biject(u).dims == ("time", "z", "y", "particle_id")
    assert biject(u, "y").dims == ("time", "z_aac_2", "y", "particle_id")


def test_surjection_is_a_keyword():
    """A dict passed to a pn function positionally, as to xarray's sel, is an error rather than a surjection"""
    u = xr.DataArray(np.arange(4.0), dims="x_caa", coords=dict(x_caa=np.arange(4.0)))
    with pytest.raises(TypeError):
        u.pnsel({"x": 1.0})

    # An explicit surjection is still taken
    assert float(u.pnsel(x=1.0, surjection={"x_caa": "x"})) == 1.0
    assert biject(u, surjection={"x_caa": "east"}).dims == ("east",)


def test_pn_functions_are_named(make_dataset):
    """The pn functions are methods of DataArrays and Datasets, with the names and docstrings of functions"""
    for name in ("sel", "isel", "diff", "differentiate", "sum", "integrate", "mean", "std", "var", "max", "min", "median"):
        method = getattr(xr.DataArray, "pn" + name)
        assert method is getattr(xr.Dataset, "pn" + name)
        assert method.__name__ == "pn" + name
        assert f"`{name}()`" in method.__doc__

    u = make_dataset(x_caa=10, z_aac=6).u
    np.testing.assert_allclose(u.pnmean("x").values, u.mean("x_caa").values)
    np.testing.assert_allclose(u.pnmean().values, u.mean().values)


def test_regular_indef_integrate():
    t = xr.DataArray(np.arange(0, 5, 0.5), dims="t")
    f = xr.full_like(t, 2.0).assign_coords(t=t)
    np.testing.assert_allclose(regular_indef_integrate(f, "t").values, np.arange(1, 11))


def test_normalize_time_by(make_dataset):
    u = make_dataset(time=np.arange(10).astype("timedelta64[ns]"), x_caa=3).u
    result = normalize_time_by(u, seconds=1)
    assert result.time.dtype == "float64"
    assert result.time.attrs["units"] == "seconds"


@pytest.mark.parametrize("time", [np.arange(0, 600, 60).astype("timedelta64[s]"),   # timedeltas of any resolution
                                  np.arange(0, 600, 60).astype("timedelta64[ms]") * 1000,
                                  np.arange(0, 600, 60, dtype=np.float32),            # seconds, undecoded
                                  np.arange(0, 600, 60, dtype=np.int64)])
def test_normalize_time_by_types_of_time(time):
    u = xr.DataArray(np.random.rand(10), dims="time", coords=dict(time=time))
    result = normalize_time_by(u, seconds=60, new_units="minutes")
    np.testing.assert_allclose(result.time.values, np.arange(10))
    assert result.time.dtype == np.float64
    assert result.time.attrs == dict(units="minutes")


def test_normalize_time_by_unknown_type():
    u = xr.DataArray(np.random.rand(3), dims="time", coords=dict(time=["a", "b", "c"]))
    with pytest.raises(TypeError):
        normalize_time_by(u)


def test_downsample(make_dataset):
    result = downsample(make_dataset(x_caa=100, y_aca=100).u, x_caa=50, y_aca=50)
    assert len(result.x_caa) == 50
    assert len(result.y_aca) == 50


def test_pnchunk(make_dataset):
    ds = make_dataset(time=np.arange(100).astype("timedelta64[ns]"), x_caa=10, y_aca=10, z_aac=10)

    # 10 times of 10³ points each in a chunk
    result = pnchunk(ds.u, maxsize_4d=10_000)
    assert result.chunks[0] == (10,) * 10

    # A Dataset is chunked as a whole, by chunks the size of which its variable `u` sets
    ds["v"] = 2 * ds.u
    result = pnchunk(ds, maxsize_4d=10_000)
    assert isinstance(result, xr.Dataset)
    assert result.u.chunks[0] == result.v.chunks[0] == (10,) * 10

    # Never less than one time in a chunk
    assert pnchunk(ds.u, maxsize_4d=1).chunks[0] == (1,) * 100
