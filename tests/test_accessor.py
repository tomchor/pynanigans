"""The pn accessor's selections, reductions and other functions. Its plotting is tested in test_plot.py."""
import numpy as np
import pytest
import xarray as xr

import pynanigans
from pynanigans.accessor import PnAccessor, PnDataArrayAccessor
from pynanigans.utils import biject, regular_indef_integrate

REDUCTIONS = ["sum", "mean", "std", "var", "max", "min", "median"]


@pytest.fixture
def u(make_dataset):
    """u at the x faces, the y cell centers and the z cell centers"""
    return make_dataset(x_faa=8, y_aca=6, z_aac=4).u


def test_accessors(u):
    assert isinstance(u.pn, PnDataArrayAccessor)
    assert isinstance(u.to_dataset().pn, PnAccessor)
    assert not hasattr(u.to_dataset().pn, "plot")  # plotting is for DataArrays


def test_selections(u):
    """sel and isel take the coordinates of the dimensions, as keyword arguments or as a dict, and rename only those"""
    x = float(u.x_faa[3])
    expected = u.sel(x_faa=x).rename(x_faa="x")
    xr.testing.assert_identical(u.pn.sel(x=x), expected)
    xr.testing.assert_identical(u.pn.sel({"x": x}), expected)
    xr.testing.assert_identical(u.pn.sel(x=x + 1e-3, method="nearest"), expected)
    assert u.pn.sel(x=x).dims == ("y_aca", "z_aac")

    xr.testing.assert_identical(u.pn.isel(x=slice(0, 2), z=-1), u.isel(x_faa=slice(0, 2), z_aac=-1).rename(x_faa="x", z_aac="z"))
    xr.testing.assert_identical(u.pn.isel({"x": 0}), u.isel(x_faa=0).rename(x_faa="x"))
    assert u.pn.isel(x=slice(0, 2)).dims == ("x", "y_aca", "z_aac")

    # The names in the file still work
    xr.testing.assert_identical(u.pn.sel(x_faa=x), u.sel(x_faa=x))


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_reductions(u, reduction):
    """The reductions take the coordinates of the dimensions, and rename only those"""
    reduce = getattr(u.pn, reduction)
    xr.testing.assert_identical(reduce("x"), getattr(u, reduction)("x_faa"))
    xr.testing.assert_identical(reduce(("x", "z")), getattr(u, reduction)(("x_faa", "z_aac")))
    xr.testing.assert_identical(reduce(dim=["x", "z"]), getattr(u, reduction)(dim=["x_faa", "z_aac"]))
    xr.testing.assert_identical(reduce(), getattr(u, reduction)())
    assert reduce("x").dims == ("y_aca", "z_aac")


def test_differences_and_integrals(u):
    xr.testing.assert_identical(u.pn.diff("x"), u.diff("x_faa").rename(x_faa="x"))
    xr.testing.assert_identical(u.pn.diff(dim="x", n=2), u.diff("x_faa", n=2).rename(x_faa="x"))
    assert u.pn.diff("x").dims == ("x", "y_aca", "z_aac")

    xr.testing.assert_identical(u.pn.differentiate("z"), u.differentiate("z_aac").rename(z_aac="z"))
    xr.testing.assert_identical(u.pn.differentiate(coord="z"), u.differentiate("z_aac").rename(z_aac="z"))
    xr.testing.assert_identical(u.pn.integrate("z"), u.integrate("z_aac"))
    xr.testing.assert_identical(u.pn.integrate(coord=("x", "z")), u.integrate(("x_faa", "z_aac")))
    xr.testing.assert_identical(u.pn.regular_indef_integrate("z"), regular_indef_integrate(u, "z_aac").rename(z_aac="z"))


def test_biject_and_downsample(u):
    xr.testing.assert_identical(u.pn.biject(), biject(u))
    assert u.pn.biject("x").dims == ("x", "y_aca", "z_aac")

    assert u.pn.downsample(x=4).sizes["x"] == 4
    assert u.pn.downsample(x_faa=4).sizes["x_faa"] == 4  # the names in the file still work
    with pytest.raises(TypeError):
        u.pn.downsample({"x": 4})


def test_time(make_dataset):
    ds = make_dataset(time=np.arange(0, 600, 60).astype("timedelta64[s]"), x_faa=10, z_aac=10)

    assert ds.pn.normalize_time_by(seconds=60, new_units="minutes").time.attrs == dict(units="minutes")
    np.testing.assert_allclose(ds.u.pn.normalize_time_by(seconds=60).time.values, np.arange(10))

    # 2 times of 10² points each in a chunk
    chunked = ds.pn.chunk(maxsize_4d=200)
    assert isinstance(chunked, xr.Dataset)
    assert chunked.u.chunks[0] == (2,) * 5
    assert ds.u.pn.chunk(maxsize_4d=200).chunks[0] == (2,) * 5


def test_datasets(make_dataset):
    """Datasets have the same functions, other than plotting"""
    ds = make_dataset(x_faa=8, z_aac=4)
    xr.testing.assert_identical(ds.pn.mean("x"), ds.mean("x_faa"))
    xr.testing.assert_identical(ds.pn.isel(z=0), ds.isel(z_aac=0).rename(z_aac="z"))
    xr.testing.assert_identical(ds.pn.biject(), biject(ds))


def test_surjection(u):
    """A surjection, which maps the names of the dimensions to those to use, replaces the coordinates"""
    surjection = dict(x_faa="east")
    x = float(u.x_faa[3])
    xr.testing.assert_identical(u.pn.sel(east=x, surjection=surjection), u.sel(x_faa=x).rename(x_faa="east"))
    xr.testing.assert_identical(u.pn.mean("east", surjection=surjection), u.mean("x_faa"))


def test_methods_are_documented():
    for name in ["sel", "isel", "diff", "differentiate", "integrate", *REDUCTIONS]:
        method = getattr(PnAccessor, name)
        assert method.__name__ == name
        assert f"xarray's `{name}`" in method.__doc__
    assert "pynanigans' `downsample`" in PnAccessor.downsample.__doc__


#####
##### The interfaces that the accessor replaced, which pynanigans 0.5.0 removed
#####

OLD_METHODS = ["pnplot", "pnimshow", "pnpcolormesh", "pncontour", "pncontourf", "pnchunk", "pnsel", "pnisel",
               "pndiff", "pndifferentiate", "pnintegrate", *[ f"pn{reduction}" for reduction in REDUCTIONS ]]


@pytest.mark.parametrize("name", [*OLD_METHODS, "biject"])
def test_old_methods_are_gone(name):
    assert not hasattr(xr.DataArray, name)
    assert not hasattr(xr.Dataset, name)


@pytest.mark.parametrize("name", [*OLD_METHODS, "pnplot", "surjection"])
def test_old_functions_are_gone(name):
    assert not hasattr(pynanigans, name)
