import warnings

import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh
from matplotlib.contour import QuadContourSet
from matplotlib.image import AxesImage

import pynanigans  # registers DataArray.pn


@pytest.fixture
def u():
    """u at the x faces and the z cell centers of a grid stretched in z"""
    x_faa = np.linspace(0, 1, 9)[:-1]
    z_aac = -np.linspace(0, 1, 6) ** 2
    return xr.DataArray(np.random.rand(z_aac.size, x_faa.size), dims=["z_aac", "x_faa"],
                        coords=dict(z_aac=z_aac, x_faa=x_faa), name="u")


def test_plot_accessor(u):
    """da.pn.plot is xarray's plot, with each dimension named after its coordinate"""
    assert isinstance(u.pn.plot(x="x", y="z"), QuadMesh)
    assert isinstance(u.pn.plot.pcolormesh(x="x", y="z"), QuadMesh)
    assert isinstance(u.pn.plot.contourf(x="x", y="z"), QuadContourSet)
    assert isinstance(u.pn.plot.contour(x="x", y="z"), QuadContourSet)
    assert isinstance(u.pn.plot.imshow(x="x", y="z"), AxesImage)

    line, = u.isel(x_faa=0).pn.plot.line(y="z")
    np.testing.assert_array_equal(line.get_ydata(), u.z_aac.values)

    # The names in the file, and others, are not dimensions of what it plots
    for x in ("x_faa", "invalid_dim"):
        with pytest.raises(ValueError):
            u.pn.plot(x=x, y="z")


def test_plot_accessor_has_xarray_methods(u):
    """da.pn.plot has every plotting method that the installed xarray has"""
    methods = [ name for name in dir(u.plot) if not name.startswith("_") ]
    assert {"contourf", "pcolormesh", "line", "hist"} <= set(methods)
    for name in methods:
        assert callable(getattr(u.pn.plot, name)), name


@pytest.mark.parametrize("old, new", [("pnplot", None),
                                      ("pnpcolormesh", "pcolormesh"),
                                      ("pncontour", "contour"),
                                      ("pncontourf", "contourf"),
                                      ("pnimshow", "imshow")])
def test_deprecated_methods(u, old, new):
    """The methods that came before the accessor still plot what it plots, and warn that it replaces them"""
    replacement = "pn.plot" + ("." + new if new else "")
    with pytest.warns(FutureWarning, match=replacement.replace(".", r"\.") + r"\(\)") as caught:
        artist = getattr(u, old)(x="x", y="z")

    # The warning points to the call
    assert caught[0].filename == __file__

    expected = u.pn.plot(x="x", y="z") if new is None else getattr(u.pn.plot, new)(x="x", y="z")
    assert type(artist) is type(expected)


def test_deprecated_methods_take_a_surjection(u):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        assert isinstance(u.pnplot(x="east", y="z", surjection=dict(x_faa="east", z_aac="z")), QuadMesh)
