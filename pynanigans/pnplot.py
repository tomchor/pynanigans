"""
The plotting methods that came before the `pn` accessor. They still work, but warn that
`da.pn.plot` replaces them.
"""
import warnings

import xarray as xr

from .utils import biject


def _deprecated(name, replacement):
    warnings.warn(f"DataArray.{name}() is deprecated and will be removed in a future version of pynanigans. "
                  f"Use DataArray.{replacement}() instead, which takes the same arguments.",
                  FutureWarning, stacklevel=3)


def pnplot(darray, *, surjection=None, **kwargs):
    """
    Deprecated: use `darray.pn.plot(...)`.

    Bijects darray to rename the dimensions before calling plot().
    This makes plot easier as, instead of calling, `ds.u.plot(x="x_faa", y="z_aac")`,
    you can call `ds.pnplot(x="x", y="z")`
    """
    _deprecated("pnplot", "pn.plot")
    return biject(darray, surjection=surjection).plot(**kwargs)
xr.DataArray.pnplot = pnplot

def _imshow(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.imshow(...)`. Wrapper around DataArray.plot.imshow """
    _deprecated("pnimshow", "pn.plot.imshow")
    return biject(darray, surjection=surjection).plot.imshow(**kwargs)
xr.DataArray.pnimshow = _imshow

def _pcolormesh(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.pcolormesh(...)`. Wrapper around DataArray.plot.pcolormesh """
    _deprecated("pnpcolormesh", "pn.plot.pcolormesh")
    return biject(darray, surjection=surjection).plot.pcolormesh(**kwargs)
xr.DataArray.pnpcolormesh = _pcolormesh

def _contour(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.contour(...)`. Wrapper around DataArray.plot.contour """
    _deprecated("pncontour", "pn.plot.contour")
    return biject(darray, surjection=surjection).plot.contour(**kwargs)
xr.DataArray.pncontour = _contour

def _contourf(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.contourf(...)`. Wrapper around DataArray.plot.contourf """
    _deprecated("pncontourf", "pn.plot.contourf")
    return biject(darray, surjection=surjection).plot.contourf(**kwargs)
xr.DataArray.pncontourf = _contourf
