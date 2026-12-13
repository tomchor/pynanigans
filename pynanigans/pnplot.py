"""
The plotting methods that came before the `pn` accessor. They still work, but warn that
`da.pn.plot` replaces them.
"""
import xarray as xr

from ._deprecation import warn_replaced
from .utils import biject


def pnplot(darray, *, surjection=None, **kwargs):
    """
    Deprecated: use `darray.pn.plot(...)`.

    Bijects darray to rename the dimensions before calling plot().
    This makes plot easier as, instead of calling, `ds.u.plot(x="x_faa", y="z_aac")`,
    you can call `ds.pnplot(x="x", y="z")`
    """
    warn_replaced("DataArray.pnplot", "DataArray.pn.plot")
    return biject(darray, surjection=surjection).plot(**kwargs)
xr.DataArray.pnplot = pnplot

def _imshow(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.imshow(...)`. Wrapper around DataArray.plot.imshow """
    warn_replaced("DataArray.pnimshow", "DataArray.pn.plot.imshow")
    return biject(darray, surjection=surjection).plot.imshow(**kwargs)
xr.DataArray.pnimshow = _imshow

def _pcolormesh(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.pcolormesh(...)`. Wrapper around DataArray.plot.pcolormesh """
    warn_replaced("DataArray.pnpcolormesh", "DataArray.pn.plot.pcolormesh")
    return biject(darray, surjection=surjection).plot.pcolormesh(**kwargs)
xr.DataArray.pnpcolormesh = _pcolormesh

def _contour(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.contour(...)`. Wrapper around DataArray.plot.contour """
    warn_replaced("DataArray.pncontour", "DataArray.pn.plot.contour")
    return biject(darray, surjection=surjection).plot.contour(**kwargs)
xr.DataArray.pncontour = _contour

def _contourf(darray, *, surjection=None, **kwargs):
    """ Deprecated: use `darray.pn.plot.contourf(...)`. Wrapper around DataArray.plot.contourf """
    warn_replaced("DataArray.pncontourf", "DataArray.pn.plot.contourf")
    return biject(darray, surjection=surjection).plot.contourf(**kwargs)
xr.DataArray.pncontourf = _contourf
