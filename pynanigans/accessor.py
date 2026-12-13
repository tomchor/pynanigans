"""
The `pn` accessor of DataArrays, in the style of `da.plot` and `da.hvplot`:

    da.plot(x="x_faa", y="z_aac")    # xarray, with the names of the dimensions in the file
    da.pn.plot(x="x", y="z")         # xarray, with the coordinates the dimensions are along
    da.pn.plot.contourf(x="x")       # and so on for each of xarray's plotting methods
"""
import xarray as xr

from .utils import biject


@xr.register_dataarray_accessor("pn")
class PnAccessor:
    """pynanigans' functions on a DataArray from the output of Oceananigans."""

    def __init__(self, darray):
        self._darray = darray

    @property
    def plot(self):
        """
        xarray's plotting, with each dimension named after its coordinate, such as `x` for
        `x_faa` and `z_aac`: `da.pn.plot(x="x", y="z")`, `da.pn.plot.contourf(x="x")`,
        `da.pn.plot.line(y="z")`, ... It is the `plot` of `biject(da)`, so it has every plotting
        method of the installed xarray, and takes the same arguments.
        """
        return biject(self._darray).plot
