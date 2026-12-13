"""
The `pn` accessor of DataArrays and Datasets, in the style of `da.plot` and `da.hvplot`:
pynanigans' functions, which take the coordinate each dimension is along rather than its
name in the file.

    da.plot(x="x_faa", y="z_aac")         # xarray, with the names of the dimensions in the file
    da.pn.plot(x="x", y="z")              # xarray, with the coordinates the dimensions are along
    da.pn.plot.contourf(x="x")            # and so on for each of xarray's plotting methods
    da.pn.sel(z=-10, method="nearest")    # xarray's selections and reductions too
    da.pn.mean("x")

The selections and reductions rename only the dimensions that they are given, so that the
others keep the names that the xgcm grid knows them by.
"""
import xarray as xr

from .dimensions import physical_names
from .utils import biject, chunk_in_time, downsample, normalize_time_by, regular_indef_integrate


def _by_keys(name, function=None, takes_dict=True):
    """
    The accessor's version of xarray's method `name`, or of `function`, which takes the
    dimensions as keyword arguments (and as a dict, if `takes_dict`): sel, isel, downsample.
    """
    def method(self, indexers=None, *, surjection=None, **kwargs):
        if indexers is not None and not takes_dict:
            raise TypeError(f"{name}() takes the dimensions as keyword arguments only")
        if surjection is None:
            surjection = physical_names(self._obj.dims)
        coordinates = set(surjection.values())
        given = [ key for key in [ *(indexers or {}), *kwargs ] if key in coordinates ]
        # (biject renames every dimension when it isn't given any)
        renamed = biject(self._obj, *given, surjection=surjection) if given else self._obj

        args = () if indexers is None else (indexers,)
        if function is None:
            return getattr(renamed, name)(*args, **kwargs)
        return function(renamed, *args, **kwargs)

    return _named(method, name, function)


def _along(name, argument, function=None):
    """
    The accessor's version of xarray's method `name`, or of `function`, which takes the
    dimensions as its first argument, `argument`: mean, sum, diff, integrate, ... Without
    it, as in `da.pn.mean()`, every dimension is renamed.
    """
    def method(self, *args, surjection=None, **kwargs):
        dims = args[0] if args else kwargs.get(argument)
        if dims is None:
            dims = ()
        elif isinstance(dims, str):
            dims = (dims,)
        renamed = biject(self._obj, *dims, surjection=surjection)

        if function is None:
            return getattr(renamed, name)(*args, **kwargs)
        return function(renamed, *args, **kwargs)

    return _named(method, name, function)


def _named(method, name, function):
    method.__name__ = method.__qualname__ = name
    called = f"pynanigans' `{function.__name__}`" if function else f"xarray's `{name}`"
    method.__doc__ = (f"{called}, which takes the coordinate each dimension is along (such as `x` for "
                      f"`x_faa`) as well as the dimension's name. It renames the dimensions it is given.")
    return method


class PnAccessor:
    """pynanigans' functions on a Dataset or a DataArray from the output of Oceananigans."""

    def __init__(self, obj):
        self._obj = obj

    def biject(self, *args, surjection=None):
        """The object with each dimension named after its coordinate, or only those given (see `pynanigans.biject`)."""
        return biject(self._obj, *args, surjection=surjection)

    def chunk(self, maxsize_4d=1000**2, sample_var="u", round_func=round):
        """The object chunked in time, in chunks of about `maxsize_4d` points (see `pynanigans.chunk_in_time`)."""
        return chunk_in_time(self._obj, maxsize_4d=maxsize_4d, sample_var=sample_var, round_func=round_func)

    def normalize_time_by(self, seconds=1, new_units="seconds"):
        """The object with its time in units of `seconds` seconds (see `pynanigans.normalize_time_by`)."""
        return normalize_time_by(self._obj, seconds=seconds, new_units=new_units)

    # Selections
    sel = _by_keys("sel")
    isel = _by_keys("isel")
    downsample = _by_keys("downsample", downsample, takes_dict=False)

    # Differences and derivatives
    diff = _along("diff", "dim")
    differentiate = _along("differentiate", "coord")
    integrate = _along("integrate", "coord")
    regular_indef_integrate = _along("regular_indef_integrate", "dim", regular_indef_integrate)

    # Reductions
    sum = _along("sum", "dim")
    mean = _along("mean", "dim")
    std = _along("std", "dim")
    var = _along("var", "dim")
    max = _along("max", "dim")
    min = _along("min", "dim")
    median = _along("median", "dim")


class PnDataArrayAccessor(PnAccessor):
    """pynanigans' functions on a DataArray from the output of Oceananigans, plotting included."""

    @property
    def plot(self):
        """
        xarray's plotting, with each dimension named after its coordinate, such as `x` for
        `x_faa` and `z_aac`: `da.pn.plot(x="x", y="z")`, `da.pn.plot.contourf(x="x")`,
        `da.pn.plot.line(y="z")`, ... It is the `plot` of `biject(da)`, so it has every plotting
        method of the installed xarray, and takes the same arguments.
        """
        return biject(self._obj).plot


xr.register_dataset_accessor("pn")(PnAccessor)
xr.register_dataarray_accessor("pn")(PnDataArrayAccessor)
