import numpy as np
import xarray as xr

from ._deprecation import warn_replaced
from .dimensions import physical_names
from .grids import get_grid

__all__ = ["surjection", "biject", "regular_indef_integrate", "normalize_time_by", "downsample", "chunk_in_time",
           "open_simulation",
           # Deprecated: the pn accessor replaces them (da.pn.sel, ...)
           "pnchunk", "pnsel", "pnisel", "pndiff", "pndifferentiate",
           "pnsum", "pnintegrate", "pnmean", "pnstd", "pnvar", "pnmax", "pnmin", "pnmedian"]

# The physical dimension of each dimension of a grid's cells. `biject` and the pn functions
# take such a mapping as `surjection`, and by default build it from the names of the
# dimensions they are given, which also covers the dimensions of windowed fields (z_aaf_2).
surjection = dict(x_caa="x",
                  x_faa="x",
                  y_aca="y",
                  y_afa="y",
                  z_aac="z",
                  z_aaf="z",
                  )


def biject(darray, *args, surjection=None):
    """
    Renames darray so that the dimension names actually correspond to the physical
    dimensions, instead of being the name of the grid meshes in Oceananigans.
    If `*args` is provided, only those dimensions will be renamed. If not, `x`, `y`
    and `z` will be automatically renamed.

    This makes calling functions easier as instead of calling `darray.u.plot(x='x_faa', y='z_aac')`,
    you can call `darray.pn.plot(x='x', y='z')`
    """
    if surjection is None:
        surjection = physical_names(darray.dims)
    da_dims = darray.dims
    if args:
        bijection = { da_dim : dim for da_dim, dim in surjection.items() if (da_dim in da_dims and dim in args) }
    else:
        bijection = { da_dim : dim for da_dim, dim in surjection.items() if da_dim in da_dims }
    return darray.rename(bijection)


def _biject_method(darray, *args, surjection=None):
    """Deprecated: use `darray.pn.biject(...)`, or the function `pynanigans.biject(darray, ...)`."""
    warn_replaced("DataArray.biject", "DataArray.pn.biject")
    return biject(darray, *args, surjection=surjection)
xr.DataArray.biject = _biject_method


def regular_indef_integrate(f, dim):
    """
    Computes the indefinite integral (or antiderivative) of f over the dimension `dim`
    when f is equally spaced in dim.
    """
    Δ = f[dim].diff(dim).mean()
    return f.cumsum(dim) * Δ


def normalize_time_by(darray, seconds=1, new_units="seconds"):
    """
    Converts the time dimension into floats, in units of `seconds` seconds.

    The time can be timedeltas, of any resolution, or numbers of seconds. Recent versions of
    xarray read the time of Oceananigans' output as seconds; older ones, or
    `decode_timedelta=True`, as timedeltas.
    """
    time = darray.time.variable
    if np.issubdtype(time.dtype, np.timedelta64):
        time = time / np.timedelta64(1, "s")
    elif np.issubdtype(time.dtype, np.number):
        time = time.astype(np.float64)
    else:
        raise TypeError(f"Unknown type for time: {time.dtype}")
    darray = darray.assign_coords(time = time / seconds)
    darray.time.attrs = dict(units=new_units)
    return darray


def downsample(darray, round_func=round, **dim_limits):
    """
    Downsamples `darray` based on dimensions given in dim_limits

    dim_limits should be of the form:
        dim_limits = dict(y_aca=1000, z_aaf=2048)
    """
    for dim, dim_limit in dim_limits.items():
        dim_length = len(darray[dim])
        stride = int(round_func(dim_length / dim_limit))
        down = {dim : slice(None, None, stride)}
        darray = darray.isel(**down)
    return darray


def chunk_in_time(darray, maxsize_4d=1000**2, sample_var="u", round_func=round):
    """ Chunk `darray` in time while keeping each chunk's size roughly
    around `maxsize_4d`. The default `maxsize_4d=1000**2` comes from
    xarray's rule of thumb for chunking:
    http://xarray.pydata.org/en/stable/dask.html#chunking-and-performance

    For a Dataset, the size of the chunks is set by its variable `sample_var`, and every
    variable is chunked.
    """
    sample = darray[sample_var] if isinstance(darray, xr.Dataset) else darray
    chunk_number = sample.size / maxsize_4d
    chunk_size = max(1, int(round_func(len(sample.time) / chunk_number)))
    return darray.chunk(dict(time=chunk_size))


#####
##### The pn functions, which the pn accessor replaces: `da.pnsel(...)` is `da.pn.sel(...)`
#####

def _replaced_by_accessor(name, method):
    """The deprecated function and method `pn{name}`, which warns and calls the accessor's `method`."""
    def pn_function(darray, *args, **kwargs):
        kind = type(darray).__name__
        warn_replaced(f"{kind}.pn{name}", f"{kind}.pn.{method}")
        return getattr(darray.pn, method)(*args, **kwargs)

    pn_function.__name__ = pn_function.__qualname__ = "pn" + name
    pn_function.__doc__ = f"Deprecated: use `darray.pn.{method}(...)`, which takes the same arguments."
    setattr(xr.DataArray, pn_function.__name__, pn_function)
    setattr(xr.Dataset, pn_function.__name__, pn_function)
    return pn_function


pnchunk = _replaced_by_accessor("chunk", "chunk")

pnsel = _replaced_by_accessor("sel", "sel")
pnisel = _replaced_by_accessor("isel", "isel")
pndiff = _replaced_by_accessor("diff", "diff")
pndifferentiate = _replaced_by_accessor("differentiate", "differentiate")

pnsum = _replaced_by_accessor("sum", "sum")
pnintegrate = _replaced_by_accessor("integrate", "integrate")
pnmean = _replaced_by_accessor("mean", "mean")
pnstd = _replaced_by_accessor("std", "std")
pnvar = _replaced_by_accessor("var", "var")
pnmax = _replaced_by_accessor("max", "max")
pnmin = _replaced_by_accessor("min", "min")
pnmedian = _replaced_by_accessor("median", "median")


def open_simulation(fname,
                    grid_kwargs=None,
                    load=False,
                    squeeze=True,
                    verbose=False,
                    unique=True,
                    topology=None, **kwargs):
    """
    Opens a NetCDF file, returning an xarray.Dataset and a xgcm.Grid.

    `kwargs` are passed to `xarray.open_dataset()` and `grid_kwargs` are passed to `pynanigans.get_grid()`.
    The topology of the grid is read from the file unless `topology` is given (see `get_grid`).
    """
    if grid_kwargs is None:
        grid_kwargs = dict()

    #+++ Open dataset and create grid before squeezing
    if load:
        ds = xr.load_dataset(fname, **kwargs)
    else:
        ds = xr.open_dataset(fname, **kwargs)
    grid_ds = get_grid(ds, topology=topology, **grid_kwargs)
    #---

    #+++ Returning only unique times. Useful if simulation was restarted and there's overlap in time.
    # (Before squeezing, which takes away the time dimension of a file with a single time.)
    if unique and "time" in ds.dims:
        _, index = np.unique(ds["time"], return_index=True)
        if verbose and (len(index)!=len(ds.time)): print("Cleaning non-unique indices")
        ds = ds.isel(time=index)
    #---

    #+++ Squeeze?
    if squeeze: ds = ds.squeeze()
    #---

    return grid_ds, ds
