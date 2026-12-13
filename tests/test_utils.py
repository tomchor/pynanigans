import pytest
import xarray as xr
import numpy as np
from pynanigans.utils import biject, normalize_time_by, downsample, pnchunk

def test_biject():
    # Create a test dataset
    data = np.random.rand(10, 10, 10)
    dims = ['x_caa', 'y_aca', 'z_aac']
    coords = {
        'x_caa': np.linspace(0, 1, 10),
        'y_aca': np.linspace(0, 1, 10),
        'z_aac': np.linspace(0, 1, 10)
    }
    ds = xr.Dataset(
        data_vars={'u': (dims, data)},
        coords=coords
    )

    # Test bijection
    result = biject(ds.u)
    assert 'x' in result.dims
    assert 'y' in result.dims
    assert 'z' in result.dims
    assert 'x_caa' not in result.dims
    assert 'y_aca' not in result.dims
    assert 'z_aac' not in result.dims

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

def test_normalize_time_by():
    # Create a test dataset with time
    data = np.random.rand(10)
    time = np.array([np.timedelta64(i, 'ns') for i in range(10)])
    ds = xr.Dataset(
        data_vars={'u': ('time', data)},
        coords={'time': time}
    )

    # Test normalization
    result = normalize_time_by(ds.u, seconds=1)
    assert result.time.dtype == 'float64'
    assert result.time.attrs['units'] == 'seconds'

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

def test_downsample():
    # Create a test dataset
    data = np.random.rand(100, 100)
    dims = ['x_caa', 'y_aca']
    coords = {
        'x_caa': np.linspace(0, 1, 100),
        'y_aca': np.linspace(0, 1, 100)
    }
    ds = xr.Dataset(
        data_vars={'u': (dims, data)},
        coords=coords
    )

    # Test downsampling
    result = downsample(ds.u, x_caa=50, y_aca=50)
    assert len(result.x_caa) == 50
    assert len(result.y_aca) == 50

def test_pnchunk():
    # Create a test dataset with time
    data = np.random.rand(100, 10, 10, 10)
    time = np.array([np.timedelta64(i, 'ns') for i in range(100)])
    dims = ['time', 'x_caa', 'y_aca', 'z_aac']
    coords = {
        'time': time,
        'x_caa': np.linspace(0, 1, 10),
        'y_aca': np.linspace(0, 1, 10),
        'z_aac': np.linspace(0, 1, 10)
    }
    ds = xr.Dataset(
        data_vars={'u': (dims, data)},
        coords=coords
    )

    # Test chunking: 10 times of 10³ points each in a chunk
    result = pnchunk(ds.u, maxsize_4d=10_000)
    assert result.chunks[0] == (10,) * 10

    # A Dataset is chunked as a whole, by chunks the size of which its variable `u` sets
    ds["v"] = 2 * ds.u
    result = pnchunk(ds, maxsize_4d=10_000)
    assert isinstance(result, xr.Dataset)
    assert result.u.chunks[0] == result.v.chunks[0] == (10,) * 10

    # Never less than one time in a chunk
    assert pnchunk(ds.u, maxsize_4d=1).chunks[0] == (1,) * 100
