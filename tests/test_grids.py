import pytest
import xarray as xr
import numpy as np
from pynanigans.utils import open_simulation
from pynanigans.grids import get_coords, get_metrics, get_grid, read_topology, topology_letter, _split_tuple
from pynanigans.dimensions import Dimension, parse_dimension
import os

def test_get_coords():
    # Test periodic coordinates
    coords = get_coords(topology="PPP")
    assert "x" in coords
    assert "y" in coords
    assert "z" in coords
    assert coords["x"]["left"] == "x_faa"
    assert coords["x"]["center"] == "x_caa"
    
    # Test non-periodic coordinates
    coords = get_coords(topology="NNN")
    assert coords["x"]["outer"] == "x_faa"
    assert coords["x"]["center"] == "x_caa"

def test_parse_dimension():
    assert parse_dimension("x_faa") == Dimension("x", "x", "face", None)
    assert parse_dimension("y_aca") == Dimension("y", "y", "center", None)
    assert parse_dimension("z_aaf_12") == Dimension("z", "z", "face", 12)

    # Neither the dimensions of other grids nor other names
    for name in ["time", "particle_id", "xC", "x_aca", "y_caa", "z_aaa", "x_fca", "x_faa_grid1", "i_caa"]:
        assert parse_dimension(name) is None, name

def test_get_coords_from_dimensions():
    # A lone center or face dimension makes an axis of its own
    ds = xr.Dataset(coords=dict(x_caa=np.arange(3.0), y_afa=np.arange(4.0), z_aac_2=np.arange(2.0)))
    assert get_coords(ds=ds) == dict(x=dict(center="x_caa"), y=dict(left="y_afa"))

    # Faces that can't be those of the centers
    ds = xr.Dataset(coords=dict(z_aac=np.arange(3.0), z_aaf=np.arange(6.0)))
    with pytest.raises(ValueError, match="can't be the faces and the centers"):
        get_coords(ds=ds)

@pytest.mark.parametrize("printed, topology", [("(Periodic, Periodic, Bounded)", "PPN"),
                                               ("(Periodic, Flat, Bounded)", "PFN"),
                                               ("(Flat, Flat, Bounded)", "FFN"),
                                               ("(Oceananigans.Grids.TwoSided{Open, Open}, Oceananigans.Grids.TwoSided{Open, Open}, Bounded)", "NNN"),
                                               ("(Oceananigans.Grids.Periodic, Oceananigans.Grids.TwoSided{Closed, CenterFolded}, Bounded)", "PNN")])
def test_topology_letters(printed, topology):
    assert "".join(topology_letter(element) for element in _split_tuple(printed)) == topology

def test_read_topology_of_legacy_output():
    assert read_topology(os.path.join(os.path.dirname(__file__), "legacy", "uvw_v0.96.26.nc")) == "PPN"

def test_get_metrics():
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
    
    # Test metrics
    metrics = get_metrics(get_coords("PPP"))
    assert ('x',) in metrics
    assert ('y',) in metrics
    assert ('z',) in metrics
    assert "Δx_caa" in metrics[('x',)]
    assert "Δx_faa" in metrics[('x',)]

def test_get_grid_arguments_by_xgcm_version(monkeypatch):
    """get_grid states the periodic dimensions the way the installed xgcm takes them."""
    import xgcm

    class GridBefore09:
        "xgcm < 0.9: `periodic`, and no metadata parsing to turn off"
        def __init__(self, ds, check_dims=True, periodic=True, coords=None, metrics=None, boundary=None):
            self.arguments = dict(periodic=periodic, coords=coords, boundary=boundary)

    class Grid09(GridBefore09):
        "xgcm 0.9: still `periodic`, and it parses the dataset's metadata unless told not to"
        def __init__(self, ds, check_dims=True, periodic=True, coords=None, metrics=None, boundary=None,
                     autoparse_metadata=True):
            self.arguments = dict(periodic=periodic, coords=coords, boundary=boundary, autoparse_metadata=autoparse_metadata)

    class Grid010:
        "xgcm 0.10: `padding` instead of `periodic`"
        def __init__(self, ds, coords=None, padding=None, metrics=None, autoparse_metadata=True, **kwargs):
            self.arguments = dict(padding=padding, coords=coords, autoparse_metadata=autoparse_metadata, **kwargs)

    # Before 0.10, a dimension left out of `periodic` wraps around too, unless `boundary` says otherwise
    monkeypatch.setattr(xgcm, "Grid", GridBefore09)
    arguments = get_grid(None, topology="PPN").arguments
    assert arguments["periodic"] == ["x", "y"]
    assert arguments["boundary"] == {"x": "periodic", "y": "periodic", "z": "fill"}
    assert arguments["coords"] == get_coords("PPN")

    monkeypatch.setattr(xgcm, "Grid", Grid09)
    arguments = get_grid(None, topology="PPN").arguments
    assert arguments["periodic"] == ["x", "y"]
    assert arguments["boundary"] == {"x": "periodic", "y": "periodic", "z": "fill"}
    assert arguments["autoparse_metadata"] is False

    monkeypatch.setattr(xgcm, "Grid", Grid010)
    arguments = get_grid(None, topology="PPN").arguments
    assert arguments["padding"] == {"x": "periodic", "y": "periodic", "z": "fill"}
    assert arguments["autoparse_metadata"] is False
    assert "periodic" not in arguments

    # A caller's own choice wins
    assert get_grid(None, topology="PPN", padding="extend").arguments["padding"] == "extend"

def test_read_uvw_nc():
    # A file in the format of an older Oceananigans, v0.96.26, which still has to open.
    # (test_oceananigans_output.py tests the output of the latest version.)
    test_data_path = os.path.join(os.path.dirname(__file__), "legacy", "uvw_v0.96.26.nc")

    # Read the netCDF file
    grid, ds = open_simulation(test_data_path, topology="PPN", decode_times=False)

    # Basic dataset structure checks
    assert "u" in ds
    assert "v" in ds
    assert "w" in ds

    assert "Δx_caa" in ds
    assert "Δx_faa" in ds
    assert "Δy_aca" in ds
    assert "Δy_afa" in ds
    assert "Δz_aac" in ds
    assert "Δz_aaf" in ds

    # Check dimensions
    assert "time" in ds.dims
    assert "x_caa" in ds.dims
    assert "x_faa" in ds.dims
    assert "y_aca" in ds.dims
    assert "y_afa" in ds.dims
    assert "z_aac" in ds.dims
    assert "z_aaf" in ds.dims

    # Check coordinate variables
    assert "time" in ds.coords
    assert "x_caa" in ds.coords
    assert "x_faa" in ds.coords
    assert "y_aca" in ds.coords
    assert "y_afa" in ds.coords
    assert "z_aac" in ds.coords
    assert "z_aaf" in ds.coords

    # Check data types and shapes
    assert ds.u.dtype in [np.float32, np.float64]
    assert ds.v.dtype in [np.float32, np.float64]
    assert ds.w.dtype in [np.float32, np.float64]

    # Check that sizes are right after operations
    assert grid.diff(ds.u, "x").shape[1] == len(ds.x_faa)
    assert grid.diff(ds.v, "y").shape[2] == len(ds.y_afa)
    assert grid.diff(ds.w, "z").shape[3] == len(ds.z_aac)

    assert grid.interp(ds.u, "x").shape[1] == len(ds.x_faa)
    assert grid.interp(ds.v, "y").shape[2] == len(ds.y_afa)
    assert grid.interp(ds.w, "z").shape[3] == len(ds.z_aac)

    assert "z_aaf" in grid.interp(ds.u, "z").coords
    assert "z_aaf" in grid.interp(ds.v, "z").coords
    assert "x_faa" in grid.interp(ds.w, "x").coords

    # Close the dataset
    ds.close()
