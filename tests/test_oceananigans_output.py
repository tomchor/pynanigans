"""
Tests on files that Oceananigans writes itself, with tests/make_netcdf.jl.

Besides the model's fields, the files hold quantities that Oceananigans computes from those
fields: derivatives, an interpolation, an average and an integral. The tests check that the
grid pynanigans builds computes the same with xgcm.
"""
from dataclasses import dataclass

import numpy as np
import pytest
import xarray as xr
import xgcm
from matplotlib.collections import QuadMesh
from matplotlib.contour import QuadContourSet
from matplotlib.image import AxesImage

from pynanigans.utils import biject, downsample, normalize_time_by, open_simulation

# The names of the dimensions of cell centers and cell faces along each axis
CENTER = dict(x="x_caa", y="y_aca", z="z_aac")
FACE = dict(x="x_faa", y="y_afa", z="z_aaf")


@dataclass
class Case:
    """A file that tests/make_netcdf.jl writes, and what pynanigans should find in it."""
    name: str
    topology: str  # as open_simulation takes it
    sizes: dict    # the length of each dimension

    @property
    def filename(self):
        return f"{self.name}.nc"

    def periodic(self, axis):
        return self.topology["xyz".index(axis)] in "PF"


def sizes(Nx, Ny, Nz, topology, Nt=3):
    """The lengths of the dimensions of a grid with Nx×Ny×Nz cells: one face more than cells along a bounded axis."""
    faces = { axis : N if topology[i] in "PF" else N + 1 for i, (axis, N) in enumerate(zip("xyz", (Nx, Ny, Nz))) }
    return dict(time=Nt,
                x_caa=Nx, x_faa=faces["x"],
                y_aca=Ny, y_afa=faces["y"],
                z_aac=Nz, z_aaf=faces["z"])


CASES = [
    Case("ppn", "PPN", sizes(8, 6, 4, "PPN")),
    Case("nnn", "NNN", sizes(8, 6, 4, "NNN")),
]


@pytest.fixture(params=CASES, ids=lambda case: case.name)
def case(request):
    return request.param


@pytest.fixture
def simulation(case, oceananigans_output):
    """The grid and the dataset that `open_simulation` returns for `case`."""
    grid, ds = open_simulation(oceananigans_output(case.filename), topology=case.topology)
    yield grid, ds
    ds.close()


def test_every_file_is_tested(oceananigans_output_files):
    """The case table above and tests/make_netcdf.jl list the same files."""
    assert oceananigans_output_files == {case.filename for case in CASES}


def test_open_simulation(case, simulation):
    grid, ds = simulation
    assert isinstance(grid, xgcm.Grid)
    assert dict(ds.sizes) == case.sizes
    assert {"u", "v", "w", "c"} <= set(ds.data_vars)


def test_grid_axes(case, simulation):
    grid, ds = simulation
    assert set(grid.axes) == set("xyz")

    for axis in "xyz":
        face = "left" if case.periodic(axis) else "outer"
        assert grid.axes[axis].coords == {"center": CENTER[axis], face: FACE[axis]}

        # Along a periodic axis, the first face lies between the last cell and the first one
        interpolated = grid.interp(ds.c, axis)
        assert interpolated.sizes[FACE[axis]] == case.sizes[FACE[axis]]
        if case.periodic(axis):
            first_face = interpolated.isel({FACE[axis]: 0})
            neighbors = ds.c.isel({CENTER[axis]: [-1, 0]}).mean(CENTER[axis])
            np.testing.assert_allclose(first_face.values, neighbors.values)


@pytest.mark.parametrize("axis", "xyz")
def test_diff_and_interp_move_between_centers_and_faces(case, simulation, axis):
    grid, ds = simulation
    velocity = ds[dict(x="u", y="v", z="w")[axis]]

    for operation in (grid.diff, grid.interp):
        at_faces = operation(ds.c, axis)
        assert FACE[axis] in at_faces.dims and CENTER[axis] not in at_faces.dims
        assert at_faces.sizes[FACE[axis]] == case.sizes[FACE[axis]]

        at_centers = operation(velocity, axis)
        assert CENTER[axis] in at_centers.dims and FACE[axis] not in at_centers.dims
        assert at_centers.sizes[CENTER[axis]] == case.sizes[CENTER[axis]]


# What xgcm should compute for each quantity that Oceananigans computed (see make_netcdf.jl)
COMPUTED_BY_OCEANANIGANS = {
    "dcdx": lambda grid, ds: grid.derivative(ds.c, "x"),
    "dcdy": lambda grid, ds: grid.derivative(ds.c, "y"),
    "dcdz": lambda grid, ds: grid.derivative(ds.c, "z"),
    "dudx": lambda grid, ds: grid.derivative(ds.u, "x"),
    "dvdy": lambda grid, ds: grid.derivative(ds.v, "y"),
    "dwdz": lambda grid, ds: grid.derivative(ds.w, "z"),
    "c_interp_x": lambda grid, ds: grid.interp(ds.c, "x"),
    "c_mean_xy": lambda grid, ds: grid.average(ds.c, ["x", "y"]),
    "c_integral": lambda grid, ds: grid.integrate(ds.c, ["x", "y", "z"]),
}


@pytest.mark.parametrize("name", COMPUTED_BY_OCEANANIGANS)
def test_xgcm_matches_oceananigans(case, simulation, name):
    grid, ds = simulation
    expected = ds[name]
    computed = COMPUTED_BY_OCEANANIGANS[name](grid, ds).transpose(*expected.dims)

    # At the faces on a boundary that isn't periodic, xgcm pads with a fill value where
    # Oceananigans uses the boundary conditions, so only the interior faces can agree.
    for axis in "xyz":
        if not case.periodic(axis) and FACE[axis] in expected.dims:
            interior = {FACE[axis]: slice(1, -1)}
            computed, expected = computed.isel(interior), expected.isel(interior)

    xr.testing.assert_allclose(computed, expected)


def test_pn_functions_match_xarray(simulation):
    """The pn functions do what xarray does, given the name of a dimension instead of a cell position."""
    _, ds = simulation
    u = ds.u  # at (x_faa, y_aca, z_aac)

    bijected = biject(u)
    assert bijected.dims == ("time", "z", "y", "x")
    np.testing.assert_array_equal(bijected.x.values, u.x_faa.values)
    np.testing.assert_array_equal(bijected.z.values, u.z_aac.values)

    x = float(u.x_faa[2])
    np.testing.assert_array_equal(u.pnsel(x=x).values, u.sel(x_faa=x).values)
    np.testing.assert_array_equal(u.pnsel(x=x + 1e-3, method="nearest").values, u.sel(x_faa=x).values)
    np.testing.assert_array_equal(u.pnisel(y=1, z=-1).values, u.isel(y_aca=1, z_aac=-1).values)
    np.testing.assert_array_equal(u.pndiff(dim="x").values, u.diff("x_faa").values)

    for function, kwargs in [("mean", {}), ("sum", {}), ("std", {}), ("var", {}), ("max", {}), ("min", {}), ("median", {})]:
        reduced = getattr(u, "pn" + function)("x", **kwargs)
        np.testing.assert_allclose(reduced.values, getattr(u, function)("x_faa", **kwargs).values)

    np.testing.assert_allclose(u.pnmean(("x", "z")).values, u.mean(("x_faa", "z_aac")).values)
    np.testing.assert_allclose(u.pnintegrate("z").values, u.integrate("z_aac").values)
    np.testing.assert_allclose(u.pndifferentiate(coord="z").values, u.differentiate("z_aac").values)


def test_plots(simulation):
    _, ds = simulation
    surface = ds.c.isel(time=-1, z_aac=-1)

    assert isinstance(surface.pnplot(x="x"), QuadMesh)
    assert isinstance(surface.pnpcolormesh(x="x", y="y"), QuadMesh)
    assert isinstance(surface.pncontourf(x="x"), QuadContourSet)
    assert isinstance(surface.pncontour(x="x"), QuadContourSet)
    assert isinstance(surface.pnimshow(x="x"), AxesImage)

    # One panel for each time
    facets = ds.u.isel(z_aac=-1).pnplot(x="x", col="time")
    assert facets.axs.size == ds.sizes["time"]

    profile = ds.w.isel(time=-1, x_caa=0, y_aca=0)
    line, = profile.pnplot(y="z")
    np.testing.assert_array_equal(line.get_ydata(), ds.z_aaf.values)


def test_time_and_chunks(simulation):
    _, ds = simulation

    # Time in units of the time step of make_netcdf.jl, 0.01 seconds
    np.testing.assert_allclose(normalize_time_by(ds.c, seconds=0.01).time.values, [0, 1, 2])

    chunked = ds.pnchunk(maxsize_4d=ds.u.size / 3)  # chunks of one time each
    assert isinstance(chunked, xr.Dataset)
    assert chunked.c.chunks[0] == (1, 1, 1)
    assert ds.c.pnchunk(maxsize_4d=ds.c.size / 3).chunks[0] == (1, 1, 1)

    assert downsample(ds.c, x_caa=4).sizes["x_caa"] == 4


def test_times_as_timedeltas(case, oceananigans_output):
    """Older xarray decodes the times into timedeltas, which normalize_time_by takes too."""
    _, ds = open_simulation(oceananigans_output(case.filename), topology=case.topology, decode_timedelta=True)
    assert np.issubdtype(ds.time.dtype, np.timedelta64)
    np.testing.assert_allclose(normalize_time_by(ds.c, seconds=0.01).time.values, [0, 1, 2])
    ds.close()


def test_a_single_time(case, oceananigans_output, tmp_path):
    """A file with one snapshot opens, and squeezing takes its time dimension away."""
    single = tmp_path / "single.nc"
    with xr.open_dataset(oceananigans_output(case.filename)) as ds:
        ds.isel(time=[0]).to_netcdf(single)

    _, ds = open_simulation(single, topology=case.topology)
    assert "time" not in ds.dims
    assert ds.time.size == 1
    ds.close()


def test_repeated_times(case, oceananigans_output, tmp_path):
    """Snapshots written twice, as after a restart from a checkpoint, are kept once."""
    repeated = tmp_path / "repeated.nc"
    with xr.open_dataset(oceananigans_output(case.filename)) as ds:
        xr.concat([ds, ds.isel(time=[1, 2])], dim="time", data_vars="minimal").to_netcdf(repeated)

    _, ds = open_simulation(repeated, topology=case.topology)
    assert ds.sizes["time"] == case.sizes["time"]
    assert (np.diff(ds.time.values) > 0).all()
    ds.close()
