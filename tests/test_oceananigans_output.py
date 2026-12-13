"""
Tests on files that Oceananigans writes itself, with tests/make_netcdf.jl.

Besides the model's fields, most files hold quantities that Oceananigans computes from those
fields: derivatives, interpolations, an average and an integral. The tests check that the
grid pynanigans builds computes the same with xgcm. Files written by the same simulation
(the ones whose names start with ppn) hold the same fields, which other tests compare.
"""
from dataclasses import dataclass

import numpy as np
import pytest
import xarray as xr
import xgcm
from matplotlib.collections import QuadMesh
from matplotlib.contour import QuadContourSet
from matplotlib.image import AxesImage

from pynanigans.grids import get_coords, get_grid, get_metrics, read_topology
from pynanigans.utils import biject, downsample, normalize_time_by, open_simulation

# The size of the grids of make_netcdf.jl, their halo, and how many times the simulations write
Nx, Ny, Nz, H, Nt = 8, 6, 4, 3, 3

# The location letters of the dimensions of cell centers and of cell faces along each axis
LOCATIONS = dict(x=("caa", "faa"), y=("aca", "afa"), z=("aac", "aaf"))
VELOCITY = dict(x="u", y="v", z="w")

# Where a grid with an immersed boundary has faces between a fluid cell and an immersed one
PERIPHERAL = dict(x="peripheral_nodes_fcc", y="peripheral_nodes_cfc", z="peripheral_nodes_ccf")


def sizes(topology, coordinates="xyz", Nt=Nt, halo=0, **others):
    """
    The lengths of the dimensions of the output of a grid with Nx×Ny×Nz cells, `topology`
    and `coordinates`: no dimension along a flat axis, and one face more than cells along a
    bounded one. `others` adds or replaces dimensions.
    """
    lengths = dict(time=Nt)
    for axis, coordinate, N, letter in zip("xyz", coordinates, (Nx, Ny, Nz), topology):
        if letter != "F":
            center, face = LOCATIONS[axis]
            lengths[f"{coordinate}_{center}"] = N + 2 * halo
            lengths[f"{coordinate}_{face}"] = N + 2 * halo + (1 if letter == "N" else 0)
    return lengths | others


@dataclass
class Case:
    """A file that tests/make_netcdf.jl writes, and what pynanigans should find in it."""
    name: str
    topology: str  # as open_simulation takes it
    sizes: dict    # the length of each dimension
    variables: tuple = ("u", "v", "w", "c")
    diagnostics: bool = False  # whether the file holds the quantities that Oceananigans computes from the fields
    coordinates: str = "xyz"   # λφz on a LatitudeLongitudeGrid, and r rather than z with z-star

    @property
    def filename(self):
        return f"{self.name}.nc"

    def coordinate(self, axis):
        return self.coordinates["xyz".index(axis)]

    def center(self, axis):
        """The dimension of the cell centers along `axis`."""
        return f"{self.coordinate(axis)}_{LOCATIONS[axis][0]}"

    def face(self, axis):
        """The dimension of the cell faces along `axis`."""
        return f"{self.coordinate(axis)}_{LOCATIONS[axis][1]}"

    @property
    def axes(self):
        return [ axis for axis, letter in zip("xyz", self.topology) if letter != "F" ]

    def periodic(self, axis):
        return self.topology["xyz".index(axis)] in "PF"


CASES = [
    Case("ppn", "PPN", sizes("PPN"), diagnostics=True),
    Case("nnn", "NNN", sizes("NNN"), diagnostics=True),
    Case("xz", "PFN", sizes("PFN"), diagnostics=True),
    Case("xy", "PPF", sizes("PPF"), diagnostics=True),
    Case("column", "FFN", sizes("FFN"), diagnostics=True),
    Case("immersed_bottom", "PPN", sizes("PPN"), diagnostics=True),
    Case("ppn_float32", "PPN", sizes("PPN"), diagnostics=True),
    Case("ppn_no_metrics", "PPN", sizes("PPN")),
    Case("ppn_xy_slice", "PPN", sizes("PPN", z_aac=1, z_aaf=1)),
    Case("ppn_xz_slice", "PPN", sizes("PPN", y_aca=1, y_afa=1)),
    Case("ppn_halos", "PPN", sizes("PPN", halo=H)),
    Case("ppn_averages", "PPN", sizes("PPN"), variables=("c_x", "c_xy", "c_xyz", "u_y")),
    Case("ppn_windowed", "PPN", sizes("PPN", z_aac_2=2, x_faa_2=4), variables=("u", "c", "u_window", "c_window")),
    Case("ppn_time_averaged", "PPN", sizes("PPN", Nt=2)),
    Case("ppn_particles", "PPN", sizes("PPN", particle_id=3), variables=("c", "x", "y", "z")),
    Case("ppn_functions", "PPN", sizes("PPN"), variables=("scalar", "profile", "slice")),
    Case("ppn_split_part1", "PPN", sizes("PPN", Nt=2)),
    Case("ppn_split_part2", "PPN", sizes("PPN", Nt=1)),
    Case("ppn_immersed_boundary", "PPN", sizes("PPN"), variables=("u", "c", "mask")),
    Case("datetime", "PPN", sizes("PPN")),
    Case("latlon", "NNN", sizes("NNN", "λφz"), coordinates="λφz", diagnostics=True),
    Case("latlon_periodic", "PNN", sizes("PNN", "λφz", z_aaf_2=1), coordinates="λφz", diagnostics=True,
         variables=("u", "v", "w", "c", "η")),
    Case("zstar", "PPN", sizes("PPN", "xyr", r_aaf_2=1), coordinates="xyr", diagnostics=True,
         variables=("u", "v", "w", "c", "η")),
]

CASES_BY_NAME = { case.name : case for case in CASES }

# The output that pynanigans can't build a grid for, and what the error says
UNSUPPORTED = {
    "unsupported_tripolar": "OrthogonalSphericalShellGrid",
    "unsupported_two_grids": "several grids",
    "unsupported_dimension_names": "named the way Oceananigans names them",
}


def ids(cases):
    return [ case.name for case in cases ]


@pytest.fixture(params=CASES, ids=ids(CASES))
def case(request):
    return request.param


@pytest.fixture
def open_case(oceananigans_output):
    """Opens the file of a case with open_simulation, without squeezing it, and closes it after the test."""
    opened = []
    def open_(name, **kwargs):
        case = CASES_BY_NAME[name]
        grid, ds = open_simulation(oceananigans_output(case.filename), topology=case.topology, squeeze=False, **kwargs)
        opened.append(ds)
        return grid, ds
    yield open_
    for ds in opened:
        ds.close()


@pytest.fixture
def simulation(case, open_case):
    """The grid and the dataset that `open_simulation` returns for `case`, without squeezing it."""
    return open_case(case.name)


def test_every_file_is_tested(oceananigans_output_files):
    """The case tables above and tests/make_netcdf.jl list the same files."""
    tested = { case.filename for case in CASES } | { f"{name}.nc" for name in UNSUPPORTED }
    assert oceananigans_output_files == tested


#####
##### Every file
#####

def test_dimensions(case, oceananigans_output):
    with xr.open_dataset(oceananigans_output(case.filename)) as ds:
        assert dict(ds.sizes) == case.sizes
        assert set(case.variables) <= set(ds.data_vars)


def test_grid(case, simulation):
    """The grid has an axis for each axis that isn't flat, with its faces around or to the left of its cell centers."""
    grid, ds = simulation
    assert isinstance(grid, xgcm.Grid)
    assert sorted(grid.axes) == case.axes

    for axis in case.axes:
        faces, centers = case.sizes[case.face(axis)], case.sizes[case.center(axis)]
        position = "outer" if faces == centers + 1 else "left"
        assert grid.axes[axis].coords == {"center": case.center(axis), position: case.face(axis)}


def test_squeeze(case, oceananigans_output):
    """By default, open_simulation drops the dimensions of length one, the time of a file with a single time included."""
    _, ds = open_simulation(oceananigans_output(case.filename), topology=case.topology)
    assert dict(ds.sizes) == { dim : n for dim, n in case.sizes.items() if n > 1 }
    ds.close()


def test_biject_every_variable(case, simulation):
    """biject renames each dimension that Oceananigans named after its coordinate, those of windowed fields included."""
    _, ds = simulation
    for name in ds.data_vars:
        renamed = biject(ds[name]).dims
        expected = tuple(dim if dim in ("time", "particle_id") else dim[0] for dim in ds[name].dims)
        assert renamed == expected, name


WITH_TRACER = [ case for case in CASES if "c" in case.variables ]


@pytest.mark.parametrize("case", WITH_TRACER, ids=ids(WITH_TRACER))
def test_diff_and_interp_move_between_centers_and_faces(case, simulation):
    grid, ds = simulation

    for axis in case.axes:
        center, face = case.center(axis), case.face(axis)
        for operation in (grid.diff, grid.interp):
            at_faces = operation(ds.c, axis)
            assert face in at_faces.dims and center not in at_faces.dims
            assert at_faces.sizes[face] == case.sizes[face]

            if VELOCITY[axis] in ds:
                at_centers = operation(ds[VELOCITY[axis]], axis)
                assert center in at_centers.dims and face not in at_centers.dims
                assert at_centers.sizes[center] == case.sizes[center]

        # Along a periodic axis, and only there, the first face lies between the last cell and the first one
        first_face = grid.interp(ds.c, axis).isel({face: 0})
        wrapped_around = ds.c.isel({center: [-1, 0]}).mean(center)
        if case.periodic(axis):
            np.testing.assert_allclose(first_face.values, wrapped_around.values, rtol=1e-6)
        else:
            # (Where the last cell holds zero, as in the outer halo cells, wrapping around changes nothing)
            last_cell_not_zero = (ds.c.isel({center: -1}) != 0).values
            if last_cell_not_zero.any():
                assert not np.allclose(first_face.values[last_cell_not_zero], wrapped_around.values[last_cell_not_zero])


#####
##### Comparisons with what Oceananigans computes
#####

def fluid(ds, field):
    """`field` in the fluid cells only, if `ds` is the output of a grid with an immersed boundary."""
    return field.where(ds.inactive_nodes_ccc == 0) if "inactive_nodes_ccc" in ds else field


def spherical_area_ratio(ds):
    """
    On a LatitudeLongitudeGrid, Oceananigans' cell areas are the areas on the sphere, and
    xgcm's are Δx Δy. With a uniform latitude spacing Δφ, the ratio of the two is the same in
    every cell, 2 sin(Δφ/2) / Δφ ≈ 1 - Δφ²/24: averages agree, and integrals differ by it.
    """
    if "Δφ_aca" not in ds:
        return 1
    Δφ = np.deg2rad(ds["Δφ_aca"].values)
    assert np.allclose(Δφ, Δφ[0]), "The latitude spacing isn't uniform"
    return 2 * np.sin(Δφ[0] / 2) / Δφ[0]


def computations(axes):
    """What xgcm should compute for each quantity that make_netcdf.jl has Oceananigans compute."""
    computed = {}
    for axis in axes:
        velocity = VELOCITY[axis]
        computed[f"dcd{axis}"] = lambda grid, ds, axis=axis: grid.derivative(ds.c, axis)
        computed[f"d{velocity}d{axis}"] = lambda grid, ds, axis=axis, velocity=velocity: grid.derivative(ds[velocity], axis)
        computed[f"c_interp_{axis}"] = lambda grid, ds, axis=axis: grid.interp(ds.c, axis)

    # Oceananigans averages over the fluid cells only
    horizontal = [ axis for axis in axes if axis in "xy" ]
    if horizontal:
        computed["c_mean_h"] = lambda grid, ds: grid.average(fluid(ds, ds.c), horizontal)

    computed["c_integral"] = lambda grid, ds: grid.integrate(ds.c, axes) * spherical_area_ratio(ds)
    return computed


WITH_DIAGNOSTICS = [ case for case in CASES if case.diagnostics ]
COMPARISONS = [ (case, name) for case in WITH_DIAGNOSTICS for name in computations(case.axes) ]


@pytest.mark.parametrize("case, name", COMPARISONS, ids=[ f"{case.name}-{name}" for case, name in COMPARISONS ])
def test_xgcm_matches_oceananigans(case, name, simulation):
    grid, ds = simulation
    expected = ds[name]
    computed = computations(case.axes)[name](grid, ds).transpose(*expected.dims)

    # Oceananigans sets the derivatives on the faces between fluid and immersed cells to zero
    derivative_axis = name[-1] if name.startswith("dcd") else None
    if derivative_axis and PERIPHERAL[derivative_axis] in ds:
        away_from_the_boundary = ds[PERIPHERAL[derivative_axis]] == 0
        computed, expected = computed.where(away_from_the_boundary), expected.where(away_from_the_boundary)

    # At the faces on a boundary that isn't periodic, xgcm pads with a fill value where
    # Oceananigans uses the boundary conditions, so only the interior faces can agree.
    for axis in case.axes:
        if not case.periodic(axis) and case.face(axis) in expected.dims:
            interior = {case.face(axis): slice(1, -1)}
            computed, expected = computed.isel(interior), expected.isel(interior)

    # With z-star, the file holds the grid at rest, which the grid has where the free surface
    # is at rest: at the start
    if "r" in case.coordinates:
        computed, expected = computed.isel(time=[0]), expected.isel(time=[0])

    tolerance = 1e-5 if expected.dtype == np.float32 else 1e-10
    scale = float(abs(expected).max())
    xr.testing.assert_allclose(computed, expected, rtol=tolerance, atol=tolerance * scale)


@pytest.mark.parametrize("name, spacings", [
    ("ppn", dict(x={"Δx_caa", "Δx_faa"}, y={"Δy_aca", "Δy_afa"}, z={"Δz_aac", "Δz_aaf"})),
    ("latlon", dict(x={"Δx_cca", "Δx_cfa", "Δx_fca", "Δx_ffa"}, y={"Δy_cca", "Δy_cfa", "Δy_fca", "Δy_ffa"}, z={"Δz_aac", "Δz_aaf"})),
    ("zstar", dict(x={"Δx_caa", "Δx_faa"}, y={"Δy_aca", "Δy_afa"}, z={"Δr_aac", "Δr_aaf"})),
])
def test_metrics(name, spacings, oceananigans_output):
    """
    The metrics are the spacings in meters: on a LatitudeLongitudeGrid, Δx and Δy, which vary
    with latitude, rather than the angles Δλ and Δφ, and with z-star the reference spacings Δr.
    """
    with xr.open_dataset(oceananigans_output(f"{name}.nc")) as ds:
        metrics = get_metrics(get_coords(ds=ds), ds=ds)
    assert { axes : set(names) for axes, names in metrics.items() } == { (axis,) : names for axis, names in spacings.items() }


#####
##### pn functions and plots
#####

@pytest.mark.parametrize("case", WITH_DIAGNOSTICS, ids=ids(WITH_DIAGNOSTICS))
def test_pn_functions_match_xarray(case, simulation):
    """The pn functions do what xarray does, given the coordinate of a dimension rather than its name."""
    _, ds = simulation
    u = ds.u

    for axis in case.axes:
        coordinate = case.coordinate(axis)
        dim = next(dim for dim in u.dims if dim.startswith(coordinate + "_"))
        np.testing.assert_array_equal(biject(u)[coordinate].values, u[dim].values)

        value = float(u[dim][-1])
        np.testing.assert_array_equal(u.pnsel(**{coordinate: value}).values, u.sel({dim: value}).values)
        np.testing.assert_array_equal(u.pnsel(**{coordinate: value + 1e-3}, method="nearest").values, u.sel({dim: value}).values)
        np.testing.assert_array_equal(u.pnisel(**{coordinate: 0}).values, u.isel({dim: 0}).values)
        np.testing.assert_array_equal(u.pndiff(dim=coordinate).values, u.diff(dim).values)
        np.testing.assert_allclose(u.pndifferentiate(coord=coordinate).values, u.differentiate(dim).values)
        np.testing.assert_allclose(u.pnintegrate(coordinate).values, u.integrate(dim).values)

        for function in ("mean", "sum", "std", "var", "max", "min", "median"):
            np.testing.assert_allclose(getattr(u, "pn" + function)(coordinate).values, getattr(u, function)(dim).values)

    coordinates = tuple(case.coordinate(axis) for axis in case.axes)
    dims = [ dim for dim in u.dims if dim != "time" ]
    np.testing.assert_allclose(u.pnmean(coordinates).values, u.mean(dims).values)


@pytest.mark.parametrize("case", WITH_DIAGNOSTICS, ids=ids(WITH_DIAGNOSTICS))
def test_plots(case, simulation):
    _, ds = simulation
    snapshot = ds.c.isel(time=-1)

    if case.axes == ["z"]:
        line, = snapshot.pn.plot(y="z")
        np.testing.assert_array_equal(line.get_ydata(), ds.z_aac.values)
        return

    surface = { case.center("z"): -1 } if len(case.axes) == 3 else {}
    snapshot = snapshot.isel(surface)
    x, y = [ case.coordinate(axis) for axis in case.axes if case.center(axis) in snapshot.dims ]

    assert isinstance(snapshot.pn.plot(x=x, y=y), QuadMesh)
    assert isinstance(snapshot.pn.plot.pcolormesh(x=x, y=y), QuadMesh)
    assert isinstance(snapshot.pn.plot.contourf(x=x, y=y), QuadContourSet)
    assert isinstance(snapshot.pn.plot.contour(x=x, y=y), QuadContourSet)
    assert isinstance(snapshot.pn.plot.imshow(x=x, y=y), AxesImage)

    # One panel for each time
    facets = ds.c.isel(surface).pn.plot(x=x, y=y, col="time")
    assert facets.axs.size == ds.sizes["time"]


#####
##### Time
#####

def test_time_and_chunks(open_case):
    _, ds = open_case("ppn")

    # Time in units of the time step of make_netcdf.jl, 0.01 seconds
    np.testing.assert_allclose(normalize_time_by(ds.c, seconds=0.01).time.values, [0, 1, 2])

    chunked = ds.pnchunk(maxsize_4d=ds.u.size / 3)  # chunks of one time each
    assert isinstance(chunked, xr.Dataset)
    assert chunked.c.chunks[0] == (1, 1, 1)
    assert ds.c.pnchunk(maxsize_4d=ds.c.size / 3).chunks[0] == (1, 1, 1)

    assert downsample(ds.c, x_caa=4).sizes["x_caa"] == 4


def test_times_as_timedeltas(open_case):
    """Older xarray decodes the times into timedeltas, which normalize_time_by takes too."""
    _, ds = open_case("ppn", decode_timedelta=True)
    assert np.issubdtype(ds.time.dtype, np.timedelta64)
    np.testing.assert_allclose(normalize_time_by(ds.c, seconds=0.01).time.values, [0, 1, 2])


def test_dates(open_case):
    """A clock that keeps dates writes the time as dates, which normalize_time_by doesn't take."""
    _, ds = open_case("datetime")
    np.testing.assert_array_equal(ds.time.values, np.array(["2020-01-01T00:00:00.00", "2020-01-01T00:00:00.01",
                                                            "2020-01-01T00:00:00.02"], dtype="datetime64[ns]"))
    with pytest.raises(TypeError):
        normalize_time_by(ds.c)


def test_repeated_times(oceananigans_output, tmp_path, capsys):
    """Snapshots written twice, as after a restart from a checkpoint, are kept once."""
    repeated = tmp_path / "repeated.nc"
    with xr.open_dataset(oceananigans_output("ppn.nc")) as ds:
        xr.concat([ds, ds.isel(time=[1, 2])], dim="time", data_vars="minimal").to_netcdf(repeated)

    _, ds = open_simulation(repeated, topology="PPN", verbose=True)
    assert ds.sizes["time"] == Nt
    assert (np.diff(ds.time.values) > 0).all()
    assert "non-unique" in capsys.readouterr().out
    ds.close()


def test_split_files(open_case):
    """The parts of a split file hold the times of the whole, in order."""
    _, ppn = open_case("ppn")
    _, part1 = open_case("ppn_split_part1")
    _, part2 = open_case("ppn_split_part2")
    joined = xr.concat([part1.c, part2.c], dim="time")
    np.testing.assert_array_equal(joined.time.values, ppn.time.values)
    np.testing.assert_allclose(joined.values, ppn.c.values)


#####
##### Variants of the output of the same simulation
#####

def test_float32(open_case):
    _, ppn = open_case("ppn")
    _, ppn_float32 = open_case("ppn_float32")
    assert ppn_float32.c.dtype == np.float32
    np.testing.assert_allclose(ppn_float32.c.values, ppn.c.values, rtol=1e-6)


def test_no_metrics(open_case):
    """Without grid metrics in the file, the grid moves fields between centers and faces, but can't take derivatives."""
    grid, ds = open_case("ppn_no_metrics")
    assert not any(name.startswith("Δ") for name in ds.variables)
    assert grid.diff(ds.c, "x").sizes["x_faa"] == Nx
    with pytest.raises(KeyError):
        grid.derivative(ds.c, "x")


@pytest.mark.parametrize("name, at", [("ppn_xy_slice", dict(z_aac=[-1])), ("ppn_xz_slice", dict(y_aca=[1]))])
def test_slices(name, at, open_case):
    """A slice holds the fields of the whole domain at its index (Nz, and 2 in y, in make_netcdf.jl)."""
    _, ppn = open_case("ppn")
    _, sliced = open_case(name)
    np.testing.assert_array_equal(sliced.c.values, ppn.c.isel(at).values)


def test_halos(open_case):
    """With halos, the fields hold those of the interior, and the coordinates extend past the domain."""
    _, ppn = open_case("ppn")
    _, halos = open_case("ppn_halos")
    interior = { dim : slice(H, -H) for dim in ("x_caa", "y_aca", "z_aac") }
    np.testing.assert_array_equal(halos.c.isel(interior).values, ppn.c.values)
    assert halos.x_caa.min() < 0 < 1 < halos.x_caa.max()


def test_averages(open_case):
    """Oceananigans' averages are xgcm's."""
    grid, ppn = open_case("ppn")
    _, averages = open_case("ppn_averages")
    for name, average in [("c_x", grid.average(ppn.c, "x")),
                          ("c_xy", grid.average(ppn.c, ["x", "y"])),
                          ("c_xyz", grid.average(ppn.c, ["x", "y", "z"])),
                          ("u_y", grid.average(ppn.u, "y"))]:
        xr.testing.assert_allclose(average.transpose(*averages[name].dims), averages[name])


def test_windowed_fields(open_case):
    """A windowed field has dimensions of its own along the windowed axis, which the pn functions take too."""
    _, ppn = open_case("ppn")
    _, windowed = open_case("ppn_windowed")
    assert windowed.c_window.dims == ("time", "z_aac_2", "y_aca", "x_caa")
    assert windowed.u_window.dims == ("time", "z_aac", "y_aca", "x_faa_2")

    # make_netcdf.jl windows c to the cells 2:3 in z, and u to the faces 2:5 in x
    np.testing.assert_array_equal(windowed.z_aac_2.values, ppn.z_aac[1:3].values)
    np.testing.assert_array_equal(windowed.c_window.values, ppn.c.isel(z_aac=slice(1, 3)).values)
    np.testing.assert_array_equal(windowed.u_window.values, ppn.u.isel(x_faa=slice(1, 5)).values)

    z = float(windowed.z_aac_2[0])
    np.testing.assert_array_equal(windowed.c_window.pnsel(z=z).values, ppn.c.sel(z_aac=z).values)
    np.testing.assert_allclose(windowed.u_window.pnmean("x").values, ppn.u.isel(x_faa=slice(1, 5)).mean("x_faa").values)


def test_particles(open_case):
    """Particles add a dimension and their positions, which biject leaves alone."""
    _, ds = open_case("ppn_particles")
    assert ds.x.dims == ("time", "particle_id")
    assert biject(ds.x).dims == ("time", "particle_id")
    assert biject(ds.c).dims == ("time", "z", "y", "x")


def test_function_outputs(open_case):
    """Outputs of functions have the dimensions that the writer was given."""
    _, ds = open_case("ppn_functions", decode_timedelta=False)  # the time in seconds, with any xarray
    assert ds.scalar.dims == ("time",)
    assert ds.profile.dims == ("time", "z_aac")
    assert ds.slice.dims == ("time", "y_aca", "x_caa")

    # make_netcdf.jl writes the time times the coordinate
    time = ds.time.isel(time=-1)
    np.testing.assert_allclose(ds.profile.isel(time=-1).values, (time * ds.z_aac).values)
    assert biject(ds.profile).dims == ("time", "z")


def test_immersed_boundaries(open_case):
    """The output of a grid with an immersed boundary holds the boundary and where the fluid is."""
    _, bottom = open_case("immersed_bottom")
    assert bottom.bottom_height.dims == ("y_aca", "x_caa")
    assert int(bottom.inactive_nodes_ccc.sum()) > 0
    np.testing.assert_array_equal(bottom.c.where(bottom.inactive_nodes_ccc == 1).fillna(0).values, 0)

    _, boundary = open_case("ppn_immersed_boundary")
    assert boundary.mask.dims == ("z_aac", "y_aca", "x_caa")
    assert int(boundary.mask.sum()) > 0


#####
##### Topology
#####

def test_read_topology(case, oceananigans_output):
    assert read_topology(oceananigans_output(case.filename)) == case.topology


@pytest.mark.parametrize("case", WITH_TRACER, ids=ids(WITH_TRACER))
def test_topology_from_the_file(case, oceananigans_output):
    """Without a topology, open_simulation builds the grid it builds when given the topology in the file."""
    path = oceananigans_output(case.filename)
    from_file, ds = open_simulation(path, squeeze=False)
    given, _ = open_simulation(path, topology=case.topology, squeeze=False)
    for axis in case.axes:
        xr.testing.assert_identical(from_file.interp(ds.c, axis), given.interp(ds.c, axis))
    ds.close()


def test_load(oceananigans_output, recwarn):
    """A dataset loaded into memory still finds the topology in its file."""
    grid, ds = open_simulation(oceananigans_output("nnn.nc"), load=True)
    assert not any("topology" in str(warning.message) for warning in recwarn)
    assert grid.axes["x"].coords == {"center": "x_caa", "outer": "x_faa"}
    assert isinstance(ds.c.variable._data, np.ndarray)  # in memory


def test_topology_given_wins(open_case, oceananigans_output):
    """A topology given to open_simulation wins over the file's: here, x isn't periodic."""
    grid, ds = open_simulation(oceananigans_output("ppn.nc"), topology="NPN", squeeze=False)
    first_face = grid.interp(ds.c, "x").isel(x_faa=0)
    neighbors = ds.c.isel(x_caa=[-1, 0]).mean("x_caa")
    assert not np.allclose(first_face.values, neighbors.values)
    ds.close()


def test_file_without_topology(oceananigans_output, tmp_path):
    """A file that doesn't say what its topology is, such as one written by xarray, gets the default, with a warning."""
    rewritten = tmp_path / "rewritten.nc"
    with xr.open_dataset(oceananigans_output("nnn.nc")) as ds:
        ds.to_netcdf(rewritten)

    assert read_topology(rewritten) is None
    with pytest.warns(UserWarning, match="topology"):
        grid, ds = open_simulation(rewritten, squeeze=False)
    assert grid.axes["x"].coords == {"center": "x_caa", "outer": "x_faa"}  # the faces still come from the sizes
    ds.close()


#####
##### Output that pynanigans doesn't support
#####

@pytest.mark.parametrize("name, reason", UNSUPPORTED.items())
def test_unsupported_output(name, reason, oceananigans_output):
    path = oceananigans_output(f"{name}.nc")
    with xr.open_dataset(path) as ds:
        with pytest.raises(ValueError, match=reason):
            get_grid(ds)
    with pytest.raises(ValueError, match=reason):
        open_simulation(path)


def test_grid_of_other_dimension_names(oceananigans_output):
    """Given coords and metrics, a grid can still be built for dimensions that pynanigans doesn't know."""
    coords = dict(x=dict(center="xC", left="xF"), y=dict(center="yC", left="yF"), z=dict(center="zC", outer="zF"))
    metrics = { (axis,) : [f"Δ{axis}C", f"Δ{axis}F"] for axis in "xyz" }
    grid, ds = open_simulation(oceananigans_output("unsupported_dimension_names.nc"),
                               grid_kwargs=dict(coords=coords, metrics=metrics))
    assert grid.derivative(ds.c, "z").sizes["zF"] == Nz + 1
    ds.close()
