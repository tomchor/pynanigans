# pynanigans

Python scripts for Oceananigans.jl NetCDF output

## Installation

### Using pip

You can install pynanigans directly from the repository:

```bash
pip install git+https://github.com/tomchor/pynanigans.git
```

Or install from a local clone:

```bash
git clone https://github.com/tomchor/pynanigans.git
cd pynanigans
pip install -e .
```

### Using conda

If you prefer using conda, you can create an environment with all dependencies:

```bash
# Clone the repository
git clone https://github.com/tomchor/pynanigans.git
cd pynanigans

# Create and activate conda environment
conda env create -f environment.yml
conda activate p39

# Install the package
pip install -e .
```

## Usage

```python
import pynanigans as pn

# The xgcm grid and the dataset of an output of Oceananigans
grid, ds = pn.open_simulation("output.nc")

# xgcm's operations along the axes of the grid
dudx = grid.derivative(ds.u, "x")
w_at_centers = grid.interp(ds.w, "z")

# Plots, with each dimension named after its coordinate rather than after its cell location
ds.u.isel(time=-1, y_aca=0).pn.plot(x="x", y="z")
ds.b.isel(time=-1, y_aca=0).pn.plot.contourf(x="x", levels=20)

# Selections and reductions too
ds.u.pnsel(z=-10, method="nearest").pnmean("x")
```

`da.pn.plot` is xarray's plotting, `da.plot`, with each dimension named after its coordinate: `x` for `x_caa` and `x_faa`, and so on. It takes the same arguments and has the same methods (`contourf`, `pcolormesh`, `line`, ...), in the way `da.hvplot` offers hvplot's plotting. The methods that came before it, `pnplot`, `pnpcolormesh`, `pncontour`, `pncontourf` and `pnimshow`, still work, and warn that `da.pn.plot` replaces them.

## Supported output

pynanigans reads the NetCDF files that Oceananigans' `NetCDFWriter` writes, with the dimension names it uses by default (`x_caa`, `x_faa`, ..., `z_aaf`). `open_simulation` builds the xgcm grid from the file: an axis for each axis along which the file has dimensions, the grid spacings in the file as metrics, and the topology that the file records, which tells which axes are periodic. Passing `topology` overrides the file's, with a letter for each of x, y and z: `P` for periodic, `F` for flat and `N` for the others (bounded, open, ...), such as `open_simulation("output.nc", topology="PPN")`.

The tests run against files that the latest release of Oceananigans writes (see `tests/make_netcdf.jl`), from:

- `RectilinearGrid`s with any topology, flat axes included (x-z, x-y and column models), and uniform or stretched spacings,
- `LatitudeLongitudeGrid`s, regional or periodic in longitude, whose dimensions are named after the longitude λ and the latitude φ (`λ_caa`, `φ_afa`), and whose metrics are the spacings in meters, `Δx` and `Δy`,
- z-star vertical coordinates (`MutableVerticalDiscretization`), whose vertical dimensions hold the reference coordinate r (`r_aac`, `r_aaf`), the height where the free surface is at rest,
- grids with an immersed boundary (`GridFittedBottom` and `GridFittedBoundary`),
- slices (`indices`), averages, and windowed fields such as `view(c, :, :, 2:3)`, whose dimensions get a numbered suffix (`z_aac_2`),
- output with halos (`with_halos = true`), and without grid metrics (`include_grid_metrics = false`), in which case xgcm can interpolate and take differences but not derivatives, averages or integrals,
- Lagrangian particles, outputs of functions, time averages (`AveragedTimeInterval`) and split files,
- Float32 and Float64 output, and clocks that count seconds or keep dates.

`biject`, `pnsel` and the other pn functions take the coordinate a dimension is named after: `x`, `y` and `z`, or `λ`, `φ` and `r`.

xgcm computes what Oceananigans computes, with these exceptions:

- At the faces on a boundary that isn't periodic, xgcm pads with a fill value where Oceananigans uses the boundary conditions, so derivatives and interpolations to those faces differ.
- On a grid with an immersed boundary, Oceananigans sets the derivatives on the faces between fluid and immersed cells to zero, and averages over the fluid only. To average over the fluid with xgcm, mask the immersed cells first: `grid.average(ds.c.where(ds.inactive_nodes_ccc == 0), ["x", "y"])`.
- On a `LatitudeLongitudeGrid`, Oceananigans' cell areas are those on the sphere, and xgcm's are Δx Δy. With a uniform latitude spacing Δφ, the two differ by the same factor in every cell, 2 sin(Δφ/2) / Δφ ≈ 1 - Δφ²/24 with Δφ in radians: averages agree, and integrals over latitude differ by that factor (8e-5 for Δφ = 2.5°).
- With z-star, the file holds the grid at rest, so xgcm computes what Oceananigans computes where the free surface is at rest. Elsewhere the two differ by terms of the order of the ratio of the free surface displacement to the depth.

pynanigans can't build the grid of an `OrthogonalSphericalShellGrid` (tripolar, rotated latitude-longitude and cubed sphere grids), whose horizontal dimensions are indices, of a file that holds the output of several grids (dimensions suffixed `_grid1`, `_grid2`, ...), or of dimensions named by a custom `dimension_name_generator`. `open_simulation` and `get_grid` raise an error for those, unless they are given the grid's `coords` and `metrics`, as `xgcm.Grid` takes them (`open_simulation` takes them in `grid_kwargs`).

## Dependencies

The package requires:
- Python >= 3.9
- numpy
- xarray
- xgcm
- matplotlib

## Development

To set up a development environment:

1. Clone the repository:
```bash
git clone https://github.com/tomchor/pynanigans.git
cd pynanigans
```

2. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

3. Install development dependencies:
```bash
pip install pytest pytest-cov
```

4. Run tests:
```bash
pytest tests/
```

## License

See the [LICENSE](LICENSE) file for details.


