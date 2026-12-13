import re
import warnings

from .dimensions import parse_dimension


def get_coords(topology="PPN", ds=None):
    """
    Constructs the coords dict to be passed to xgcm.Grid

    Without `ds`, the coords follow from `topology`. Flat dimensions (F) are treated the
    same as Periodic ones (P).

    With `ds`, they follow from its dimensions instead. An axis along which `ds` has no
    dimensions, such as a flat one, is left out. The faces of an axis are around its cell
    centers ("outer") if there is one more face than centers, which is the case of a bounded
    axis, and to their left if there are as many, which is the case of a periodic axis or of
    a slice that leaves out the last face.
    """
    if ds is not None:
        return _coords_from_dimensions(ds)

    x_per = dict(left="x_faa", center="x_caa")
    y_per = dict(left="y_afa", center="y_aca")
    z_per = dict(left="z_aaf", center="z_aac")

    x_nper = dict(outer="x_faa", center="x_caa")
    y_nper = dict(outer="y_afa", center="y_aca")
    z_nper = dict(outer="z_aaf", center="z_aac")

    per  = dict(x = x_per,  y = y_per,  z = z_per)
    nper = dict(x = x_nper, y = y_nper, z = z_nper)

    coords = { dim : per[dim] if top in "FP" else nper[dim] for dim, top in zip("xyz", topology) }

    return coords


def _coords_from_dimensions(ds):
    reason = unsupported(ds)
    if reason is not None:
        raise ValueError(f"pynanigans can't build the grid of this dataset: {reason}. Pass `coords` and `metrics`, "
                         "as xgcm.Grid takes them, to get_grid (or to open_simulation, in `grid_kwargs`).")

    # The dimensions of each axis by position, leaving out those of windowed fields
    found = {}
    for name in ds.dims:
        dimension = parse_dimension(name)
        if dimension is not None and dimension.window is None:
            found.setdefault(dimension.axis, {})[dimension.position] = name

    coords = {}
    for axis in sorted(found):
        names = found[axis]
        coords[axis] = {}
        if "center" in names:
            coords[axis]["center"] = names["center"]
        if "face" in names:
            coords[axis][_face_position(ds, names)] = names["face"]
    return coords


def _face_position(ds, names):
    """Where the faces of an axis lie relative to its cell centers, given how many there are of each."""
    if "center" not in names:
        return "left"  # Oceananigans' face i is the left face of cell i

    faces, centers = ds.sizes[names["face"]], ds.sizes[names["center"]]
    if faces == centers + 1:
        return "outer"
    if faces == centers:
        return "left"
    raise ValueError(f"{names['face']} has {faces} cell faces and {names['center']} {centers} cell centers, "
                     "so they can't be the faces and the centers of the same axis.")


def unsupported(ds):
    """Why pynanigans can't build the grid of the output `ds`, or None if it can."""
    names = [ str(name) for name in ds.dims ]

    if any(re.match(r"^[ij]_[acf]{3}$", name) for name in names):
        return ("it is the output of an OrthogonalSphericalShellGrid (a tripolar, rotated latitude-longitude "
                "or cubed sphere grid), whose horizontal dimensions (i_caa, j_aca, ...) are indices, not coordinates")

    if any(re.search(r"_grid[0-9]+$", name) for name in names):
        return "it holds the output of several grids, whose dimensions end in _grid1, _grid2 and so on"

    if not any(parse_dimension(name) for name in names):
        return (f"none of its dimensions ({', '.join(names)}) is named the way Oceananigans names them by default, "
                "such as x_caa or z_aaf")

    return None


# The spacings, in meters, along each axis: Δx_caa and Δx_faa on a RectilinearGrid, and Δx_cca,
# Δx_fca, Δx_cfa and Δx_ffa, which vary with latitude, on a LatitudeLongitudeGrid. With a
# z-star vertical coordinate, the vertical spacings are those of the reference coordinate, Δr.
_SPACING = re.compile(r"^Δ(?P<coordinate>x|y|z|r)_[acf]{3}$")
_SPACING_AXES = dict(x="x", y="y", z="z", r="z")


def get_metrics(coords, ds=None):
    """
    Constructs the metric dict based on `coords`.

    Without `ds`, the metrics are the spacings that Oceananigans writes for the dimensions of
    each axis of a RectilinearGrid: Δx_caa for x_caa, and so on. Given `ds`, they are the
    spacings in meters that `ds` holds along each axis: on a LatitudeLongitudeGrid, Δx_fca
    and the like rather than the angles Δλ_faa.
    """
    if ds is None:
        return { (axis,) : [ "Δ" + name for name in axis_coords.values() ] for axis, axis_coords in coords.items() }

    metrics = {}
    for name in ds.variables:
        spacing = _SPACING.match(str(name))
        axis = _SPACING_AXES[spacing.group("coordinate")] if spacing else None
        if axis in coords:
            metrics.setdefault((axis,), []).append(name)
    return metrics


def read_topology(fname):
    """
    The topology of the grid whose output is the file `fname`, as get_grid takes it (such as
    "PPN"), read from the data that Oceananigans writes to reconstruct the grid. None if the
    file doesn't have it.
    """
    import xarray as xr

    readers = [("underlying_grid_reconstruction_kwargs", lambda attrs: _split_tuple(attrs["topology"])),
               ("grid_reconstruction", lambda attrs: [ attrs[name] for name in ("TX", "TY", "TZ") ])]  # before v0.97 or so

    for group, read in readers:
        try:
            with xr.open_dataset(fname, group=group) as reconstruction:
                topologies = read(reconstruction.attrs)
        except (OSError, KeyError, ValueError):
            continue
        if len(topologies) == 3:
            return "".join(topology_letter(topology) for topology in topologies)
    return None


def topology_letter(topology):
    """
    The letter of get_grid's `topology` for an Oceananigans topology, such as "Periodic" or
    "Oceananigans.Grids.TwoSided{Open, Open}": P for periodic, F for flat and N for the others.
    """
    name = topology.strip().split("{")[0].split(".")[-1]
    return dict(Periodic="P", Flat="F").get(name, "N")


def _split_tuple(text):
    """The elements of a tuple that Julia printed, such as "(Periodic, TwoSided{Open, Open}, Bounded)"."""
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]

    elements, depth, current = [], 0, ""
    for character in text:
        depth += (character in "({[") - (character in ")}]")
        if character == "," and depth == 0:
            elements.append(current.strip())
            current = ""
        else:
            current += character
    elements.append(current.strip())
    return elements


def _topology_of(ds):
    source = getattr(ds, "encoding", {}).get("source")
    topology = read_topology(source) if source else None
    if topology is None:
        warnings.warn("The file doesn't say what the topology of the grid is, so it is taken to be periodic in x and y "
                      "and bounded in z (topology=\"PPN\"). Pass `topology` to set it.")
        return "PPN"
    return topology


def get_grid(ds, coords=None, metrics=None, topology=None, **kwargs):
    """
    Gets xgcm grid for ds, an output of Oceananigans

    By default, the grid has an axis for each axis along which `ds` has dimensions (see
    `get_coords`), and the spacings it holds as metrics (see `get_metrics`). `topology`
    tells which axes are periodic: a letter for each of x, y and z, which is "P" for a
    periodic axis, "F" for a flat one and "N" for any other (bounded, open, ...). By default
    it is read from the file `ds` was opened from (see `read_topology`). Other keyword
    arguments go to xgcm.Grid.
    """
    import inspect
    import xgcm as xg

    if coords is None:
        coords = get_coords(topology or "PPN", ds=ds)
    if metrics is None:
        metrics = get_metrics(coords, ds=ds)
    if topology is None:
        topology = _topology_of(ds)

    periodic = [ dim for (dim, top) in zip("xyz", topology) if top in "PF" and dim in coords ]
    grid_parameters = inspect.signature(xg.Grid.__init__).parameters

    # Since 0.9, xgcm also looks for the grid in the dataset's metadata, and refuses `coords`
    # when it does (even if it finds nothing there). The coords here come from the names of
    # the dimensions, so that parsing is turned off.
    if "autoparse_metadata" in grid_parameters:
        kwargs.setdefault("autoparse_metadata", False)

    # The periodic dimensions are padded by wrapping around, and the others with a fill value.
    # xgcm 0.10 takes that as `padding`. Before, it took `periodic` and `boundary`, and padded a
    # dimension left out of `periodic` by wrapping around too, unless `boundary` said otherwise.
    padding = { dim : ("periodic" if dim in periodic else "fill") for dim in coords }
    if "padding" in grid_parameters:
        kwargs.setdefault("padding", padding)
    else:
        kwargs.setdefault("periodic", periodic)
        kwargs.setdefault("boundary", padding)

    return xg.Grid(ds, coords=coords, metrics=metrics, **kwargs)
