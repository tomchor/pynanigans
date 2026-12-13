"""
The names Oceananigans gives the dimensions of its NetCDF output.

A dimension is named after its coordinate and the location of the cells along it, with one
letter per axis: `c` (cell centers), `f` (cell faces) or `a` (any: not this dimension's
axis). So `x_caa` holds the cell centers in x, `y_afa` the cell faces in y and `z_aaf` the
cell faces in z. A field that covers only part of an axis (a windowed field, such as the
free surface) gets a dimension of its own, with a numbered suffix: `z_aaf_2`.

The coordinates are x, y and z on a RectilinearGrid, and the longitude λ and the latitude φ
on a LatitudeLongitudeGrid. With a vertical coordinate that moves with the free surface
(z-star), the vertical dimensions hold the reference coordinate r, which is the height when
the free surface is at rest.
"""
import re
from typing import NamedTuple, Optional

# The axis of the grid along which each coordinate lies
AXES = dict(x="x", y="y", z="z", λ="x", φ="y", r="z")

_NAME = re.compile(r"^(?P<coordinate>" + "|".join(AXES) + r")_(?P<location>[acf]{3})(?:_(?P<window>[0-9]+))?$")


class Dimension(NamedTuple):
    coordinate: str            # what the dimension is named after: "x" for x_faa
    axis: str                  # the axis of the grid: "x", "y" or "z"
    position: str              # "center" or "face"
    window: Optional[int]      # the suffix of a windowed field's own dimension: 2 for z_aaf_2


def parse_dimension(name):
    """The `Dimension` that an Oceananigans dimension name describes, or None for any other name."""
    match = _NAME.match(str(name))
    if match is None:
        return None

    coordinate, location, window = match.group("coordinate", "location", "window")
    axis = AXES[coordinate]
    slot = "xyz".index(axis)
    letter, others = location[slot], location[:slot] + location[slot + 1:]
    if letter == "a" or others != "aa":
        return None

    return Dimension(coordinate, axis, "center" if letter == "c" else "face", int(window) if window else None)


def physical_names(dims):
    """
    The coordinate of each of `dims` that Oceananigans named, such as {"x_faa": "x", "z_aac_2": "z"}.
    The other dimensions are left out.
    """
    parsed = { name : parse_dimension(name) for name in dims }
    return { name : dimension.coordinate for name, dimension in parsed.items() if dimension is not None }
