import re as _re
from importlib import metadata as _metadata
from pathlib import Path as _Path


def _source_tree_version(pyproject):
    """The version that the file `pyproject` declares, or "unknown" if there is none to read."""
    if not pyproject.is_file():
        return "unknown"
    declared = _re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(), _re.MULTILINE)
    return declared.group(1) if declared else "unknown"


def _version(pyproject=_Path(__file__).parent.parent / "pyproject.toml"):
    """
    The version, which is defined once, in pyproject.toml. An installed package, regular or
    editable, carries it in its metadata. A source tree that is only on the path, and was never
    installed, has no metadata but still has pyproject.toml next to the package. (A regular
    install doesn't ship that file, so it can't be the only place to look.)
    """
    try:
        return _metadata.version("pynanigans")
    except _metadata.PackageNotFoundError:
        return _source_tree_version(pyproject)


__version__ = _version()

from .grids import get_metrics, get_coords, get_grid, read_topology
from .utils import *
from . import accessor  # registers DataArray.pn and Dataset.pn
from . import pnplot
from . import utils

