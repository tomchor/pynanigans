import re as _re
from importlib import metadata as _metadata
from pathlib import Path as _Path

# The version is defined once, in pyproject.toml. An installed package, regular or editable,
# carries it in its metadata. A source tree that is only on the path, and was never
# installed, has no metadata but still has pyproject.toml next to the package. (A regular
# install doesn't ship that file, so it can't be the only place to look.)
try:
    __version__ = _metadata.version("pynanigans")
except _metadata.PackageNotFoundError:
    _pyproject = _Path(__file__).parent.parent / "pyproject.toml"
    _declared = (_re.search(r'^version\s*=\s*"([^"]+)"', _pyproject.read_text(), _re.MULTILINE)
                 if _pyproject.is_file() else None)
    __version__ = _declared.group(1) if _declared else "unknown"

from .grids import get_metrics, get_coords, get_grid
from .utils import *
from . import pnplot
from . import utils

