import re
from pathlib import Path

import pynanigans


def test_version_matches_pyproject():
    """`pynanigans.__version__` is the version that pyproject.toml defines."""
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    declared = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE).group(1)
    assert pynanigans.__version__ == declared
