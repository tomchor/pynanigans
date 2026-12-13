import re
from importlib import metadata
from pathlib import Path

import pynanigans


def test_version_matches_pyproject():
    """`pynanigans.__version__` is the version that pyproject.toml defines."""
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    declared = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE).group(1)
    assert pynanigans.__version__ == declared


def test_version_of_a_source_tree_that_was_never_installed(monkeypatch, tmp_path):
    """Without metadata to read, the version comes from the pyproject.toml next to the package."""
    def not_installed(distribution_name):
        raise metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(metadata, "version", not_installed)

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "pynanigans"\nversion = "1.2.3"\n')
    assert pynanigans._version(pyproject) == "1.2.3"


def test_source_tree_version(tmp_path):
    """The fallback reads the version that a pyproject.toml declares, if there is one."""
    pyproject = tmp_path / "pyproject.toml"
    assert pynanigans._source_tree_version(pyproject) == "unknown"  # no file

    pyproject.write_text('[project]\nname = "pynanigans"\n')
    assert pynanigans._source_tree_version(pyproject) == "unknown"  # a file that declares no version

    pyproject.write_text('[project]\nname = "pynanigans"\nversion = "1.2.3"\n')
    assert pynanigans._source_tree_version(pyproject) == "1.2.3"
