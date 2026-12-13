import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # plots are drawn without a display
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

# Where tests/make_netcdf.jl writes the output of Oceananigans that the tests read
OUTPUT_DIR = Path(__file__).parent / "data"
WRITE_OUTPUT = "julia --project=tests tests/make_netcdf.jl"


def output_required():
    """
    Whether a missing output file fails the tests that read it, rather than skipping them.
    CI requires the files (PYNANIGANS_REQUIRE_OUTPUT=1), so that a file that stops being
    written can't go unnoticed.
    """
    return os.environ.get("PYNANIGANS_REQUIRE_OUTPUT", "") not in ("", "0")


def skip_or_fail(message):
    if output_required():
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(scope="session")
def oceananigans_output():
    """The path to an output file of Oceananigans, given its name."""
    def path_of(filename):
        path = OUTPUT_DIR / filename
        if not path.is_file():
            skip_or_fail(f"{path} is missing. Write it with `{WRITE_OUTPUT}`.")
        return path
    return path_of


@pytest.fixture(scope="session")
def oceananigans_output_files():
    """The names of the output files of Oceananigans."""
    files = {path.name for path in OUTPUT_DIR.glob("*.nc")}
    if not files:
        skip_or_fail(f"There is no output in {OUTPUT_DIR}. Write it with `{WRITE_OUTPUT}`.")
    return files


@pytest.fixture(scope="session")
def make_dataset():
    """
    Makes a Dataset with a variable `u` of random values on the dimensions given with their
    lengths, such as `make_dataset(x_caa=10, z_aac=4)`, each with coordinates from 0 to 1,
    and a first dimension `time` if given its values.
    """
    def make(time=None, **sizes):
        coords = { dim : np.linspace(0, 1, n) for dim, n in sizes.items() }
        if time is not None:
            coords = dict(time=time) | coords
        shape = [ len(values) for values in coords.values() ]
        return xr.Dataset(data_vars=dict(u=(list(coords), np.random.rand(*shape))), coords=coords)
    return make


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def pytest_report_header(config):
    files = sorted(OUTPUT_DIR.glob("*.nc"))
    if not files:
        return f"Oceananigans output: none in {OUTPUT_DIR} (write it with `{WRITE_OUTPUT}`)"
    with xr.open_dataset(files[0]) as ds:
        written_by = ds.attrs.get("Oceananigans", "an unknown version of Oceananigans")
    return f"Oceananigans output: {len(files)} files in {OUTPUT_DIR}. {written_by}"
