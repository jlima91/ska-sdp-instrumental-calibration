import dask.array as da
import numpy as np
import pytest
import xarray as xr

from ska_sdp_instrumental_calibration.data_managers.msv4 import MSv4Node

# Antennas in antenna_xds order, and baselines in the antenna order of the
# data. The second baseline has antenna1 > antenna2 (in antenna_xds order),
# to check that baselines are not reordered.
ANTENNA_NAMES = ["a0", "a1", "a2"]
BASELINE_ANTENNAS = [("a0", "a1"), ("a2", "a1"), ("a0", "a2")]
# Geocentric ITRS positions near SKA-Low, in metres
ANTENNA_POSITIONS = np.array(
    [
        [-2565018.0, 5085711.0, -2861033.0],
        [-2565118.0, 5085661.0, -2861003.0],
        [-2564918.0, 5085791.0, -2861093.0],
    ]
)
PHASE_CENTRE_RAD = (3.45426162, -0.38882398)
NTIMES, NFREQS, NCHANNELS_PER_CHUNK = 4, 6, 2
INTEGRATION_TIME, CHANNEL_WIDTH = 3.0, 1e6


def _make_ms_xdt(polarization=("XX", "XY", "YX", "YY")) -> MSv4Node:
    """
    Minimal MSv4 node, as returned by MSReader.read: a single data group,
    field and spectral window, with antenna_xds and field and source
    children.
    """
    rng = np.random.default_rng(1234)
    nbaselines, npol = len(BASELINE_ANTENNAS), len(polarization)
    vis_shape = (NTIMES, nbaselines, NFREQS, npol)
    vis_chunks = (NTIMES, nbaselines, NCHANNELS_PER_CHUNK, npol)

    visibility = rng.normal(size=vis_shape) + 1j * rng.normal(size=vis_shape)
    uvw = rng.uniform(-500.0, 500.0, size=(NTIMES, nbaselines, 3))

    vis = xr.Dataset(
        {
            "VISIBILITY": (
                ("time", "baseline_id", "frequency", "polarization"),
                da.from_array(
                    visibility.astype(np.complex64), chunks=vis_chunks
                ),
            ),
            "FLAG": (
                ("time", "baseline_id", "frequency", "polarization"),
                da.zeros(vis_shape, dtype=bool, chunks=vis_chunks),
            ),
            "WEIGHT": (
                ("time", "baseline_id", "frequency", "polarization"),
                da.from_array(
                    rng.uniform(0.5, 1.5, size=vis_shape).astype(np.float32),
                    chunks=vis_chunks,
                ),
            ),
            "UVW": (
                ("time", "baseline_id", "uvw_label"),
                da.from_array(uvw, chunks=-1),
                {"type": "uvw", "units": "m", "frame": "fk5"},
            ),
        },
        coords={
            "time": (
                "time",
                9.469e8 + INTEGRATION_TIME * np.arange(NTIMES),
                {
                    "type": "time",
                    "units": "s",
                    "scale": "utc",
                    "format": "unix",
                    "integration_time": {
                        "data": INTEGRATION_TIME,
                        "dims": [],
                        "attrs": {"units": "s", "type": "quantity"},
                    },
                },
            ),
            "field_name": ("time", ["field_0"] * NTIMES),
            "baseline_id": np.arange(nbaselines),
            "baseline_antenna1_name": (
                "baseline_id",
                [a1 for a1, _ in BASELINE_ANTENNAS],
            ),
            "baseline_antenna2_name": (
                "baseline_id",
                [a2 for _, a2 in BASELINE_ANTENNAS],
            ),
            "frequency": (
                "frequency",
                1.2e8 + CHANNEL_WIDTH * np.arange(NFREQS),
                {
                    "type": "spectral_coord",
                    "units": "Hz",
                    "channel_width": {
                        "data": CHANNEL_WIDTH,
                        "dims": [],
                        "attrs": {"units": "Hz", "type": "quantity"},
                    },
                },
            ),
            "polarization": list(polarization),
            "uvw_label": ["u", "v", "w"],
        },
        attrs={
            "type": "visibility",
            "data_groups": {
                "base": {
                    "correlated_data": "VISIBILITY",
                    "flag": "FLAG",
                    "weight": "WEIGHT",
                    "uvw": "UVW",
                    "field_and_source": "field_and_source_base_xds",
                }
            },
        },
    )
    antenna_xds = xr.Dataset(
        {
            "ANTENNA_POSITION": (
                ("antenna_name", "cartesian_pos_label"),
                ANTENNA_POSITIONS,
                {"type": "location", "units": "m", "frame": "ITRS"},
            )
        },
        coords={
            "antenna_name": ANTENNA_NAMES,
            "cartesian_pos_label": ["x", "y", "z"],
        },
    )
    field_and_source_xds = xr.Dataset(
        {
            "FIELD_PHASE_CENTER_DIRECTION": (
                ("field_name", "sky_dir_label"),
                [PHASE_CENTRE_RAD],
                {"type": "sky_coord", "units": "rad", "frame": "fk5"},
            )
        },
        coords={"field_name": ["field_0"], "sky_dir_label": ["ra", "dec"]},
    )
    tree = xr.DataTree.from_dict(
        {
            "/": vis,
            "/antenna_xds": antenna_xds,
            "/field_and_source_base_xds": field_and_source_xds,
        }
    )
    return MSv4Node(tree)


@pytest.fixture
def make_ms_xdt():
    """Factory of minimal MSv4 nodes, see :func:`_make_ms_xdt`."""
    return _make_ms_xdt
