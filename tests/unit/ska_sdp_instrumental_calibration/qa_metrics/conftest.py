"""
Test data of the QA metrics: field_a with two stations, its run metadata
and its data products, all kept in memory: the files the QA metrics read
and write are kept in memory too, so no test reads or writes a file.
"""

import io
from contextlib import ExitStack
from copy import deepcopy
from functools import partial

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from mock import MagicMock, patch

from ska_sdp_instrumental_calibration.data_managers.h5parm import (
    to_null_terminated_bytes,
)
from ska_sdp_instrumental_calibration.data_managers.schema.calibration_set import (  # noqa: E501
    GainCalibrationSetXds,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository import (
    gaintable as gaintable_repository,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.gain_fits import (
    export_gain_fits_to_zarr,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.pre_flagging import (  # noqa: E501
    write_pre_flagging,
)
from ska_sdp_instrumental_calibration.xarray_processors.delay import DelayTable

TEXT_FILE_MODULES = (
    "ska_sdp_instrumental_calibration.qa_metrics.repository.pre_flagging",
    "ska_sdp_instrumental_calibration.qa_metrics.repository.run_manifest",
    "ska_sdp_instrumental_calibration.qa_metrics.view.qa_metric_report",
)


@pytest.fixture(autouse=True)
def clear_gaintable_cache():
    """
    A gaintable read cached by one test must not leak into the next
    """
    gaintable_repository._read_one.cache_clear()
    yield
    gaintable_repository._read_one.cache_clear()


@pytest.fixture(autouse=True)
def text_files():
    """
    Text files of the QA directory, kept in memory and keyed by path: the
    run metadata, the pre-flagging data and the report pages the QA
    metrics read and write. A path not in it is a file that was not
    produced. No directory is created.
    """
    files = {}

    def _open(path, mode="r", **kwargs):
        if "w" not in mode:
            if path not in files:
                raise FileNotFoundError(path)
            return io.StringIO(files[path])
        files[path] = ""
        text_file = MagicMock(name=path)
        text_file.__enter__.return_value.write.side_effect = (
            lambda text: files.__setitem__(path, files[path] + text)
        )
        return text_file

    with ExitStack() as stack:
        for module in TEXT_FILE_MODULES:
            stack.enter_context(
                patch(f"{module}.open", side_effect=_open, create=True)
            )
        stack.enter_context(
            patch("os.path.exists", side_effect=files.__contains__)
        )
        stack.enter_context(patch("os.makedirs"))
        yield files


@pytest.fixture(autouse=True)
def h5parm_files():
    """
    H5parm files of the QA directory, kept in memory and keyed by path:
    the groups and datasets h5py reads from each, or the error h5py raises
    opening it. A path not in it is a file that was not produced.
    """
    files = {}

    def _open(path, mode="r"):
        if path not in files:
            raise FileNotFoundError(path)
        if isinstance(files[path], Exception):
            raise files[path]
        h5_file = MagicMock(name=path)
        h5_file.__enter__.return_value = files[path]
        return h5_file

    with patch("h5py.File", side_effect=_open):
        yield files


@pytest.fixture(autouse=True)
def zarr_stores():
    """
    Zarr stores of the QA directory, kept in memory and keyed by path: the
    dataset written to each, or the error xarray raises opening it. A path
    not in it is a store that was not produced.
    """
    stores = {}

    def _open_zarr(path, **kwargs):
        if path not in stores:
            raise FileNotFoundError(path)
        if isinstance(stores[path], Exception):
            raise stores[path]
        return stores[path]

    def _to_zarr(dataset, path, **kwargs):
        stores[path] = dataset

    with patch("xarray.open_zarr", side_effect=_open_zarr), patch.object(
        xr.Dataset, "to_zarr", autospec=True, side_effect=_to_zarr
    ):
        yield stores


@pytest.fixture
def stations():
    """
    Stations of field_a as load_data records them: MS station ID and
    position keyed by MS station name, in configuration order.
    """
    return {
        "station_a": {"name": "0", "position": [1.0, 2.0, 3.0]},
        "station_b": {"name": "1", "position": [4.0, 5.0, 6.0]},
    }


def _build_field_metadata(
    *,
    stations,
    ms={"ms_a": "/data/a.ms"},
    timestamps={"ms_a": [10.0, 20.0, 30.0]},
    channels=64,
    phase_centre={"ra": 90.0, "dec": -30.0},
    final_gaintable="/qa/dir/field_a.h5parm",
    pre_flagging={"ms_a": "/qa/dir/derived/ms_a/pre-flagging-data.json"},
    gain_fits={"ms_a": "/qa/dir/derived/ms_a/gain_fit_flag.zarr"},
    flagging_gaintable={"ms_a": "/qa/dir/ms_a-flag_gain.h5parm"},
    bandpass_gaintable={"ms_a": "/qa/dir/ms_a-bandpass.h5parm"},
    bandpass_refant=3,
    delay_gaintable={"ms_a": "/qa/dir/ms_a-delay.h5parm"},
    delaytable={"ms_a": "/qa/dir/ms_a-delaytable.h5parm"},
    delay_refant=3,
):
    """
    Build the run metadata of field_a as each section of its report gets
    it: the data the stages record for one MS, ms_a, as read from the run
    metadata. Each keyword is one recorded entry, its default what the
    stages record; None leaves the entry out, as if its stage did not
    record it. The paths are recorded only: no product is kept for them.

    Parameters
    ----------
    stations : dict
        Stations, recorded by load_data.
    ms : dict, optional
        MS path keyed by MS prefix, recorded by load_data.
    timestamps : dict, optional
        Timestamps keyed by MS prefix, recorded by load_data.
    channels : int, optional
        Number of channels, recorded by data_exports.
    phase_centre : dict, optional
        Phase centre, recorded by load_data.
    final_gaintable : str, optional
        Path of the final gaintable, recorded by data_exports.
    pre_flagging : dict, optional
        Path of the pre-flagging data keyed by MS prefix, recorded by
        load_data.
    gain_fits : dict, optional
        Path of the gain fits keyed by MS prefix, recorded by flag_gain.
    flagging_gaintable : dict, optional
        Path of the gain flagging gaintable keyed by MS prefix, recorded
        by flag_gain.
    bandpass_gaintable : dict, optional
        Path of the bandpass gaintable keyed by MS prefix, recorded by
        bandpass_calibration.
    bandpass_refant : int, optional
        Bandpass reference antenna, recorded by bandpass_calibration.
    delay_gaintable : dict, optional
        Path of the delay gaintable keyed by MS prefix, recorded by
        delay_calibration.
    delaytable : dict, optional
        Path of the delay table keyed by MS prefix, recorded by
        delay_calibration.
    delay_refant : int, optional
        Delay reference antenna, recorded by delay_calibration.

    Returns
    -------
    FieldMetadata
        Run metadata of field_a, with its own copy of the data.
    """
    recorded = {
        "metadata_summary": {
            "MS": ms,
            "timestamps": timestamps,
            "stations": stations,
            "channels": channels,
            "phase_centre": phase_centre,
            "final_gaintable": final_gaintable,
        },
        "flagging": {
            "pre_flagging": pre_flagging,
            "gain_fits": gain_fits,
            "gaintable": flagging_gaintable,
        },
        "bandpass": {
            "gaintable": bandpass_gaintable,
            "refant": bandpass_refant,
        },
        "delay": {
            "gaintable": delay_gaintable,
            "delaytable": delaytable,
            "refant": delay_refant,
        },
    }
    sections = {
        section: {
            label: data for label, data in labels.items() if data is not None
        }
        for section, labels in recorded.items()
    }
    return FieldMetadata(
        "field_a",
        "/qa/dir",
        sections=deepcopy(
            {section: labels for section, labels in sections.items() if labels}
        ),
    )


@pytest.fixture
def build_field_metadata(stations):
    """
    Builder of the run metadata of field_a, for the cases a test needs:
    see _build_field_metadata.
    """
    return partial(_build_field_metadata, stations=stations)


@pytest.fixture
def field_metadata(build_field_metadata):
    """Run metadata of field_a, with every entry the stages record."""
    return build_field_metadata()


@pytest.fixture
def gaintable(stations):
    """Gaintable of 2 times and 2 channels, with unit gains and weights."""
    shape = (2, len(stations), 2, 4)
    return GainCalibrationSetXds.constructor(
        gain=np.ones(shape, dtype=complex),
        weight=np.ones(shape),
        residual=np.zeros((2, 2, 4)),
        time=np.array([10.0, 20.0]),
        interval=np.ones(2),
        frequency=np.linspace(1e8, 2e8, 2),
        antenna_name=np.array(list(stations)),
        polarization=np.array(["XX", "XY", "YX", "YY"]),
        jones_type="B",
    )


@pytest.fixture
def delaytable(stations):
    """
    Delay table of 3 times, in seconds: the delays of station_b are twice
    those of station_a, and the offsets a tenth of the delays.
    """
    delay = np.array(
        [
            [[10e-9, 30e-9], [20e-9, 60e-9]],
            [[20e-9, 40e-9], [40e-9, 80e-9]],
            [[100e-9, 300e-9], [200e-9, 600e-9]],
        ]
    )
    return DelayTable.constructor(
        delay=delay,
        offset=delay / 10,
        time=np.array([100.0, 200.0, 300.0]),
        antenna_name=np.array(list(stations)),
        pol=["XX", "YY"],
    )


def _delaytable_h5parm(delaytable):
    """
    Groups and datasets h5py reads from the H5parm of a delay table, as
    export_clock_to_h5parm writes them: names and labels as null
    terminated bytes.

    Parameters
    ----------
    delaytable : DelayTable
        Delay table of the H5parm.

    Returns
    -------
    dict
        Clock soltab of the H5parm, keyed by its path in the file.
    """
    val = MagicMock(name="val")
    val.__getitem__.return_value = delaytable.delay.data
    val.attrs = {"AXES": np.bytes_("time,ant,pol")}
    return {
        "sol000/clock000": {
            "val": val,
            "offset": delaytable.offset.data,
            "time": delaytable.time.data,
            "ant": to_null_terminated_bytes(delaytable.antenna_name.data),
            "pol": to_null_terminated_bytes(delaytable.pol.data),
        }
    }


@pytest.fixture
def delaytable_h5parm():
    """
    Builder of the H5parm of a delay table: see _delaytable_h5parm.
    """
    return _delaytable_h5parm


@pytest.fixture
def delaytable_paths(h5parm_files, delaytable, delaytable_h5parm):
    """
    The delay table of each MS, keyed by MS prefix: one time of the delay
    table per MS, kept as the H5parm the delay stage writes.
    """
    paths = {}
    for index, ms_prefix in enumerate(["ms_a", "ms_b", "ms_c"]):
        paths[ms_prefix] = f"/qa/dir/{ms_prefix}-delaytable.h5parm"
        h5parm_files[paths[ms_prefix]] = delaytable_h5parm(
            delaytable.isel(time=[index])
        )
    return paths


@pytest.fixture
def pre_flagging_counts():
    """Pre-flagging counts of one MS of 2 channels, per station."""
    return {
        "flagged": [2, 0],
        "total": [8, 8],
        "unsolvable": [0, 1],
        "nchannels": 2,
    }


@pytest.fixture
def pre_flagging_path(text_files, pre_flagging_counts):
    """The pre-flagging counts of ms_a, kept as load_data writes them."""
    path = "/qa/dir/derived/ms_a/pre-flagging-data.json"
    write_pre_flagging(pre_flagging_counts, path)
    return path


@pytest.fixture
def gain_fits(gaintable):
    """Amplitude and phase fits of the gains, as dask arrays."""
    gain = gaintable.CALPARAM_GAIN
    rng = np.random.default_rng(0)
    return {
        name: gain.copy(data=da.from_array(rng.random(gain.shape), chunks=1))
        for name in ("amp_fit", "phase_fit")
    }


@pytest.fixture
def gain_fits_paths(zarr_stores, gain_fits, gaintable):
    """
    The gain fits of each MS, keyed by MS prefix: one time of the
    gaintable per MS, kept as the gain flagging stage writes them.
    """
    paths = {}
    for index, ms_prefix in enumerate(["ms_a", "ms_b"]):
        paths[ms_prefix] = f"/qa/dir/derived/{ms_prefix}/gain_fit_flag.zarr"
        export_gain_fits_to_zarr(
            {name: fit.isel(time=[index]) for name, fit in gain_fits.items()},
            gaintable.isel(time=[index]),
            paths[ms_prefix],
            attrs={"soltype": "amp-phase", "normalize_gains": 1},
        )
    return paths
