import shutil
import tarfile
from pathlib import Path

import dask
import numpy as np
import pytest
import xarray as xr
from casacore.tables import table
from xradio.measurement_set import convert_msv2_to_processing_set

from ska_sdp_instrumental_calibration.data_managers.msv4 import (
    MSReader,
    MSv4Node,
    ProcessingSet,
    msv4_time_to_mjd_seconds,
)
from ska_sdp_instrumental_calibration.data_managers.msv4.processing_set import (  # noqa: E501
    read_phased_array_xds,
)
from ska_sdp_instrumental_calibration.data_managers.msv4.reader import (
    concat_along_time,
    resolve_single,
    select_field_times,
)
from ska_sdp_instrumental_calibration.data_managers.telescope import Telescope
from ska_sdp_instrumental_calibration.data_managers.visibility import (
    read_antenna_response_data,
    read_visibility_from_zarr,
    write_ms_to_zarr,
)

TEST_ROOT = Path(__file__).resolve().parent / "../../../../"
MS_TAR = TEST_ROOT / "e2e/resources/test.ms.tgz"

# Shape of the test MS: (time, baseline, frequency, polarization)
MS_SHAPE = (20, 153, 100, 4)


@pytest.fixture(scope="module")
def ms_path(tmp_path_factory):
    temp_dir: Path = tmp_path_factory.mktemp("msv2")
    with tarfile.open(MS_TAR, "r:*") as tar:
        tar.extractall(path=temp_dir)
        ms_name = tar.getnames()[0].split("/")[0]
    return (temp_dir / ms_name).as_posix()


@pytest.fixture(scope="module")
def ps_path(ms_path, tmp_path_factory):
    path = (tmp_path_factory.mktemp("ps") / "test.ps.zarr").as_posix()
    # Stored with time chunks, unlike the chunks the pipeline reads with
    convert_msv2_to_processing_set(
        in_file=ms_path,
        out_file=path,
        partition_scheme=["FIELD_ID"],
        main_chunksize={"time": 5},
        persistence_mode="w",
    )
    return path


def _read(path, nchannels_per_chunk=MS_SHAPE[2], **selection) -> MSv4Node:
    """The node MSReader reads from a single input."""
    (node,) = MSReader([path], **selection).read(nchannels_per_chunk)
    return node


def test_should_detect_msv2_and_processing_sets(ms_path, ps_path):
    assert ProcessingSet(ms_path).input_type == "msv2"
    assert ProcessingSet(ps_path).input_type == "ps"


def test_should_raise_for_mixed_inputs(ms_path, ps_path):
    with pytest.raises(ValueError, match="mix MSv2"):
        MSReader([ms_path, ps_path])


def test_should_raise_for_unknown_or_missing_inputs(tmp_path):
    with pytest.raises(ValueError, match="neither an MSv2"):
        MSReader([tmp_path.as_posix()])

    with pytest.raises(ValueError, match="No input"):
        MSReader([])


def test_should_list_nodes_and_summary(ms_path, ps_path):
    assert ProcessingSet(ps_path).node_names() == ["test_0"]
    assert ProcessingSet(ms_path).node_names() == ["test_partition_000"]
    assert (
        ProcessingSet(ps_path).node_names(["OBSERVE_TARGET#ON_SOURCE"]) == []
    )

    summary = ProcessingSet(ps_path).summary()
    assert list(summary["name"]) == ["test_0"]
    assert summary["shape"][0] == MS_SHAPE
    # MSv2 field names are those of the MSv2, without the xradio suffix
    assert list(ProcessingSet(ms_path).summary()["field_name"][0]) == [
        "CAL_FIELD"
    ]


def test_should_open_one_node_with_requested_chunks(ps_path):
    node = ProcessingSet(ps_path).node("test_0", chunks={"frequency": 30})

    assert node.name == "test_0"
    # Read with these chunks, although stored with time chunks of 5
    assert node.ds.chunksizes == {
        "time": (20,),
        "baseline_id": (153,),
        "frequency": (30, 30, 30, 10),
        "polarization": (4,),
        "uvw_label": (3,),
    }
    assert node.field_name == "CAL_FIELD_0"


def test_should_raise_opening_absent_node(ps_path):
    with pytest.raises(KeyError, match="No MSv4 node 'other'"):
        ProcessingSet(ps_path).node("other")


@pytest.mark.parametrize("path", ["ms_path", "ps_path"])
def test_should_read_station_layout_of_any_input(request, ms_path, path):
    expected = dict(read_antenna_response_data(ms_path))
    del expected["delay_directions"]

    layout = ProcessingSet(request.getfixturevalue(path)).station_layout()

    assert layout.keys() == expected.keys()
    for key, value in layout.items():
        np.testing.assert_array_equal(value, expected[key], err_msg=key)


def test_should_read_msv2_selection_shape(ms_path):
    assert ProcessingSet(ms_path).msv2_selection_shape(0, 0) == MS_SHAPE


def test_should_raise_reading_shape_for_absent_selection(ms_path):
    with pytest.raises(ValueError, match="DATA_DESC_ID 5 not found"):
        ProcessingSet(ms_path).msv2_selection_shape(0, 5)

    with pytest.raises(ValueError, match="No rows with FIELD_ID 3"):
        ProcessingSet(ms_path).msv2_selection_shape(3, 0)


def test_should_open_the_only_field_and_spw(ps_path):
    ms_xdt = _read(ps_path)

    assert ms_xdt.field_name == "CAL_FIELD_0"
    assert ms_xdt.ds.frequency.attrs["spectral_window_name"] == "spw_0"
    assert ms_xdt.correlated_data.shape == MS_SHAPE
    assert list(ms_xdt.attrs["data_groups"]) == ["base"]
    # Variables of other data groups are dropped
    assert "VISIBILITY_MODEL" not in ms_xdt.ds
    assert "antenna_xds" in ms_xdt.children
    assert "phased_array_xds" in ms_xdt.children


def test_should_select_data_group_field_and_spw_by_name(ps_path):
    ms_xdt = _read(
        ps_path,
        field_name="CAL_FIELD_0",
        spw_name="spw_0",
        scan_intents=["CALIBRATE_BANDPASS#ON_SOURCE"],
        data_group="model",
    )

    assert "VISIBILITY_MODEL" in ms_xdt.ds
    assert "VISIBILITY" not in ms_xdt.ds
    assert list(ms_xdt.attrs["data_groups"]) == ["model"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"field_name": "OTHER"}, "field_name 'OTHER' not found"),
        ({"spw_name": "spw_9"}, "spw_name 'spw_9' not found"),
        ({"data_group": "corrected"}, "Data group 'corrected' not found"),
        ({"scan_intents": ["OBSERVE_TARGET#ON_SOURCE"]}, "No MSv4 data"),
    ],
)
def test_should_raise_for_absent_selection(ps_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _read(ps_path, **kwargs)


def test_resolve_single_should_require_a_name_when_ambiguous():
    assert resolve_single("field", None, {"A"}, "ps") == "A"
    assert resolve_single("field", "B", {"A", "B"}, "ps") == "B"

    with pytest.raises(ValueError, match=r"2 fields \['A', 'B'\]"):
        resolve_single("field", None, {"A", "B"}, "ps")


def test_should_keep_only_time_steps_of_the_selected_field(ps_path):
    ms_xdt = _read(ps_path).tree
    field_names = np.where(
        np.arange(MS_SHAPE[0]) % 2 == 0, "CAL_FIELD_0", "OTHER_1"
    )
    two_fields = ms_xdt.copy(deep=False)
    two_fields.ds = ms_xdt.to_dataset().assign_coords(
        field_name=("time", field_names)
    )

    selected = select_field_times(two_fields, "CAL_FIELD_0")

    np.testing.assert_array_equal(
        selected.ds.time.values, ms_xdt.ds.time.values[::2]
    )
    assert set(selected.ds.field_name.values) == {"CAL_FIELD_0"}
    assert select_field_times(ms_xdt, "CAL_FIELD_0") is ms_xdt


def test_should_concat_nodes_along_time(ps_path):
    ms_xdt = _read(ps_path).tree
    ds = ms_xdt.to_dataset()
    halves = []
    # Pass the later half first, to check the result is sorted by time
    for time_slice in (slice(10, None), slice(None, 10)):
        node = ms_xdt.copy(deep=False)
        node.ds = ds.isel(time=time_slice)
        halves.append(node)

    combined = concat_along_time(halves)

    np.testing.assert_array_equal(combined.ds.time.values, ds.time.values)
    np.testing.assert_array_equal(
        combined.ds.VISIBILITY.values, ds.VISIBILITY.values
    )
    assert "antenna_xds" in combined.children


def test_should_raise_concatenating_nodes_with_different_frequencies(
    ps_path,
):
    ms_xdt = _read(ps_path).tree
    shifted = ms_xdt.copy(deep=False)
    shifted.ds = ms_xdt.to_dataset().assign_coords(
        frequency=ms_xdt.ds.frequency.values + 1.0
    )

    with pytest.raises(ValueError, match="their frequency differ"):
        concat_along_time([ms_xdt, shifted])


def test_should_read_processing_set_with_pipeline_chunks(ps_path):
    ms_xdt = _read(ps_path, 30)

    assert ms_xdt.ds.chunksizes == {
        "time": (20,),
        "baseline_id": (153,),
        "frequency": (30, 30, 30, 10),
        "polarization": (4,),
        "uvw_label": (3,),
    }


# The MSv4 helpers below replace attributes of the MSv2 Visibility. They are
# checked against the MSv2 Visibility reader on the same MS.


@pytest.fixture(scope="module")
def msv2_vis(ms_path, tmp_path_factory):
    cache_dir = tmp_path_factory.mktemp("vis_cache").as_posix()
    chunks = {
        "time": -1,
        "baselineid": -1,
        "frequency": -1,
        "polarisation": -1,
        "spatial": -1,
    }
    dask.compute(write_ms_to_zarr(ms_path, cache_dir, chunks))
    return read_visibility_from_zarr(cache_dir, chunks)


@pytest.fixture(scope="module", params=["ps", "msv2"])
def ms_xdt(request, ms_path, ps_path):
    """
    MSv4 node of the test MS, from the Processing Set converted by xradio
    or read in place from the MSv2 with xarray-ms.
    """
    return _read(ps_path if request.param == "ps" else ms_path)


def _msv2_baseline_index(msv2_vis, antenna1, antenna2):
    """Position in the MSv2 Visibility of each (antenna1, antenna2)."""
    pairs = list(
        zip(msv2_vis.antenna1.values, msv2_vis.antenna2.values, strict=True)
    )
    return np.array(
        [pairs.index(pair) for pair in zip(antenna1, antenna2, strict=True)]
    )


def test_should_convert_msv4_time_to_msv2_time(ms_path, ms_xdt):
    with table(ms_path, ack=False) as tb:
        msv2_times = np.unique(tb.getcol("TIME"))

    np.testing.assert_array_equal(
        msv4_time_to_mjd_seconds(ms_xdt.ds.time.values), msv2_times
    )


def test_should_read_phase_centre_and_location_as_msv2_reader(
    ms_xdt, msv2_vis
):
    phase_centre = ms_xdt.phase_centre
    location = ms_xdt.array_location

    assert phase_centre.frame.name == msv2_vis.phasecentre.frame.name
    assert phase_centre.ra.rad == msv2_vis.phasecentre.ra.rad
    assert phase_centre.dec.rad == msv2_vis.phasecentre.dec.rad
    np.testing.assert_array_equal(
        [c.to_value("m") for c in location.geocentric],
        [c.to_value("m") for c in msv2_vis.configuration.location.geocentric],
    )


def test_should_read_baseline_antennas_and_uvw_as_msv2_reader(
    ms_xdt, msv2_vis
):
    antenna1, antenna2 = ms_xdt.baseline_antenna_indices
    np.testing.assert_array_equal(
        ms_xdt.antenna_names,
        msv2_vis.configuration.names.values,
    )
    baseline_index = _msv2_baseline_index(msv2_vis, antenna1, antenna2)

    uvw = ms_xdt.uvw_for_prediction

    assert uvw.dims == ("time", "baseline_id", "uvw_label")
    # MSv4 keeps the MSv2 UVW sign, the Visibility reader negates it
    np.testing.assert_array_equal(
        uvw.values, msv2_vis.uvw.values[:, baseline_index, :]
    )
    np.testing.assert_array_equal(uvw.values, -ms_xdt.ds.UVW.values)


def test_should_read_antenna_response_data_as_msv2_reader(ms_path, ms_xdt):
    expected = read_antenna_response_data(ms_path)

    actual = ms_xdt.antenna_response_data

    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        assert isinstance(value, np.ndarray), key
        np.testing.assert_array_equal(value, expected[key], err_msg=key)


def test_should_raise_without_phased_array(ms_xdt):
    tree = ms_xdt.tree.copy(deep=False)
    del tree["phased_array_xds"]

    with pytest.raises(ValueError, match="no phased_array_xds"):
        _ = MSv4Node(tree).antenna_response_data


def test_should_compute_same_beams_from_msv4_and_msv2(ms_path, ms_xdt):
    frequencies = ms_xdt.ds.frequency.values[:3]
    time = msv4_time_to_mjd_seconds(ms_xdt.ds.time.values[0])
    direction = np.array([0.0, 0.0, 1.0])

    msv2_telescope = Telescope(ms_path, "oskar_dipole_cos")
    msv4_telescope = Telescope.from_msv4(ms_xdt, "oskar_dipole_cos")

    np.testing.assert_array_equal(
        msv4_telescope.station_response(
            time, frequencies, direction, direction
        ),
        msv2_telescope.station_response(
            time, frequencies, direction, direction
        ),
    )


@pytest.mark.parametrize("eb_ms", ["ms_path", "ps_path"])
def test_should_read_same_response_data_from_eb_ms(request, ms_xdt, eb_ms):
    expected = Telescope.for_visibilities(ms_xdt, "oskar_dipole_cos")

    actual = Telescope.for_visibilities(
        ms_xdt, "oskar_dipole_cos", request.getfixturevalue(eb_ms)
    )

    assert actual.response_data.keys() == expected.response_data.keys()
    for key, value in actual.response_data.items():
        np.testing.assert_array_equal(
            value, expected.response_data[key], err_msg=key
        )


# MSv2 inputs are read in place with xarray-ms. They must give the same MSv4
# as the Processing Set xradio converts the MSv2 to.


@pytest.fixture(scope="module")
def unchunked_ps_path(ms_path, tmp_path_factory):
    path = (tmp_path_factory.mktemp("ps") / "test.ps.zarr").as_posix()
    convert_msv2_to_processing_set(
        in_file=ms_path,
        out_file=path,
        partition_scheme=["FIELD_ID"],
        persistence_mode="w",
    )
    return path


@pytest.mark.parametrize("data_group", ["base", "model"])
def test_should_read_msv2_as_the_processing_set_converted_by_xradio(
    ms_path, unchunked_ps_path, data_group
):
    expected = _read(unchunked_ps_path, data_group=data_group).tree

    actual = _read(ms_path, data_group=data_group).tree

    assert actual.attrs["data_groups"].keys() == {data_group}
    assert (
        MSv4Node(actual).field_name
        == MSv4Node(expected).field_name
        == "CAL_FIELD_0"
    )
    actual_ds = actual.to_dataset(inherit=False)
    expected_ds = expected.to_dataset(inherit=False)
    assert sorted(actual_ds.data_vars) == sorted(expected_ds.data_vars)
    for name, variable in expected_ds.variables.items():
        # Strings may differ in width only, e.g. field_name <U11 and <U31
        if variable.dtype.kind == "U":
            assert actual_ds[name].dtype.kind == "U", name
        else:
            assert actual_ds[name].dtype == variable.dtype, name
        np.testing.assert_array_equal(
            actual_ds[name].values, variable.values, err_msg=name
        )
    assert set(actual.children) == set(expected.children)
    xr.testing.assert_equal(
        actual["phased_array_xds"].to_dataset(inherit=False),
        expected["phased_array_xds"].to_dataset(inherit=False),
    )
    # Without SOURCE rows, xradio names the source "Unknown" and xarray-ms
    # "UNKNOWN-<SOURCE_ID>". INST does not use source names.
    field_and_source = actual.attrs["data_groups"][data_group][
        "field_and_source"
    ]
    xr.testing.assert_equal(
        actual[field_and_source]
        .to_dataset(inherit=False)
        .drop_vars("source_name"),
        expected[field_and_source]
        .to_dataset(inherit=False)
        .drop_vars("source_name"),
    )


def test_should_read_msv2_lazily_with_pipeline_chunks(ms_path):
    ms_xdt = _read(ms_path, 30)

    assert ms_xdt.ds.VISIBILITY.chunks == (
        (MS_SHAPE[0],),
        (MS_SHAPE[1],),
        (30, 30, 30, 10),
        (MS_SHAPE[3],),
    )


def test_should_select_msv2_scan_intents(ms_path):
    ms_xdt = _read(ms_path, 30, scan_intents=["CALIBRATE_BANDPASS#ON_SOURCE"])

    assert ms_xdt.field_name == "CAL_FIELD_0"


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"field_id": 5}, ValueError, "FIELD_ID 5 not found"),
        ({"ddi_id": 3}, ValueError, "DATA_DESC_ID 3 not found"),
        (
            {"scan_intents": ["OBSERVE_TARGET#ON_SOURCE"]},
            ValueError,
            "No data with FIELD_ID 0 and DATA_DESC_ID 0",
        ),
        (
            {"data_group": "corrected"},
            ValueError,
            "Data group 'corrected' not found",
        ),
    ],
)
def test_should_raise_for_absent_msv2_selection(
    ms_path, kwargs, error, message
):
    with pytest.raises(error, match=message):
        _read(ms_path, 30, **kwargs)


def test_should_read_phased_array_as_xradio(ms_path, unchunked_ps_path):
    expected = _read(unchunked_ps_path)

    phased_array = read_phased_array_xds(
        ms_path, expected["antenna_xds"].to_dataset(inherit=False)
    )

    xr.testing.assert_identical(
        phased_array, expected["phased_array_xds"].to_dataset(inherit=False)
    )


def test_should_read_phased_array_of_antenna_subset_in_order(
    ms_path, unchunked_ps_path
):
    antenna_xds = _read(unchunked_ps_path)["antenna_xds"].to_dataset(
        inherit=False
    )
    subset = antenna_xds.isel(antenna_name=[5, 1])

    phased_array = read_phased_array_xds(ms_path, subset)
    full = read_phased_array_xds(ms_path, antenna_xds)

    xr.testing.assert_identical(
        phased_array, full.sel(antenna_name=subset.antenna_name.values)
    )


def test_should_not_read_phased_array_without_table(
    ms_path, unchunked_ps_path, tmp_path
):
    antenna_xds = _read(unchunked_ps_path)["antenna_xds"].to_dataset(
        inherit=False
    )
    copied_ms = (tmp_path / "copy.ms").as_posix()
    shutil.copytree(ms_path, copied_ms)
    shutil.rmtree(f"{copied_ms}/PHASED_ARRAY")

    assert read_phased_array_xds(copied_ms, antenna_xds) is None
