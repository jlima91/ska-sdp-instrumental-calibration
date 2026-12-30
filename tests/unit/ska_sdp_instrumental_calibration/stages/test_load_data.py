import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from mock import MagicMock, patch
from pydantic import ValidationError

from ska_sdp_instrumental_calibration.qa_metrics.repository.manifest_schema import (  # noqa: E501
    ManifestSchema,
)
from ska_sdp_instrumental_calibration.scheduler import UpstreamOutput
from ska_sdp_instrumental_calibration.stages.load_data import (
    Tags,
    _estimate_nchannels_per_chunk,
    load_data_stage,
)

MODULE = "ska_sdp_instrumental_calibration.stages.load_data"


# Stations of the input: antenna names (as the gaintable antenna names)
# and their station names
ANTENNA_NAMES = ["S8-1", "S8-2"]
STATION_NAMES = ["0", "1"]
ANTENNA_POSITIONS = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

RECORDED_STATIONS = {
    "S8-1": {"name": "0", "position": [1.0, 2.0, 3.0]},
    "S8-2": {"name": "1", "position": [4.0, 5.0, 6.0]},
}


def _run_stage(inputs, export_qa_data=False, **overrides):
    """Run load_data_stage with default config, overriding some values."""
    config = {
        "field_id": 0,
        "ddi_id": 0,
        "field_name": None,
        "spw_name": None,
        "scan_intents": None,
        "data_group": "base",
        "nchannels_per_chunk": 8,
    }
    config.update(overrides)
    return load_data_stage(
        UpstreamOutput(), "/qa", inputs, export_qa_data, *config.values()
    )


def _node(field_name, times=(1.0, 2.0)):
    # The run metadata validates its values, so a bare MagicMock is not
    # enough
    return MagicMock(
        name=f"node {field_name}",
        field_name=field_name,
        antenna_names=np.array(ANTENNA_NAMES),
        station_names=np.array(STATION_NAMES),
        antenna_positions=np.array(ANTENNA_POSITIONS),
        phase_centre=SkyCoord(ra=90.0, dec=-30.0, unit="deg"),
        time_mjd_seconds=np.array(times),
        integration_time=10.0,
    )


def _input(prefix):
    return MagicMock(
        prefix=prefix,
        path=f"/data/{prefix}.ms",
        array_centre=[7.0, 8.0, 9.0],
    )


@pytest.fixture
def reader_mock():
    """MSReader of two inputs, a and b, both of field CAL_FIELD_0."""
    with patch(f"{MODULE}.MSReader") as reader_class:
        reader = reader_class.return_value
        reader.inputs = [_input("a"), _input("b")]
        reader.read.return_value = [
            _node("CAL_FIELD_0"),
            _node("CAL_FIELD_0", times=(3.0, 4.0)),
        ]
        yield reader_class


@pytest.fixture
def gaintable_mock():
    with patch(f"{MODULE}.create_gaintable_from_msv4") as mock:
        yield mock


def test_should_have_the_expected_default_configuration():
    expected_config = {
        "load_data": {
            "field_id": 0,
            "ddi_id": 0,
            "field_name": None,
            "spw_name": None,
            "scan_intents": None,
            "data_group": "base",
            "nchannels_per_chunk": "auto",
        }
    }

    assert load_data_stage.__stage__.config == expected_config


def test_load_data_stage_is_a_broadcaster():
    assert load_data_stage in Tags.BROADCASTER


def test_should_read_inputs_with_the_selection(reader_mock, gaintable_mock):
    _run_stage(
        ["/data/a.ms", "/data/b.ms/"],
        field_id=2,
        ddi_id=3,
        field_name="F",
        spw_name="S",
        scan_intents=["CALIBRATE_BANDPASS#ON_SOURCE"],
        data_group="model",
    )

    reader_mock.assert_called_once_with(
        ["/data/a.ms", "/data/b.ms"],
        field_id=2,
        ddi_id=3,
        field_name="F",
        spw_name="S",
        scan_intents=["CALIBRATE_BANDPASS#ON_SOURCE"],
        data_group="model",
    )
    reader_mock.return_value.read.assert_called_once_with(8)


def test_should_estimate_frequency_chunks_from_each_selection(
    reader_mock, gaintable_mock
):
    _run_stage(["/data/a.ms", "/data/b.ms"], nchannels_per_chunk="auto")

    reader_mock.return_value.read.assert_called_once_with(
        _estimate_nchannels_per_chunk
    )


@patch(f"{MODULE}.get_cluster_spec")
@patch(f"{MODULE}.estimate_channels_per_chunk", return_value=16)
def test_should_estimate_frequency_chunks_on_the_cluster(
    estimate_mock, cluster_mock
):
    assert _estimate_nchannels_per_chunk((10, 21, 64, 4)) == 16

    estimate_mock.assert_called_once_with(
        64, 10 * 21 * 4, cluster_mock.return_value
    )


def test_should_fill_one_upstream_output_per_input(
    reader_mock, gaintable_mock
):
    outputs = _run_stage(["/data/a.ms", "/data/b.ms"])

    nodes = reader_mock.return_value.read.return_value
    assert [output["ms_prefix"] for output in outputs] == ["a", "b"]
    assert [output["input_ms"] for output in outputs] == [
        "/data/a.ms",
        "/data/b.ms",
    ]
    for output, node in zip(outputs, nodes, strict=True):
        assert output["vis"] is node
        # Without the "_<FIELD_ID>" suffix added by xradio
        assert output["field_id"] == "CAL_FIELD"
        assert output["central_beams"] is None
        assert output["beams_factory"] is None
        assert output["calibration_purpose"] == "bandpass"
        assert output["array_centre"] == [7.0, 8.0, 9.0]
    assert [c.args for c in gaintable_mock.call_args_list] == [
        (node, "full", "B") for node in nodes
    ]
    assert outputs[0]["gaintable"] == gaintable_mock.return_value


@pytest.mark.parametrize("data_group", ["base", "corrected", "model"])
def test_should_accept_data_groups_converted_from_msv2(data_group):
    params = load_data_stage.__stage__.metadata.stage_param(
        data_group=data_group
    )

    assert params.data_group == data_group


def test_should_reject_other_data_groups():
    with pytest.raises(
        ValidationError, match="'base', 'corrected' or 'model'"
    ):
        load_data_stage.__stage__.metadata.stage_param(data_group="imaging")


def test_should_record_run_metadata_of_each_input_of_a_field(
    reader_mock, gaintable_mock
):
    outputs = _run_stage(["/data/a.ms", "/data/b.ms"], export_qa_data=True)

    # Both inputs share one run metadata, so the export stage writes all
    # fields
    run_metadata = outputs[0]["run_metadata"]
    assert outputs[1]["run_metadata"] is run_metadata
    assert run_metadata.qa_dir == "/qa"
    assert list(run_metadata.field_metadata) == ["CAL_FIELD"]

    labels = ManifestSchema.METADATA_SUMMARY
    recorded = run_metadata.field_metadata["CAL_FIELD"].get_data_for
    # Paths and times are stored per input prefix
    assert recorded(labels.MS) == {"a": "/data/a.ms", "b": "/data/b.ms"}
    assert recorded(labels.TIMESTAMPS) == {"a": [1.0, 2.0], "b": [3.0, 4.0]}
    assert recorded(labels.INTEGRATION_TIME) == {"a": 10.0, "b": 10.0}
    # Inputs of a field share stations and phase centre
    assert recorded(labels.STATION_CONFIGURATION) == RECORDED_STATIONS
    assert recorded(labels.PHASE_CENTRE) == {"ra": 90.0, "dec": -30.0}


@patch(f"{MODULE}.RunManifest")
def test_should_not_record_run_metadata_if_qa_data_is_not_exported(
    run_manifest_mock, reader_mock, gaintable_mock
):
    outputs = _run_stage(["/data/a.ms", "/data/b.ms"], export_qa_data=False)

    # Without it, the next stages and the export stage skip recording
    run_manifest_mock.assert_not_called()
    assert len(outputs) == 2
    assert all("run_metadata" not in output for output in outputs)
