import pytest
from mock import MagicMock, patch
from pydantic import ValidationError

from ska_sdp_instrumental_calibration.scheduler import UpstreamOutput
from ska_sdp_instrumental_calibration.stages.load_data import (
    Tags,
    _estimate_nchannels_per_chunk,
    load_data_stage,
)

MODULE = "ska_sdp_instrumental_calibration.stages.load_data"


def _run_stage(inputs, **overrides):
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
    return load_data_stage(UpstreamOutput(), inputs, *config.values())


def _node(field_name):
    return MagicMock(name=f"node {field_name}", field_name=field_name)


@pytest.fixture
def reader_mock():
    """MSReader of two inputs, a and b, both of field CAL_FIELD_0."""
    with patch(f"{MODULE}.MSReader") as reader_class:
        reader = reader_class.return_value
        reader.inputs = [MagicMock(prefix="a"), MagicMock(prefix="b")]
        reader.read.return_value = [_node("CAL_FIELD_0"), _node("CAL_FIELD_0")]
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
    for output, node in zip(outputs, nodes, strict=True):
        assert output["vis"] is node
        # Without the "_<FIELD_ID>" suffix added by xradio
        assert output["field_id"] == "CAL_FIELD"
        assert output["central_beams"] is None
        assert output["beams_factory"] is None
        assert output["calibration_purpose"] == "bandpass"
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
