import pytest

from ska_sdp_instrumental_calibration.qa_metrics.domain.metadata import (
    StationConfiguration,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.metadata import (
    get_channels,
    get_ms_prefixes,
    get_station_configuration,
    get_timestamps,
)


def test_should_get_station_configuration_of_a_field():
    # As load_data records them: MS station ID keyed by MS station name
    stations = {
        "station_a": {"name": "0", "position": [1.0, 2.0, 3.0]},
        "station_b": {"name": "1", "position": [4.0, 5.0, 6.0]},
    }
    field_metadata = FieldMetadata(
        "field_a",
        "/qa/dir",
        sections={"metadata_summary": {"stations": stations}},
    )

    assert get_station_configuration(field_metadata) == StationConfiguration(
        {"station_a": "0", "station_b": "1"}
    )


@pytest.mark.parametrize(
    "sections",
    [{}, {"metadata_summary": {}}, {"metadata_summary": {"stations": {}}}],
)
def test_should_get_no_stations_if_not_recorded(sections):
    field_metadata = FieldMetadata("field_a", "/qa/dir", sections=sections)

    assert get_station_configuration(field_metadata) is None


def _metadata_summary(metadata_summary):
    return FieldMetadata(
        "field_a", "/qa/dir", sections={"metadata_summary": metadata_summary}
    )


def test_should_get_timestamps_of_each_ms():
    timestamps = {"a": [10.0, 20.0], "b": [30.0, 40.0]}

    assert get_timestamps(_metadata_summary({"timestamps": timestamps})) == [
        [10.0, 20.0],
        [30.0, 40.0],
    ]


@pytest.mark.parametrize("metadata_summary", [{}, {"timestamps": {}}])
def test_should_get_no_timestamps_if_not_recorded(metadata_summary):
    assert get_timestamps(_metadata_summary(metadata_summary)) is None


def test_should_get_ms_prefixes_of_a_field():
    ms = {"a": "/data/a.ms", "b": "/data/b.ms"}

    assert get_ms_prefixes(_metadata_summary({"MS": ms})) == ["a", "b"]


def test_should_get_no_ms_prefixes_if_not_recorded():
    assert get_ms_prefixes(_metadata_summary({})) == []


def test_should_get_channels():
    assert get_channels(_metadata_summary({"channels": 64})) == 64


def test_should_get_no_channels_if_not_recorded():
    # Not an error: the report shows the channels as unknown
    assert get_channels(_metadata_summary({})) is None
