import pytest

from ska_sdp_instrumental_calibration.qa_metrics.domain.metadata import (
    StationConfiguration,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.metadata import (
    get_channels,
    get_integration_times,
    get_ms_prefixes,
    get_station_configuration,
    get_timestamps,
)


def test_should_get_station_configuration_of_a_field(field_metadata):
    # As load_data records them: MS station ID keyed by MS station name
    assert get_station_configuration(field_metadata) == StationConfiguration(
        {"station_a": "0", "station_b": "1"}
    )


@pytest.mark.parametrize("recorded_stations", [None, {}])
def test_should_get_no_stations_if_not_recorded(
    build_field_metadata, recorded_stations
):
    field_metadata = build_field_metadata(stations=recorded_stations)

    assert get_station_configuration(field_metadata) is None


def test_should_get_timestamps_of_each_ms(build_field_metadata):
    field_metadata = build_field_metadata(
        timestamps={"a": [10.0, 20.0], "b": [30.0, 40.0]}
    )

    assert get_timestamps(field_metadata) == [
        [10.0, 20.0],
        [30.0, 40.0],
    ]


def test_should_get_no_timestamps_if_not_recorded(build_field_metadata):
    field_metadata = build_field_metadata(timestamps=None)

    assert get_timestamps(field_metadata) is None


def test_should_get_integration_time_of_each_ms(build_field_metadata):
    field_metadata = build_field_metadata(
        integration_time={"a": 10.0, "b": 20.0}
    )

    assert get_integration_times(field_metadata) == [10.0, 20.0]


def test_should_get_ms_prefixes_of_a_field(build_field_metadata):
    field_metadata = build_field_metadata(
        ms={"a": "/data/a.ms", "b": "/data/b.ms"}
    )

    assert get_ms_prefixes(field_metadata) == ["a", "b"]


def test_should_get_no_ms_prefixes_if_not_recorded(build_field_metadata):
    field_metadata = build_field_metadata(ms=None)

    assert get_ms_prefixes(field_metadata) == []


def test_should_get_channels(field_metadata):
    assert get_channels(field_metadata) == 64


def test_should_get_no_channels_if_not_recorded(build_field_metadata):
    # Not an error: the report shows the channels as unknown
    field_metadata = build_field_metadata(channels=None)

    assert get_channels(field_metadata) is None
