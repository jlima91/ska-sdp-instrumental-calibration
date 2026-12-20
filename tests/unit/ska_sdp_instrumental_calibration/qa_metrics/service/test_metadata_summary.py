import pytest

from ska_sdp_instrumental_calibration.qa_metrics.domain.metadata import (
    ObservationParameters,
)
from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.metadata_summary import (  # noqa: E501
    get_file_information,
    get_integration_time,
    get_observation_parameters,
    get_station_configuration,
    get_timestamps,
)


def test_should_get_observation_parameters_of_one_ms():
    # Timestamps mark the centre of each 10 s integration: the observation
    # spans half an integration before the first and after the last one
    assert get_observation_parameters(
        [[10.0, 20.0, 30.0]], integration_time=10.0, channels=64
    ) == ObservationParameters(
        start_time=5.0,
        observation_length=30.0,
        integration_time=10.0,
        channels=64,
    )


def test_should_span_the_timestamps_of_all_ms_in_any_order():
    parameters = get_observation_parameters(
        [[40.0, 50.0], [10.0, 20.0, 30.0]], integration_time=10.0, channels=64
    )

    assert parameters.start_time == 5.0
    assert parameters.observation_length == 50.0


def test_should_get_integration_time_from_the_first_ms(build_field_metadata):
    # MSs of a field share the integration time: the second is not used
    field_metadata = build_field_metadata(
        integration_time={"ms_a": 10.0, "ms_b": 100.0}
    )

    assert get_integration_time(field_metadata) == 10.0


def test_should_span_one_integration_for_a_single_timestamp():
    parameters = get_observation_parameters(
        [[10.0]], integration_time=10.0, channels=64
    )

    assert parameters.start_time == 5.0
    assert parameters.observation_length == 10.0


def test_should_leave_channels_unset_if_unknown():
    parameters = get_observation_parameters(
        [[10.0, 20.0]], integration_time=10.0, channels=None
    )

    assert parameters.channels is None


def test_should_get_plain_floats():
    # The parameters are rendered and serialised: no numpy scalars
    parameters = get_observation_parameters(
        [[10.0, 20.0]], integration_time=10.0, channels=64
    )

    for value in (
        parameters.start_time,
        parameters.observation_length,
        parameters.integration_time,
    ):
        assert type(value) is float


@pytest.mark.parametrize("recorded_stations", [None, {}])
def test_should_raise_if_no_stations_are_recorded(
    build_field_metadata, recorded_stations
):
    field_metadata = build_field_metadata(stations=recorded_stations)

    with pytest.raises(
        RunMetadataError, match="No stations recorded for field field_a"
    ):
        get_station_configuration(field_metadata)


def test_should_raise_if_no_timestamps_are_recorded(build_field_metadata):
    field_metadata = build_field_metadata(timestamps=None)

    with pytest.raises(
        RunMetadataError, match="No timestamps recorded for field field_a"
    ):
        get_timestamps(field_metadata)


def test_should_raise_if_no_integration_time_is_recorded(
    build_field_metadata,
):
    field_metadata = build_field_metadata(integration_time=None)

    with pytest.raises(
        RunMetadataError,
        match="No integration time recorded for field field_a",
    ):
        get_integration_time(field_metadata)


def test_should_raise_if_no_ms_are_recorded(build_field_metadata):
    field_metadata = build_field_metadata(ms=None)

    with pytest.raises(
        RunMetadataError, match="QA metadata missing for field field_a"
    ):
        get_file_information(field_metadata)
