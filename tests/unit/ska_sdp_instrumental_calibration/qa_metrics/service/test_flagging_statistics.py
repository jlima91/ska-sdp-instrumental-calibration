from ska_sdp_instrumental_calibration.qa_metrics.domain.flagging_statistics import (  # noqa: E501
    FlaggingStatistics,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.flagging_statistics import (  # noqa: E501
    get_flagged_from_gaintable,
)


def test_should_compare_flagged_percentage_of_initial_and_final_gaintable(
    gaintable,
):
    # 2 times, 2 stations, 2 channels: 8 parallel hand gains per station
    initial_gaintable = gaintable.copy(deep=True)
    # Before calibration, station_b: 2 of its 8 parallel hand gains
    # cannot be solved (XX and YY, t0, c0)
    initial_gaintable.CALPARAM_WEIGHT.data[0, 1, 0, [0, 3]] = 0
    # After calibration, station_a: 1 of its 8 parallel hand gains is
    # flagged (XX, t0, c0); station_b keeps its 2 and gets 2 more
    gaintable.CALPARAM_WEIGHT.data[0, 0, 0, 0] = 0
    gaintable.CALPARAM_WEIGHT.data[:, 1, 0, [0, 3]] = 0
    # Cross hands (XY, YX) are not counted
    gaintable.CALPARAM_WEIGHT.data[:, 1, :, 1:3] = 0
    initial_gaintable.CALPARAM_WEIGHT.data[:, 0, :, 1:3] = 0

    statistics = get_flagged_from_gaintable(initial_gaintable, gaintable)

    assert statistics == FlaggingStatistics(
        flagged_before=12.5,
        flagged_after=31.25,
        stats_per_station={
            "station_a": {
                "flagged_before": 0.0,
                "flagged_after": 12.5,
                "flagged_additional": 12.5,
            },
            "station_b": {
                "flagged_before": 25.0,
                "flagged_after": 50.0,
                "flagged_additional": 25.0,
            },
        },
    )
