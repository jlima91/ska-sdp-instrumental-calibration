from ska_sdp_instrumental_calibration.qa_metrics.domain.flagging_statistics import (  # noqa: E501
    FlaggingStatistics,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.flagging_statistics import (  # noqa: E501
    get_flagged_from_gaintable,
)


def test_should_get_flagged_percentage_after_from_parallel_hand_weights(
    gaintable,
):
    # 2 times, 2 stations, 2 channels: 8 parallel hand gains per station
    # station_a: 1 of its 8 parallel hand gains is flagged (XX, t0, c0)
    gaintable.CALPARAM_WEIGHT.data[0, 0, 0, 0] = 0
    # Cross hands (XY, YX) are not counted
    gaintable.CALPARAM_WEIGHT.data[:, 1, :, 1:3] = 0
    flagged_before = {"station_a": 0.0, "station_b": 10.0}

    statistics = get_flagged_from_gaintable(gaintable, flagged_before)

    assert statistics == FlaggingStatistics(
        flagged_before=5.0,
        flagged_after=6.25,
        stats_per_station={
            "station_a": {
                "flagged_before": 0.0,
                "flagged_after": 12.5,
                "flagged_additional": 12.5,
            },
            "station_b": {
                "flagged_before": 10.0,
                "flagged_after": 0.0,
                "flagged_additional": -10.0,
            },
        },
    )
