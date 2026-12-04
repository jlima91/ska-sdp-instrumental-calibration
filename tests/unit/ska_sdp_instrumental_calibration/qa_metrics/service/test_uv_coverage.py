import numpy as np

from ska_sdp_instrumental_calibration.qa_metrics.service.uv_coverage import (
    MAX_TIMESTAMPS,
    get_uv_coverage,
)

TIMESTAMPS = 5.0e9 + np.arange(0.0, 3600.0, 600.0)


def test_should_trace_a_circle_of_baseline_length_from_the_pole():
    station_xyz = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])

    uv_coverage = get_uv_coverage(station_xyz, TIMESTAMPS, ra=0.0, dec=90.0)

    np.testing.assert_allclose(np.hypot(uv_coverage.u, uv_coverage.v), 100.0)


def test_should_use_at_most_max_timestamps_for_each_baseline():
    station_xyz = np.array(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]]
    )
    timestamps = 5.0e9 + np.arange(250.0)

    uv_coverage = get_uv_coverage(station_xyz, timestamps, ra=0.0, dec=-30.0)

    assert uv_coverage.u.shape[1] == 3
    assert uv_coverage.u.shape[0] <= MAX_TIMESTAMPS
