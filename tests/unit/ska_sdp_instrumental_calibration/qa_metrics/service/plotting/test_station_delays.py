import numpy as np
from mock import MagicMock, patch

from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.station_delays import (  # noqa: E501
    plot_station_delays,
)

STATION_DELAYS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.plotting"
    ".station_delays"
)


@patch(f"{STATION_DELAYS}.plt")
def test_should_save_station_delays_plot(plt_mock, delaytable):
    delay_axes = [[MagicMock(), MagicMock()], [MagicMock(), MagicMock()]]
    plt_mock.subplots.side_effect = [
        (MagicMock(), MagicMock()),
        (MagicMock(), delay_axes),
    ]
    station_xyz = np.array([[-2565000.0, 5085000.0, -2861000.0]]) + (
        np.arange(2)[:, None] * 100.0
    )

    plot_station_delays(
        delaytable.isel(time=[0]),
        station_xyz,
        "/plots/delay_station_delay.png",
    )

    np.testing.assert_allclose(
        delay_axes[0][0].scatter.call_args.kwargs["c"], [10.0, 20.0]
    )
    np.testing.assert_allclose(
        delay_axes[0][1].scatter.call_args.kwargs["c"], [30.0, 60.0]
    )
    plt_mock.savefig.assert_called_once_with("/plots/delay_station_delay.png")
    plt_mock.close.assert_called_once_with()
