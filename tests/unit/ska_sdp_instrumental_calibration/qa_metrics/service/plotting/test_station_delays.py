import os

import numpy as np
import xarray as xr

from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.station_delays import (  # noqa: E501
    plot_station_delays,
)


def test_should_save_station_delays_plot(tmp_path):
    delaytable = xr.Dataset(
        {
            "delay": (
                ["time", "antenna_name", "pol"],
                np.arange(6).reshape(1, 3, 2) * 1e-9,
            )
        },
        coords={"antenna_name": ["s0", "s1", "s2"], "pol": ["X", "Y"]},
    )
    station_xyz = np.array([[-2565000.0, 5085000.0, -2861000.0]]) + (
        np.arange(3)[:, None] * 100.0
    )

    path = plot_station_delays(
        delaytable, station_xyz, str(tmp_path / "delay")
    )

    assert path == str(tmp_path / "delay_station_delay.png")
    assert os.path.exists(path)
