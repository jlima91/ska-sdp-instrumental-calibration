import os

import numpy as np
import xarray as xr

from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.gaintable_frequency import (  # noqa: E501
    PlotGaintableFrequency,
)


def _gaintable(nstations=2):
    shape = (1, nstations, 4, 4)
    return xr.Dataset(
        {
            "CALPARAM_GAIN": (
                ["time", "antenna_name", "frequency", "polarization"],
                np.arange(1, np.prod(shape) + 1).reshape(shape) * (1 + 1j),
            )
        },
        coords={
            "time": [10.0],
            "antenna_name": [f"s{index:02d}" for index in range(nstations)],
            "frequency": np.linspace(1e8, 2e8, 4),
            "polarization": ["XX", "XY", "YX", "YY"],
        },
    )


def test_should_save_all_stations_plot_before_gain_plots(tmp_path):
    plotter = PlotGaintableFrequency(
        path_prefix=str(tmp_path / "bandpass"), refant=0
    )

    paths = plotter.plot(
        _gaintable(), figure_title="Bandpass", plot_all_stations=True
    )

    assert [os.path.basename(path) for path in paths] == [
        "bandpass-all_station_amp_vs_freq.png",
        "bandpass-gain-phase-freq.png",
        "bandpass-gain-amp-freq.png",
        "bandpass-leakage-phase-freq.png",
        "bandpass-leakage-amp-freq.png",
    ]
    assert all(os.path.exists(path) for path in paths)
