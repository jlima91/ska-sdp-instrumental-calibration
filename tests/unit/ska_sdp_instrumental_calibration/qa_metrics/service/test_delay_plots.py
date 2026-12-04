import os

import numpy as np
import pytest
import xarray as xr
from mock import patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.service import delay_plots
from ska_sdp_instrumental_calibration.qa_metrics.service.delay_plots import (
    get_delay_plots,
)

DELAY_PLOTS = "ska_sdp_instrumental_calibration.qa_metrics.service.delay_plots"
FIELD_METADATA = FieldMetadata(
    "field_a",
    "/qa/dir",
    sections={
        "delay": {
            "gaintable": {"ms_a": "/qa/dir/a.h5parm"},
            "delaytable": {"ms_a": "/qa/dir/a-delay.h5parm"},
            "refant": 3,
        },
        "metadata_summary": {
            "stations": {
                "s1": {"name": "1", "position": [1.0, 2.0, 3.0]},
                "s0": {"name": "0", "position": [4.0, 5.0, 6.0]},
            }
        },
    },
)


def _delaytable(station_names):
    return xr.Dataset(coords={"antenna_name": station_names})


@patch(f"{DELAY_PLOTS}.draw_plots")
def test_should_draw_station_delays_before_delay_gains(draw_plots_mock):
    plots = get_delay_plots(FIELD_METADATA, "/qa/report/ms_a")

    draw_plots_mock.assert_called_once_with(
        FIELD_METADATA,
        [delay_plots._station_delays_plot, delay_plots._delay_gain_plots],
        "/qa/report/ms_a",
    )
    assert plots == draw_plots_mock.return_value


@patch(f"{DELAY_PLOTS}.PlotGaintableFrequency")
@patch(f"{DELAY_PLOTS}.read_gaintable")
def test_should_draw_delay_gains_against_frequency(
    read_gaintable_mock, plotter_mock
):
    plots = delay_plots._delay_gain_plots(FIELD_METADATA, "/plots")

    read_gaintable_mock.assert_called_once_with(["/qa/dir/a.h5parm"])
    plotter_mock.assert_called_once_with(
        path_prefix=os.path.join("/plots", "delay"), refant=3
    )
    plotter_mock.return_value.plot.assert_called_once_with(
        read_gaintable_mock.return_value, figure_title="Delay"
    )
    assert plots == plotter_mock.return_value.plot.return_value


@patch(
    f"{DELAY_PLOTS}.plot_station_delays",
    return_value="/plots/delay_station_delay.png",
)
@patch(f"{DELAY_PLOTS}.read_delaytable")
def test_should_draw_station_delays_at_station_positions(
    read_delaytable_mock, plot_mock
):
    read_delaytable_mock.return_value = _delaytable(["s0", "s1"])

    plots = delay_plots._station_delays_plot(FIELD_METADATA, "/plots")

    read_delaytable_mock.assert_called_once_with(["/qa/dir/a-delay.h5parm"])
    delaytable, station_xyz, path_prefix = plot_mock.call_args.args
    assert delaytable is read_delaytable_mock.return_value
    np.testing.assert_array_equal(
        station_xyz, [[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]
    )
    assert path_prefix == os.path.join("/plots", "delay")
    assert plots == ["/plots/delay_station_delay.png"]


@patch(f"{DELAY_PLOTS}.read_delaytable")
def test_should_raise_if_a_station_has_no_position(read_delaytable_mock):
    read_delaytable_mock.return_value = _delaytable(["s0", "s2"])

    with pytest.raises(RunMetadataError, match="s2"):
        delay_plots._station_delays_plot(FIELD_METADATA, "/plots")
