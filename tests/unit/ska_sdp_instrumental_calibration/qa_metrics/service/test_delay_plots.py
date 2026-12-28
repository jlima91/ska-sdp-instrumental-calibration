import numpy as np
import pytest
from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.delay_plots import (
    delay_gain_amp_plot,
    delay_gain_phase_plot,
    delay_leakage_amp_plot,
    delay_leakage_phase_plot,
    station_delays_plot,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.gaintable_frequency import (  # noqa: E501
    _BANDPASS_PLOTS__,
)

DELAY_PLOTS = "ska_sdp_instrumental_calibration.qa_metrics.service.delay_plots"


@pytest.mark.parametrize(
    "plotter, jones_term, phase",
    [
        (delay_gain_phase_plot, _BANDPASS_PLOTS__.GAINS, True),
        (delay_gain_amp_plot, _BANDPASS_PLOTS__.GAINS, False),
        (delay_leakage_phase_plot, _BANDPASS_PLOTS__.LEAKAGES, True),
        (delay_leakage_amp_plot, _BANDPASS_PLOTS__.LEAKAGES, False),
    ],
)
@patch(f"{DELAY_PLOTS}.PlotGaintableFrequency")
@patch(f"{DELAY_PLOTS}.read_gaintable")
def test_should_draw_each_delay_term_against_frequency(
    read_gaintable_mock,
    plotter_mock,
    plotter,
    jones_term,
    phase,
    field_metadata,
):
    plotter(field_metadata, "/plots/delay.png")

    read_gaintable_mock.assert_called_once_with(["/qa/dir/ms_a-delay.h5parm"])
    plotter_mock.assert_called_once_with(refant=3)
    plotter_mock.return_value.plot_bandpass_term.assert_called_once_with(
        read_gaintable_mock.return_value,
        jones_term,
        phase,
        "/plots/delay.png",
        figure_title="Delay",
    )


@patch(f"{DELAY_PLOTS}.PlotGaintableFrequency")
@patch(f"{DELAY_PLOTS}.read_gaintable", Mock())
def test_should_raise_if_delay_refant_is_not_recorded(
    plotter_mock, build_field_metadata
):
    field_metadata = build_field_metadata(delay_refant=None)

    with pytest.raises(RunMetadataError, match="No reference antenna"):
        delay_gain_phase_plot(field_metadata, "/plots/delay.png")

    plotter_mock.assert_not_called()


@patch(f"{DELAY_PLOTS}.plot_station_delays")
@patch(f"{DELAY_PLOTS}.read_delaytable")
def test_should_draw_station_delays_at_station_positions(
    read_delaytable_mock, plot_mock, field_metadata, delaytable
):
    read_delaytable_mock.return_value = delaytable.isel(antenna_name=[1, 0])

    station_delays_plot(field_metadata, "/plots/delay_station_delay.png")

    read_delaytable_mock.assert_called_once_with(
        ["/qa/dir/ms_a-delaytable.h5parm"]
    )
    plotted_delaytable, station_xyz, path = plot_mock.call_args.args
    assert plotted_delaytable is read_delaytable_mock.return_value
    np.testing.assert_array_equal(
        station_xyz, [[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]
    )
    assert path == "/plots/delay_station_delay.png"


@patch(f"{DELAY_PLOTS}.read_delaytable")
def test_should_raise_if_a_station_has_no_position(
    read_delaytable_mock, field_metadata, delaytable
):
    read_delaytable_mock.return_value = delaytable.assign_coords(
        antenna_name=["station_a", "station_c"]
    )

    with pytest.raises(RunMetadataError, match="station_c"):
        station_delays_plot(field_metadata, "/plots/delay_station_delay.png")
