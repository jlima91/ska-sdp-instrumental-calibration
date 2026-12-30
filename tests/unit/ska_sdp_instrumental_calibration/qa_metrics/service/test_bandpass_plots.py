import pytest
from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.bandpass_plots import (  # noqa: E501
    bandpass_all_stations_plot,
    bandpass_gain_amp_plot,
    bandpass_gain_phase_plot,
    bandpass_leakage_amp_plot,
    bandpass_leakage_phase_plot,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.gaintable_frequency import (  # noqa: E501
    _BANDPASS_PLOTS__,
)

BANDPASS_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.bandpass_plots"
)


@pytest.mark.parametrize(
    "plotter, jones_term, phase",
    [
        (bandpass_gain_phase_plot, _BANDPASS_PLOTS__.GAINS, True),
        (bandpass_gain_amp_plot, _BANDPASS_PLOTS__.GAINS, False),
        (bandpass_leakage_phase_plot, _BANDPASS_PLOTS__.LEAKAGES, True),
        (bandpass_leakage_amp_plot, _BANDPASS_PLOTS__.LEAKAGES, False),
    ],
)
@patch(f"{BANDPASS_PLOTS}.PlotGaintableFrequency")
@patch(f"{BANDPASS_PLOTS}.read_gaintable")
def test_should_draw_each_term_against_frequency_as_inst_draws_it(
    read_gaintable_mock,
    plotter_mock,
    plotter,
    jones_term,
    phase,
    field_metadata,
):
    plotter(field_metadata, "/plots/bandpass.png")

    read_gaintable_mock.assert_called_once_with(
        ["/qa/dir/ms_a-bandpass.h5parm"]
    )
    plotter_mock.assert_called_once_with(refant=3)
    plotter_mock.return_value.plot_bandpass_term.assert_called_once_with(
        read_gaintable_mock.return_value,
        jones_term,
        phase,
        "/plots/bandpass.png",
        figure_title="Bandpass",
    )


@patch(f"{BANDPASS_PLOTS}.PlotGaintableFrequency")
@patch(f"{BANDPASS_PLOTS}.read_gaintable")
def test_should_draw_all_stations_together(
    read_gaintable_mock, plotter_mock, field_metadata
):
    bandpass_all_stations_plot(field_metadata, "/plots/bandpass-all.png")

    plotter = plotter_mock.return_value
    plotter_mock.assert_called_once_with(refant=3)
    plotter._prepare_gaintable.assert_called_once_with(
        read_gaintable_mock.return_value, ["J_XX", "J_YY"]
    )
    plotter._plot_all_stations.assert_called_once_with(
        plotter._prepare_gaintable.return_value, "/plots/bandpass-all.png"
    )


@patch(f"{BANDPASS_PLOTS}.PlotGaintableFrequency")
@patch(f"{BANDPASS_PLOTS}.read_gaintable", Mock())
def test_should_raise_if_bandpass_refant_is_not_recorded(
    plotter_mock, build_field_metadata
):
    field_metadata = build_field_metadata(bandpass_refant=None)

    with pytest.raises(RunMetadataError, match="No reference antenna"):
        bandpass_gain_phase_plot(field_metadata, "/plots/bandpass.png")

    plotter_mock.assert_not_called()
