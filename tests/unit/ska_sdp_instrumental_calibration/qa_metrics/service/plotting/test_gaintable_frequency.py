from mock import MagicMock, call, patch

from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.gaintable_frequency import (  # noqa: E501
    PlotGaintableFrequency,
)

GAINTABLE_FREQUENCY = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.plotting"
    ".gaintable_frequency"
)


@patch(f"{GAINTABLE_FREQUENCY}.plt")
@patch(f"{GAINTABLE_FREQUENCY}.divide_bandpass_by_ref_ant_preserve_phase")
@patch(f"{GAINTABLE_FREQUENCY}.np")
def test_should_save_all_stations_plot_before_gain_plots(
    np_mock, divide_bandpass_mock, plt_mock
):
    gaintable = MagicMock(name="gaintable")
    divide_bandpass_mock.return_value = gaintable
    gaintable.rename.return_value = gaintable
    gaintable.assign_coords.return_value = gaintable
    gaintable.swap_dims.return_value = gaintable
    gaintable.sel.return_value = gaintable
    jones_solutions = MagicMock(name="jones_solutions")
    jones_solutions.data = ["XX", "XY", "YX", "YY"]
    gaintable.__getitem__.return_value = jones_solutions

    phase_facet = MagicMock(name="phase_facet")
    gain_phase = gaintable.CALPARAM_GAIN.copy.return_value
    gain_phase.plot.scatter.return_value = phase_facet
    amp_facet = MagicMock(name="amp_facet")
    gain_amplitude = np_mock.abs.return_value
    gain_amplitude.plot.scatter.return_value = amp_facet
    all_stations_facet = MagicMock(name="all_stations_facet")
    all_stations_amplitude = gain_amplitude.swap_dims.return_value
    all_stations_amplitude.plot.line.return_value = all_stations_facet

    plotter = PlotGaintableFrequency(path_prefix="/plots/bandpass", refant=0)

    paths = plotter.plot(
        gaintable, figure_title="Bandpass", plot_all_stations=True
    )

    assert paths == [
        "/plots/bandpass-all_station_amp_vs_freq.png",
        "/plots/bandpass-gain-phase-freq.png",
        "/plots/bandpass-gain-amp-freq.png",
        "/plots/bandpass-leakage-phase-freq.png",
        "/plots/bandpass-leakage-amp-freq.png",
    ]
    divide_bandpass_mock.assert_called_with(gaintable, 0)
    gaintable.sel.assert_has_calls(
        [
            call(Jones_Solutions=["J_XX", "J_YY"]),
            call(Jones_Solutions=["J_XY", "J_YX"]),
        ],
        any_order=True,
    )
    all_stations_facet.fig.savefig.assert_called_once_with(
        paths[0], bbox_inches="tight"
    )
    assert phase_facet.fig.savefig.call_args_list == [
        call(paths[1], bbox_inches="tight"),
        call(paths[3], bbox_inches="tight"),
    ]
    assert amp_facet.fig.savefig.call_args_list == [
        call(paths[2], bbox_inches="tight"),
        call(paths[4], bbox_inches="tight"),
    ]
