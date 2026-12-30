from mock import MagicMock, patch

from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.gaintable_frequency import (  # noqa: E501
    _BANDPASS_PLOTS__,
    PlotGaintableFrequency,
)

GAINTABLE_FREQUENCY = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.plotting"
    ".gaintable_frequency"
)


def _gaintable(divide_bandpass_mock):
    gaintable = MagicMock(name="gaintable")
    divide_bandpass_mock.return_value = gaintable
    gaintable.rename.return_value = gaintable
    gaintable.assign_coords.return_value = gaintable
    gaintable.swap_dims.return_value = gaintable
    gaintable.sel.return_value = gaintable
    jones_solutions = MagicMock(name="jones_solutions")
    jones_solutions.data = ["XX", "XY", "YX", "YY"]
    gaintable.__getitem__.return_value = jones_solutions
    return gaintable


@patch(f"{GAINTABLE_FREQUENCY}.plt")
@patch(f"{GAINTABLE_FREQUENCY}.divide_bandpass_by_ref_ant_preserve_phase")
@patch(f"{GAINTABLE_FREQUENCY}.np")
def test_should_save_phase_of_the_gains(
    np_mock, divide_bandpass_mock, plt_mock
):
    gaintable = _gaintable(divide_bandpass_mock)
    phase_facet = MagicMock(name="phase_facet")
    gain_phase = gaintable.CALPARAM_GAIN.copy.return_value
    gain_phase.plot.scatter.return_value = phase_facet

    PlotGaintableFrequency(refant=0).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.GAINS,
        True,
        "/plots/bandpass-phase.png",
        figure_title="Bandpass",
    )

    divide_bandpass_mock.assert_called_once_with(gaintable, 0)
    gaintable.sel.assert_called_once_with(Jones_Solutions=["J_XX", "J_YY"])
    phase_facet.fig.suptitle.assert_called_once_with(
        "Bandpass Gain Solutions (Phase)", fontsize="x-large", y=1.02
    )
    phase_facet.fig.savefig.assert_called_once_with(
        "/plots/bandpass-phase.png", bbox_inches="tight"
    )
    plt_mock.close.assert_called_once_with()


@patch(f"{GAINTABLE_FREQUENCY}.plt")
@patch(f"{GAINTABLE_FREQUENCY}.divide_bandpass_by_ref_ant_preserve_phase")
@patch(f"{GAINTABLE_FREQUENCY}.np")
def test_should_save_amplitude_of_the_leakages(
    np_mock, divide_bandpass_mock, plt_mock
):
    gaintable = _gaintable(divide_bandpass_mock)
    amp_facet = MagicMock(name="amp_facet")
    np_mock.abs.return_value.plot.scatter.return_value = amp_facet

    PlotGaintableFrequency(refant=0).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.LEAKAGES,
        False,
        "/plots/bandpass-amp.png",
        figure_title="Bandpass",
    )

    gaintable.sel.assert_called_once_with(Jones_Solutions=["J_XY", "J_YX"])
    amp_facet.fig.suptitle.assert_called_once_with(
        "Bandpass Leakage Solutions (Amplitude)",
        fontsize="x-large",
        y=1.02,
    )
    amp_facet.fig.savefig.assert_called_once_with(
        "/plots/bandpass-amp.png", bbox_inches="tight"
    )
    plt_mock.close.assert_called_once_with()


@patch(f"{GAINTABLE_FREQUENCY}.plt")
@patch(f"{GAINTABLE_FREQUENCY}.np")
def test_should_save_all_stations_plot_of_the_gains(np_mock, plt_mock):
    all_stations_facet = MagicMock(name="all_stations_facet")
    all_stations_amplitude = np_mock.abs.return_value.swap_dims.return_value
    all_stations_amplitude.plot.line.return_value = all_stations_facet

    PlotGaintableFrequency(refant=0)._plot_all_stations(
        MagicMock(name="gaintable"),
        "/plots/bandpass-all_station_amp_vs_freq.png",
    )

    all_stations_facet.fig.savefig.assert_called_once_with(
        "/plots/bandpass-all_station_amp_vs_freq.png", bbox_inches="tight"
    )
    plt_mock.close.assert_called_once_with(all_stations_facet.fig)
