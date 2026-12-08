import os

from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.service import flagging_plots
from ska_sdp_instrumental_calibration.qa_metrics.service.flagging_plots import (  # noqa: E501
    get_flagging_plots,
)

FLAGGING_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.flagging_plots"
)
PLOTS_LOGGER = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.plots.logger"
)


@patch(f"{FLAGGING_PLOTS}.draw_plots")
def test_should_draw_gain_flagging_plots_of_each_ms(
    draw_plots_mock, field_metadata
):
    plots = get_flagging_plots(field_metadata, "/qa/report/ms_a")

    draw_plots_mock.assert_called_once_with(
        field_metadata,
        [
            flagging_plots._gain_flagging_plots,
            flagging_plots._curve_fit_plots,
        ],
        "/qa/report/ms_a",
    )
    assert plots == draw_plots_mock.return_value


@patch(f"{FLAGGING_PLOTS}.plot_flag_gain")
@patch(f"{FLAGGING_PLOTS}.read_gain_fits")
def test_should_draw_weights_from_gain_fits(
    read_gain_fits_mock, plot_flag_gain_mock, field_metadata
):
    plots = flagging_plots._gain_flagging_plots(field_metadata, "/plots")

    read_gain_fits_mock.assert_called_once_with(
        ["/qa/dir/derived/ms_a/gain_fit_flag.zarr"]
    )
    plot_flag_gain_mock.assert_called_once_with(
        read_gain_fits_mock.return_value,
        os.path.join("/plots", "gain_flagging"),
        figure_title="Gain Flagging",
    )
    assert plots == plot_flag_gain_mock.return_value


@patch(f"{FLAGGING_PLOTS}.plot_curve_fit")
@patch(f"{FLAGGING_PLOTS}.read_gain_fits")
def test_should_draw_curve_fits_with_the_config_of_the_fits(
    read_gain_fits_mock, plot_curve_fit_mock, field_metadata
):
    gain_fits = Mock(name="gain_fits")
    gain_fits.attrs = {"soltype": "amp-phase", "normalize_gains": 1}
    read_gain_fits_mock.return_value = gain_fits

    plots = flagging_plots._curve_fit_plots(field_metadata, "/plots")

    plot_curve_fit_mock.assert_called_once_with(
        gain_fits,
        gain_fits,
        "amp-phase",
        os.path.join("/plots", "curve_fit_gain"),
        normalize_gains=True,
        figure_title="Curve fit of Gain Flagging",
    )
    assert plots == plot_curve_fit_mock.return_value


def test_should_leave_out_gain_flagging_plots_that_cannot_be_drawn(
    build_field_metadata,
):
    field_metadata = build_field_metadata(gain_fits=None)

    with patch(PLOTS_LOGGER) as logger_mock:
        plots = get_flagging_plots(field_metadata, "/qa/report/ms_a")

    assert plots == []
    not_drawn = logger_mock.warning.call_args.args[2]
    assert "_gain_flagging_plots of field field_a: No gain fits" in not_drawn
    assert "_curve_fit_plots of field field_a: No gain fits" in not_drawn


@patch(f"{FLAGGING_PLOTS}.plot_curve_fit", return_value=["/curve.png"])
@patch(f"{FLAGGING_PLOTS}.plot_flag_gain", return_value=["/weights.png"])
def test_should_draw_gain_flagging_plots_from_exported_gain_fits(
    plot_flag_gain_mock,
    plot_curve_fit_mock,
    build_field_metadata,
    gain_fits_paths,
):
    field_metadata = build_field_metadata(gain_fits=gain_fits_paths)

    plots = get_flagging_plots(field_metadata, "/qa/report/ms_a")

    assert plots == ["/weights.png", "/curve.png"]
    gain_fits = plot_flag_gain_mock.call_args.args[0]
    assert list(gain_fits.antenna_name.values) == ["station_a", "station_b"]
    assert gain_fits.time.values.tolist() == [10.0, 20.0]
    assert plot_curve_fit_mock.call_args.args[2] == "amp-phase"
