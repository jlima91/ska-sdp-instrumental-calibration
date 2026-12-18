from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.service.flagging_plots import (  # noqa: E501
    curve_fit_plot,
    gain_flagging_plot,
)

FLAGGING_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.flagging_plots"
)


@patch(f"{FLAGGING_PLOTS}.plot_flag_gain")
@patch(f"{FLAGGING_PLOTS}.read_gain_fits")
def test_should_draw_weights_from_gain_fits(
    read_gain_fits_mock, plot_flag_gain_mock, field_metadata
):
    gain_flagging_plot(field_metadata, "/plots/gain_flagging.png")

    read_gain_fits_mock.assert_called_once_with(
        ["/qa/dir/derived/ms_a/gain_fit_flag.zarr"]
    )
    plot_flag_gain_mock.assert_called_once_with(
        read_gain_fits_mock.return_value,
        "/plots/gain_flagging.png",
        figure_title="Gain Flagging",
    )


@patch(f"{FLAGGING_PLOTS}.plot_curve_fit")
@patch(f"{FLAGGING_PLOTS}.read_gain_fits")
def test_should_draw_curve_fits_with_the_config_of_the_fits(
    read_gain_fits_mock, plot_curve_fit_mock, field_metadata
):
    gain_fits = Mock(name="gain_fits")
    gain_fits.attrs = {"soltype": "amp-phase", "normalize_gains": 1}
    read_gain_fits_mock.return_value = gain_fits

    curve_fit_plot(field_metadata, "/plots/curve_fit_gain.png")

    plot_curve_fit_mock.assert_called_once_with(
        gain_fits,
        gain_fits,
        "amp-phase",
        "/plots/curve_fit_gain.png",
        normalize_gains=True,
        figure_title="Curve fit of Gain Flagging",
    )


@patch(f"{FLAGGING_PLOTS}.plot_curve_fit")
@patch(f"{FLAGGING_PLOTS}.plot_flag_gain")
def test_should_draw_gain_flagging_plots_from_exported_gain_fits(
    plot_flag_gain_mock,
    plot_curve_fit_mock,
    build_field_metadata,
    gain_fits_paths,
):
    field_metadata = build_field_metadata(gain_fits=gain_fits_paths)

    gain_flagging_plot(field_metadata, "/weights.png")
    curve_fit_plot(field_metadata, "/curve.png")

    gain_fits = plot_flag_gain_mock.call_args.args[0]
    assert list(gain_fits.antenna_name.values) == ["station_a", "station_b"]
    assert gain_fits.time.values.tolist() == [10.0, 20.0]
    assert plot_curve_fit_mock.call_args.args[2] == "amp-phase"
