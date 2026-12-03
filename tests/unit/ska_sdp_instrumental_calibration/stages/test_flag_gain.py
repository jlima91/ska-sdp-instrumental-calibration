import pytest
from mock import Mock, call, patch

from ska_sdp_instrumental_calibration.qa_metrics.repository.manifest_schema import (  # noqa: E501
    ManifestSchema,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.run_manifest import (  # noqa: E501
    RunManifest,
)
from ska_sdp_instrumental_calibration.scheduler import UpstreamOutput
from ska_sdp_instrumental_calibration.stages.flag_gain import (
    PlotFlagGainConfig,
    flag_gain_stage,
)


@pytest.fixture
def plot_config():
    return PlotFlagGainConfig(curve_fit_plot=True, gain_flag_plot=True)


def test_should_have_the_expected_default_configuration():
    expected_config = {
        "flag_gain": {
            "soltype": "amplitude",
            "order": 3,
            "apply_flag": True,
            "skip_cross_pol": True,
            "max_ncycles": 5,
            "n_sigma": 12.0,
            "n_sigma_rolling": 0.0,
            "window_size": 11,
            "normalize_gains": False,
            "plot_config": {"curve_fit_plot": False, "gain_flag_plot": False},
        },
    }

    assert flag_gain_stage.__stage__.config == expected_config


def test_flag_gain_stage_is_optional():
    assert not flag_gain_stage.__stage__.is_enabled


@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain.log_flaging_statistics"
)
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.plot_flag_gain")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.plot_curve_fit")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.flag_on_gains")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.get_gaintables_path")
def test_should_perform_flagging_on_gains(
    get_gaintables_path_mock,
    flag_on_gains_mock,
    plot_curve_mock,
    plot_flag_mock,
    log_flag_stat_mock,
    plot_config,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    initialtable = Mock(name="initial_gaintable")
    upstream_output["gaintable"] = initialtable
    soltype = "amplitude"
    order = 3
    n_sigma = 5.0
    max_ncycles = 1
    n_sigma_rolling = 0.0
    window_size = 3
    normalize_gains = False
    apply_flag = True
    skip_cross_pol = False
    export_qa_data = False
    plot_config.curve_fit_plot = False
    plot_config.gain_flag_plot = False

    gaintable_mock = Mock(name="gaintable")
    amp_fit_mock = Mock(name="Amp fit")
    phase_fit_mock = Mock(name="Phase fit")
    real_fit_mock = Mock(name="Real fit")
    imag_fit_mock = Mock(name="Imag fit")
    fits = {
        "amp_fit": amp_fit_mock,
        "phase_fit": phase_fit_mock,
        "real_fit": real_fit_mock,
        "imag_fit": imag_fit_mock,
    }

    flag_on_gains_mock.return_value = (
        gaintable_mock,
        fits,
    )

    actual = flag_gain_stage(
        upstream_output,
        "/output/path",
        plot_config=plot_config,
        soltype=soltype,
        order=order,
        skip_cross_pol=skip_cross_pol,
        export_qa_data=export_qa_data,
        max_ncycles=max_ncycles,
        n_sigma=n_sigma,
        n_sigma_rolling=n_sigma_rolling,
        window_size=window_size,
        normalize_gains=normalize_gains,
        apply_flag=apply_flag,
    )

    flag_on_gains_mock.assert_called_once_with(
        initialtable,
        soltype,
        order,
        max_ncycles,
        n_sigma,
        n_sigma_rolling,
        window_size,
        normalize_gains,
        skip_cross_pol,
        apply_flag,
    )

    assert actual.gaintable == gaintable_mock


@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain.delayed",
    side_effect=lambda x: x,
)
@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain.log_flaging_statistics"
)
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.get_derived_path")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.get_gaintables_path")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.plot_flag_gain")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.plot_curve_fit")
@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain"
    ".export_gain_fits_to_zarr"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain"
    ".export_gaintable_to_h5parm"
)
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.flag_on_gains")
def test_should_export_gaintable_with_proper_suffix(
    flag_on_gains_mock,
    export_gaintable_mock,
    export_fits_mock,
    plot_curve_mock,
    plot_flag_mock,
    get_gaintables_path_mock,
    get_derived_path_mock,
    log_flagging_stat_mock,
    delayed_mock,
    plot_config,
):
    get_gaintables_path_mock.side_effect = [
        "/output/path/gaintables/gain_flag.gaintable.h5parm",
        "/output/path/gaintables/gain_flag_1.gaintable.h5parm",
    ]
    get_derived_path_mock.side_effect = [
        "/output/path/derived/gain_fit_flag.zarr",
        "/output/path/derived/gain_fit_flag_1.zarr",
    ]

    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["field_id"] = "field-a"
    upstream_output["run_metadata"] = RunManifest("/output/path")
    initialtable = Mock(name="initial_gaintable")
    upstream_output["gaintable"] = initialtable
    soltype = "amplitude"
    order = 3
    n_sigma = 5.0
    max_ncycles = 1
    n_sigma_rolling = 0.0
    window_size = 3
    normalize_gains = False
    apply_flag = True
    skip_cross_pol = False
    export_qa_data = True
    plot_config.curve_fit_plot = False
    plot_config.gain_flag_plot = False

    gaintable_mock = Mock(name="gaintable")
    amp_fit_mock = Mock(name="Amp fit")
    phase_fit_mock = Mock(name="Phase fit")
    real_fit_mock = Mock(name="Real fit")
    imag_fit_mock = Mock(name="Imag fit")
    fits = {
        "amp_fit": amp_fit_mock,
        "phase_fit": phase_fit_mock,
        "real_fit": real_fit_mock,
        "imag_fit": imag_fit_mock,
    }

    flag_on_gains_mock.return_value = (
        gaintable_mock,
        fits,
    )

    flag_gain_stage(
        upstream_output,
        "/output/path",
        plot_config=plot_config,
        soltype=soltype,
        order=order,
        skip_cross_pol=skip_cross_pol,
        export_qa_data=export_qa_data,
        max_ncycles=max_ncycles,
        n_sigma=n_sigma,
        n_sigma_rolling=n_sigma_rolling,
        window_size=window_size,
        normalize_gains=normalize_gains,
        apply_flag=apply_flag,
    )

    flag_gain_stage(
        upstream_output,
        "/output/path",
        plot_config=plot_config,
        soltype=soltype,
        order=order,
        skip_cross_pol=skip_cross_pol,
        export_qa_data=export_qa_data,
        max_ncycles=max_ncycles,
        n_sigma=n_sigma,
        n_sigma_rolling=n_sigma_rolling,
        window_size=window_size,
        normalize_gains=normalize_gains,
        apply_flag=apply_flag,
    )

    get_gaintables_path_mock.assert_has_calls(
        [
            call("/output/path", "ms_prefix/gain_flag.gaintable.h5parm"),
            call("/output/path", "ms_prefix/gain_flag_1.gaintable.h5parm"),
        ]
    )
    get_derived_path_mock.assert_has_calls(
        [
            call("/output/path", "ms_prefix/gain_fit_flag.zarr"),
            call("/output/path", "ms_prefix/gain_fit_flag_1.zarr"),
        ]
    )
    export_gaintable_mock.assert_has_calls(
        [
            call(
                gaintable_mock,
                "/output/path/gaintables/gain_flag.gaintable.h5parm",
            ),
            call(
                gaintable_mock,
                "/output/path/gaintables/gain_flag_1.gaintable.h5parm",
            ),
        ]
    )

    # The stage ran twice on one MS: only its last write is kept
    field_metadata = upstream_output.run_metadata.field_metadata["field-a"]
    assert field_metadata.get_data_for(ManifestSchema.FLAGGING.GAIN_FITS) == {
        "ms_prefix": "/output/path/derived/gain_fit_flag_1.zarr"
    }
    assert field_metadata.get_data_for(ManifestSchema.FLAGGING.GAINTABLE) == {
        "ms_prefix": "/output/path/gaintables/gain_flag_1.gaintable.h5parm"
    }

    expected_fits_attrs = {"soltype": soltype, "normalize_gains": 0}

    export_fits_mock.assert_has_calls(
        [
            call(
                fits,
                gaintable_mock,
                "/output/path/derived/gain_fit_flag.zarr",
                attrs=expected_fits_attrs,
            ),
            call(
                fits,
                gaintable_mock,
                "/output/path/derived/gain_fit_flag_1.zarr",
                attrs=expected_fits_attrs,
            ),
        ]
    )

    delayed_mock.assert_has_calls(
        [
            call(export_gaintable_mock),
            call(export_fits_mock),
            call(export_gaintable_mock),
            call(export_fits_mock),
        ]
    )


@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain.delayed",
    side_effect=lambda x: x,
)
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.get_plots_path")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.plot_flag_gain")
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.plot_curve_fit")
@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain.log_flaging_statistics"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.flag_gain"
    ".export_gaintable_to_h5parm"
)
@patch("ska_sdp_instrumental_calibration.stages.flag_gain.flag_on_gains")
def test_should_plot_flag_on_gain(
    flag_on_gains_mock,
    export_gaintable_mock,
    log_statistic_mock,
    plot_curve_mock,
    plot_flag_mock,
    get_plots_path_mock,
    delayed_mock,
    plot_config,
):
    get_plots_path_mock.side_effect = [
        "/output/path/plots/gain_flagging",
        "/output/path/plots/curve_fit_gain",
    ]
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    initialtable = Mock(name="initial_gaintable")
    upstream_output["gaintable"] = initialtable
    soltype = "amplitude"
    order = 3
    n_sigma = 5.0
    max_ncycles = 1
    n_sigma_rolling = 0.0
    window_size = 3
    normalize_gains = False
    apply_flag = True
    skip_cross_pol = False
    export_qa_data = False

    gaintable_mock = Mock(name="gaintable")
    amp_fit_mock = Mock(name="Amp fit")
    phase_fit_mock = Mock(name="Phase fit")
    real_fit_mock = Mock(name="Real fit")
    imag_fit_mock = Mock(name="Imag fit")
    fits = {
        "amp_fit": amp_fit_mock,
        "phase_fit": phase_fit_mock,
        "real_fit": real_fit_mock,
        "imag_fit": imag_fit_mock,
    }

    flag_on_gains_mock.return_value = (
        gaintable_mock,
        fits,
    )
    flag_gain_stage(
        upstream_output,
        "/output/path",
        plot_config=plot_config,
        soltype=soltype,
        order=order,
        skip_cross_pol=skip_cross_pol,
        export_qa_data=export_qa_data,
        max_ncycles=max_ncycles,
        n_sigma=n_sigma,
        n_sigma_rolling=n_sigma_rolling,
        window_size=window_size,
        normalize_gains=normalize_gains,
        apply_flag=apply_flag,
    )

    get_plots_path_mock.assert_has_calls(
        [
            call("/output/path", "ms_prefix/gain_flagging"),
            call("/output/path", "ms_prefix/curve_fit_gain"),
        ]
    )

    plot_flag_mock.assert_called_once_with(
        gaintable_mock,
        "/output/path/plots/gain_flagging",
        figure_title="Gain Flagging",
    )

    plot_curve_mock.assert_called_once_with(
        gaintable_mock,
        fits,
        soltype,
        "/output/path/plots/curve_fit_gain",
        normalize_gains,
        figure_title="Curve fit of Gain Flagging",
    )
