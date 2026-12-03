from unittest.mock import ANY, MagicMock, Mock, call, patch

import numpy as np
import pytest

from ska_sdp_instrumental_calibration.plot.plot import (
    _jones_relative_to_refant,
    plot_bandpass_stages,
    plot_curve_fit,
)
from ska_sdp_instrumental_calibration.scheduler import DeferredTask


@pytest.fixture
def gaintable_mock():
    gain_isel_mock = Mock(name="gain_isel_mock")

    gain_mock = Mock(name="gain_mock")
    gain_mock.isel.return_value = gain_isel_mock

    gaintable_mock = Mock(name="gaintable_mock")
    gaintable_mock.CALPARAM_GAIN = gain_mock
    gaintable_mock.rename.return_value = gaintable_mock
    gaintable_mock.assign_coords.return_value = gaintable_mock

    gaintable_mock.pol.data = ["XX", "YY", "XY", "YX"]
    gaintable_mock.pol.values = ["J_XX", "J_YY", "J_XY", "J_YX"]

    stations_mock = Mock(name="stations_mock")
    stations_mock.values = np.array(["A1"])
    stations_mock.id = np.array([0])
    stations_mock.size = 1

    gaintable_mock.antenna_name = stations_mock

    frequency_mock = MagicMock(name="frequency_mock")
    frequency_mock.__len__.return_value = 4
    frequency_mhz_mock = MagicMock(name="frequency_mhz_mock")
    frequency_mhz_mock.__len__.return_value = 4
    frequency_mock.__truediv__.return_value = frequency_mhz_mock
    gaintable_mock.frequency = frequency_mock

    return gaintable_mock


def make_fit(name):
    slice_mock = Mock(name=f"{name}_slice")

    isel_mock = MagicMock(name=f"{name}_isel")
    isel_mock.__getitem__.return_value = slice_mock

    rename_mock = Mock(name=f"{name}_rename")
    rename_mock.isel.return_value = isel_mock

    fit_mock = Mock(name=f"{name}_fit")
    fit_mock.rename.return_value = rename_mock

    return fit_mock, slice_mock


@patch("ska_sdp_instrumental_calibration.plot.plot.plt.close")
@patch("ska_sdp_instrumental_calibration.plot.plot.plt.get_cmap")
@patch("ska_sdp_instrumental_calibration.plot.plot.plt.figure")
@patch("ska_sdp_instrumental_calibration.plot.plot.normalize_data")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.angle")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.absolute")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.split")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.arange")
@patch(
    "ska_sdp_instrumental_calibration.plot.plot.np.rad2deg",
    new=lambda x: x,
)
def test_plot_curve_fit_amp_phase_normalized(
    arange_mock,
    split_mock,
    absolute_mock,
    angle_mock,
    normalize_data_mock,
    figure_mock,
    get_cmap_mock,
    close_mock,
    gaintable_mock,
):
    amp_fit_mock, amp_fit_slice = make_fit("amp")
    phase_fit_mock, phase_fit_slice = make_fit("phase")

    fits = {
        "amp_fit": amp_fit_mock,
        "phase_fit": phase_fit_mock,
        "real_fit": Mock(name="real_fit"),
        "imag_fit": Mock(name="imag_fit"),
    }

    amp_data_mock = MagicMock(name="amp_data_mock")
    amp_slice_mock = Mock(name="amp_data_slice_mock")
    amp_data_mock.__getitem__.return_value = amp_slice_mock

    phase_data_mock = MagicMock(name="phase_data_mock")
    phase_data_mock.__getitem__.return_value = Mock(
        name="phase_data_slice_mock"
    )

    normalized_amp_mock = Mock(name="normalized_amp_mock")
    normalize_data_mock.return_value = normalized_amp_mock

    absolute_mock.return_value = amp_data_mock
    angle_mock.return_value = phase_data_mock

    channel_mock = Mock(name="channel_mock")
    arange_mock.return_value = channel_mock

    fig_mock = Mock(name="fig_mock")
    subfig_mock = Mock(name="subfig_mock")

    top_ax_mock = Mock(name="top_ax_mock")
    bottom_ax_mock = Mock(name="bottom_ax_mock")

    split_mock.return_value = [gaintable_mock.antenna_name]

    subfigures_mock = Mock(name="subfigures_mock")
    subfigures_mock.reshape.return_value = [subfig_mock]
    fig_mock.subfigures.return_value = subfigures_mock

    subfig_mock.subplots.return_value = np.array(
        [
            [top_ax_mock, Mock(name="ax_unused_1")],
            [bottom_ax_mock, Mock(name="ax_unused_2")],
        ]
    )

    figure_mock.return_value = fig_mock

    cmap_mock = Mock(name="cmap_mock")
    color_0_mock = Mock(name="color_0_mock")
    cmap_mock.side_effect = lambda i: color_0_mock
    get_cmap_mock.return_value = cmap_mock

    deferred_object: DeferredTask = plot_curve_fit(
        gaintable_mock,
        fits,
        soltype="amp-phase",
        normalize_gains=True,
        path_prefix="/tmp/test",
    )

    deferred_object()

    gain = gaintable_mock.CALPARAM_GAIN.isel.return_value
    antenna_gain = gain.sel.return_value

    gaintable_mock.CALPARAM_GAIN.isel.assert_called_once_with(time=0)
    absolute_mock.assert_called_once_with(antenna_gain)
    angle_mock.assert_called_once_with(antenna_gain, deg=True)

    # The data is normalized, and the fit is scaled by the data's norm
    normalize_data_mock.assert_has_calls(
        [
            call(amp_data_mock.__getitem__.return_value.values),
            call(
                ANY,
                reference=amp_data_mock.__getitem__.return_value.values,
            ),
        ]
    )
    bottom_ax_mock.scatter.assert_has_calls(
        [
            call(
                channel_mock,
                normalized_amp_mock,
                color=color_0_mock,
                label="J_XX",
                alpha=0.4,
                s=15,
            )
        ]
    )

    fits["amp_fit"].rename.assert_called_once_with(polarization="pol")
    fits["phase_fit"].rename.assert_called_once_with(polarization="pol")

    top_ax_mock.plot.assert_has_calls(
        [
            call(
                channel_mock,
                ANY,
                color=color_0_mock,
                label="J_XX",
                lw=2,
            )
        ]
    )

    bottom_ax_mock.plot.assert_has_calls(
        [
            call(
                channel_mock,
                ANY,
                color=color_0_mock,
                label="J_XX",
                lw=2,
            ),
        ]
    )

    close_mock.assert_called_once()


@patch("ska_sdp_instrumental_calibration.plot.plot.plt.close")
@patch("ska_sdp_instrumental_calibration.plot.plot.plt.get_cmap")
@patch("ska_sdp_instrumental_calibration.plot.plot.plt.figure")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.imag")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.real")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.split")
@patch("ska_sdp_instrumental_calibration.plot.plot.np.arange")
def test_plot_curve_fit_real_imag_scatter_and_plot_args_exact(
    arange_mock,
    split_mock,
    real_mock,
    imag_mock,
    figure_mock,
    get_cmap_mock,
    close_mock,
    gaintable_mock,
):
    real_fit_mock, real_fit_slice = make_fit("real")
    imag_fit_mock, imag_fit_slice = make_fit("imag")

    fits = {
        "real_fit": real_fit_mock,
        "imag_fit": imag_fit_mock,
        "amp_fit": Mock(name="amp_fit"),
        "phase_fit": Mock(name="phase_fit"),
    }

    real_data_mock = MagicMock(name="real_data_mock")
    real_data_mock.__getitem__.return_value = Mock(name="real_data_slice")

    imag_data_mock = MagicMock(name="imag_data_mock")
    imag_data_mock.__getitem__.return_value = Mock(name="imag_data_slice")

    real_mock.return_value = real_data_mock
    imag_mock.return_value = imag_data_mock

    channel_mock = Mock(name="channel_mock")
    arange_mock.return_value = channel_mock

    fig_mock = Mock(name="fig_mock")
    subfig_mock = Mock(name="subfig_mock")

    top_ax_mock = Mock(name="top_ax_mock")
    bottom_ax_mock = Mock(name="bottom_ax_mock")

    split_mock.return_value = [gaintable_mock.antenna_name]

    subfigures_mock = Mock(name="subfigures_mock")
    subfigures_mock.reshape.return_value = [subfig_mock]
    fig_mock.subfigures.return_value = subfigures_mock

    subfig_mock.subplots.return_value = np.array(
        [
            [top_ax_mock, Mock(name="ax_unused_1")],
            [bottom_ax_mock, Mock(name="ax_unused_2")],
        ]
    )

    figure_mock.return_value = fig_mock

    cmap_mock = Mock(name="cmap_mock")
    color_0_mock = Mock(name="color_0_mock")
    cmap_mock.side_effect = lambda i: color_0_mock
    get_cmap_mock.return_value = cmap_mock

    deferred_task: DeferredTask = plot_curve_fit(
        gaintable_mock,
        fits,
        soltype="real-imag",
        path_prefix="/tmp/test",
    )
    deferred_task()

    gain = gaintable_mock.CALPARAM_GAIN.isel.return_value
    antenna_gain = gain.sel.return_value

    gaintable_mock.CALPARAM_GAIN.isel.assert_called_once_with(time=0)

    real_mock.assert_called_once_with(antenna_gain)
    imag_mock.assert_called_once_with(antenna_gain)

    real_fit_mock.rename.assert_called_once_with(polarization="pol")
    imag_fit_mock.rename.assert_called_once_with(polarization="pol")

    top_ax_mock.scatter.assert_has_calls(
        [
            call(
                channel_mock,
                imag_data_mock.__getitem__.return_value,
                color=color_0_mock,
                label="J_XX",
                alpha=0.4,
                s=15,
            )
        ]
    )

    bottom_ax_mock.scatter.assert_has_calls(
        [
            call(
                channel_mock,
                real_data_mock.__getitem__.return_value.values,
                color=color_0_mock,
                label="J_XX",
                alpha=0.4,
                s=15,
            )
        ]
    )

    top_ax_mock.plot.assert_has_calls(
        [
            call(
                channel_mock,
                ANY,
                color=color_0_mock,
                label="J_XX",
                lw=2,
            )
        ]
    )

    bottom_ax_mock.plot.assert_has_calls(
        [
            call(
                channel_mock,
                ANY,
                color=color_0_mock,
                label="J_XX",
                lw=2,
            )
        ]
    )

    close_mock.assert_called_once()


def _identity_gains(nant=4, nchan=8):
    # (time, antenna, frequency, polarization) identity Jones per channel
    gains = np.zeros((1, nant, nchan, 4), dtype=complex)
    gains[..., 0] = 1.0
    gains[..., 3] = 1.0
    return gains


def test_jones_relative_to_refant_should_blank_singular_channels():
    gains = _identity_gains()
    gains[0, 1] *= 2.0
    # Channel 2 of the refant is flagged and zeroed, channel 5 is NaN
    gains[0, 0, 2] = 0.0
    gains[0, 0, 5, 0] = np.nan

    jones = _jones_relative_to_refant(gains, stn=1, refant=0)

    assert jones.shape == (8, 2, 2)
    assert np.isnan(jones[[2, 5]]).all()
    valid = [0, 1, 3, 4, 6, 7]
    np.testing.assert_allclose(
        jones[valid], np.broadcast_to(2.0 * np.eye(2), (len(valid), 2, 2))
    )


def test_plot_bandpass_stages_should_plot_with_flagged_refant(tmp_path):
    nant, nchan = 4, 8
    gains = _identity_gains(nant, nchan)
    # Zeroed by flag_gain with apply_flag: singular Jones for the refant
    gains[0, 0, 3] = 0.0
    gaintable = Mock(name="gaintable")
    gaintable.frequency.data = np.linspace(100e6, 110e6, nchan)
    gaintable.antenna_name.data = np.array([f"S{i}" for i in range(nant)])
    gaintable.CALPARAM_GAIN.data = gains

    deferred_task: DeferredTask = plot_bandpass_stages(
        gaintable,
        gaintable,
        np.array([0.0, 0.5, 1.0, 1.5]),
        0,
        plot_path_prefix=str(tmp_path / "channel_rm"),
    )
    deferred_task()

    # plot_bandpass_stages is @safe: a failure only logs, so check the file
    assert (tmp_path / "channel_rm-bandpass_stages.png").exists()
