import numpy as np
import pytest
import xarray as xr
from mock import MagicMock, patch

from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.gain_flagging import (  # noqa: E501
    _normalize_data,
    plot_curve_fit,
    plot_flag_gain,
)

GAIN_FLAGGING = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.plotting"
    ".gain_flagging"
)
DIMS = ["time", "antenna_name", "frequency", "polarization"]
FITS_OF_SOLTYPE = {
    "amplitude": ["amp_fit"],
    "phase": ["phase_fit"],
    "amp-phase": ["amp_fit", "phase_fit"],
    "real-imag": ["real_fit", "imag_fit"],
}


def _gain_fits(nstations, soltype="amp-phase"):
    coords = {
        "time": [10.0],
        "antenna_name": [f"s{index:02d}" for index in range(nstations)],
        "frequency": np.linspace(1e8, 2e8, 4),
        "polarization": ["XX", "XY", "YX", "YY"],
    }
    shape = (1, nstations, 4, 4)
    weight = np.ones(shape)
    weight[0, 0, 0, :] = 0
    return xr.Dataset(
        {
            "CALPARAM_GAIN": (DIMS, np.full(shape, 1 + 1j)),
            "CALPARAM_WEIGHT": (DIMS, weight),
            **{
                name: (DIMS, np.ones(shape))
                for name in FITS_OF_SOLTYPE[soltype]
            },
        },
        coords=coords,
    )


def _subfigures(n_rows, n_cols):
    subfigs = np.empty(n_rows * n_cols, dtype=object)
    for index in range(subfigs.size):
        subfig = MagicMock(name=f"subfig_{index}")
        axes = subfig.subplots.return_value
        axes.get_legend_handles_labels.return_value = ([], [])
        subfigs[index] = subfig
    return subfigs.reshape(n_rows, n_cols)


@pytest.fixture
def plt_mock():
    with patch(f"{GAIN_FLAGGING}.plt") as plt_mock:
        plt_mock.figure.return_value.subfigures.side_effect = _subfigures
        yield plt_mock


def test_should_save_weights_plots_of_all_stations_on_one_page(plt_mock):
    gain_fits = _gain_fits(nstations=17)

    plot_flag_gain(
        gain_fits, "/plots/gain_flagging.png", figure_title="Gain Flagging"
    )

    plt_mock.figure.return_value.subfigures.assert_called_once_with(5, 4)
    plt_mock.figure.return_value.savefig.assert_called_once_with(
        "/plots/gain_flagging.png"
    )


def test_should_save_curve_fit_plots_of_all_stations_on_one_page(plt_mock):
    gain_fits = _gain_fits(nstations=5)

    plot_curve_fit(
        gain_fits,
        gain_fits,
        "amp-phase",
        "/plots/curve_fit_gain.png",
        figure_title="Curve fit",
    )

    plt_mock.figure.return_value.subfigures.assert_called_once_with(3, 2)
    plt_mock.figure.return_value.savefig.assert_called_once_with(
        "/plots/curve_fit_gain.png"
    )


@pytest.mark.parametrize(
    "soltype", ["amplitude", "phase", "amp-phase", "real-imag"]
)
def test_should_draw_curve_fits_of_each_soltype(plt_mock, soltype):
    gain_fits = _gain_fits(nstations=1, soltype=soltype)

    plot_curve_fit(gain_fits, gain_fits, soltype, "/plots/curve_fit_gain.png")

    plt_mock.figure.return_value.savefig.assert_called_once_with(
        "/plots/curve_fit_gain.png"
    )


@patch(f"{GAIN_FLAGGING}._normalize_data", wraps=_normalize_data)
def test_should_draw_curve_fits_of_normalized_gains(normalize_mock, plt_mock):
    gain_fits = _gain_fits(nstations=1, soltype="amplitude")

    plot_curve_fit(
        gain_fits,
        gain_fits,
        "amplitude",
        "/plots/curve_fit_gain.png",
        normalize_gains=True,
    )

    normalize_mock.assert_called()


def test_should_normalize_data_by_its_l1_norm():
    np.testing.assert_allclose(
        _normalize_data(np.array([1.0, -3.0])), [0.25, -0.75]
    )
