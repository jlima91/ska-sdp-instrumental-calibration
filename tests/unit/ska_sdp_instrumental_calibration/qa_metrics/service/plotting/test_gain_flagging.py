import os

import numpy as np
import pytest
import xarray as xr

from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.gain_flagging import (  # noqa: E501
    _normalize_data,
    plot_curve_fit,
    plot_flag_gain,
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


def _names(paths):
    return [os.path.basename(path) for path in paths]


def test_should_save_weights_plots_of_16_stations_per_page(tmp_path):
    gain_fits = _gain_fits(nstations=17)

    paths = plot_flag_gain(
        gain_fits,
        str(tmp_path / "gain_flagging"),
        figure_title="Gain Flagging",
    )

    assert _names(paths) == [
        "gain_flagging-weights_freq-s00-s15.png",
        "gain_flagging-weights_freq-s16-s16.png",
    ]
    assert all(os.path.exists(path) for path in paths)


def test_should_save_curve_fit_plots_of_4_stations_per_page(tmp_path):
    gain_fits = _gain_fits(nstations=5)

    paths = plot_curve_fit(
        gain_fits,
        gain_fits,
        "amp-phase",
        str(tmp_path / "curve_fit_gain"),
        figure_title="Curve fit",
    )

    assert _names(paths) == [
        "curve_fit_gain-curve-amp-phase_freq-s00-s03.png",
        "curve_fit_gain-curve-amp-phase_freq-s04-s04.png",
    ]
    assert all(os.path.exists(path) for path in paths)


@pytest.mark.parametrize(
    "soltype, path_suffix",
    [
        ("amplitude", "amp-phase"),
        ("phase", "amp-phase"),
        ("amp-phase", "amp-phase"),
        ("real-imag", "real-imag"),
    ],
)
def test_should_draw_curve_fits_of_each_soltype(
    tmp_path, soltype, path_suffix
):
    gain_fits = _gain_fits(nstations=1, soltype=soltype)

    paths = plot_curve_fit(
        gain_fits, gain_fits, soltype, str(tmp_path / "curve_fit_gain")
    )

    assert _names(paths) == [
        f"curve_fit_gain-curve-{path_suffix}_freq-s00-s00.png"
    ]
    assert os.path.exists(paths[0])


def test_should_draw_curve_fits_of_normalized_gains(tmp_path):
    gain_fits = _gain_fits(nstations=1, soltype="amplitude")

    paths = plot_curve_fit(
        gain_fits,
        gain_fits,
        "amplitude",
        str(tmp_path / "curve_fit_gain"),
        normalize_gains=True,
    )

    assert os.path.exists(paths[0])


def test_should_normalize_data_by_its_l1_norm():
    np.testing.assert_allclose(
        _normalize_data(np.array([1.0, -3.0])), [0.25, -0.75]
    )
