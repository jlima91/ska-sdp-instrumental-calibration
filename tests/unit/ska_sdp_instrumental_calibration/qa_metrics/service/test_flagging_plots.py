import os

import numpy as np
import xarray as xr
from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.gain_fits import (
    export_gain_fits_to_zarr,
)
from ska_sdp_instrumental_calibration.qa_metrics.service import flagging_plots
from ska_sdp_instrumental_calibration.qa_metrics.service.flagging_plots import (  # noqa: E501
    get_flagging_plots,
)

FLAGGING_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.flagging_plots"
)
GAIN_FITS = {"ms_a": "/qa/dir/derived/gain_fit_flag.zarr"}
DIMS = ["time", "antenna_name", "frequency", "polarization"]


def _field_metadata(flagging):
    return FieldMetadata("field_a", "/qa/dir", sections={"flagging": flagging})


@patch(f"{FLAGGING_PLOTS}.draw_plots")
def test_should_draw_gain_flagging_plots_of_each_ms(draw_plots_mock):
    field_metadata = _field_metadata({})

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
    read_gain_fits_mock, plot_flag_gain_mock
):
    field_metadata = _field_metadata({"gain_fits": GAIN_FITS})

    plots = flagging_plots._gain_flagging_plots(field_metadata, "/plots")

    read_gain_fits_mock.assert_called_once_with(list(GAIN_FITS.values()))
    plot_flag_gain_mock.assert_called_once_with(
        read_gain_fits_mock.return_value,
        os.path.join("/plots", "gain_flagging"),
        figure_title="Gain Flagging",
    )
    assert plots == plot_flag_gain_mock.return_value


@patch(f"{FLAGGING_PLOTS}.plot_curve_fit")
@patch(f"{FLAGGING_PLOTS}.read_gain_fits")
def test_should_draw_curve_fits_with_the_config_of_the_fits(
    read_gain_fits_mock, plot_curve_fit_mock
):
    gain_fits = Mock(name="gain_fits")
    gain_fits.attrs = {"soltype": "amp-phase", "normalize_gains": 1}
    read_gain_fits_mock.return_value = gain_fits
    field_metadata = _field_metadata({"gain_fits": GAIN_FITS})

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


def test_should_leave_out_gain_flagging_plots_that_cannot_be_drawn(tmp_path):
    field_metadata = _field_metadata({})

    assert get_flagging_plots(field_metadata, str(tmp_path)) == []


def test_should_draw_gain_flagging_plots_from_exported_gain_fits(tmp_path):
    coords = {
        "time": [10.0],
        "antenna_name": ["station_a", "station_b"],
        "frequency": np.linspace(1e8, 2e8, 4),
        "polarization": ["XX", "XY", "YX", "YY"],
    }
    shape = (1, 2, 4, 4)
    gaintable = xr.Dataset(
        {
            "CALPARAM_GAIN": (DIMS, np.full(shape, 1 + 1j)),
            "CALPARAM_WEIGHT": (DIMS, np.ones(shape)),
        },
        coords=coords,
    )
    gain_fits_path = str(tmp_path / "gain_fit_flag.zarr")
    export_gain_fits_to_zarr(
        {"amp_fit": xr.DataArray(np.ones(shape), dims=DIMS, coords=coords)},
        gaintable,
        gain_fits_path,
        attrs={"soltype": "amplitude", "normalize_gains": 0},
    )
    field_metadata = _field_metadata({"gain_fits": {"ms_a": gain_fits_path}})

    plots = get_flagging_plots(field_metadata, str(tmp_path / "report"))

    assert [os.path.basename(plot) for plot in plots] == [
        "gain_flagging-weights_freq-station_a-station_b.png",
        "curve_fit_gain-curve-amp-phase_freq-station_a-station_b.png",
    ]
    assert all(os.path.exists(plot) for plot in plots)
