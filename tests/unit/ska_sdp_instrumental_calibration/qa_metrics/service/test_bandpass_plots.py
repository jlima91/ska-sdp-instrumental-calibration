import os

import pytest
from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.service import bandpass_plots
from ska_sdp_instrumental_calibration.qa_metrics.service.bandpass_plots import (  # noqa: E501
    get_bandpass_plots,
)

BANDPASS_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.bandpass_plots"
)


def _field_metadata(bandpass):
    return FieldMetadata("field_a", "/qa/dir", sections={"bandpass": bandpass})


@patch(f"{BANDPASS_PLOTS}.draw_plots")
def test_should_draw_bandpass_plots_of_each_ms(draw_plots_mock):

    field_metadata = _field_metadata({})

    plots = get_bandpass_plots(field_metadata, "/qa/report/ms_a")

    draw_plots_mock.assert_called_once_with(
        field_metadata,
        [bandpass_plots._bandpass_gain_plots],
        "/qa/report/ms_a",
    )
    assert plots == draw_plots_mock.return_value


@patch(f"{BANDPASS_PLOTS}.PlotGaintableFrequency")
@patch(f"{BANDPASS_PLOTS}.read_gaintable")
def test_should_draw_gains_against_frequency_as_inst_draws_them(
    read_gaintable_mock, plotter_mock
):
    plotter_mock.return_value.plot.return_value = ["/plots/bandpass-amp.png"]
    field_metadata = _field_metadata(
        {"gaintable": {"ms_a": "/qa/dir/a.h5parm"}, "refant": 3}
    )

    plots = bandpass_plots._bandpass_gain_plots(field_metadata, "/plots")

    read_gaintable_mock.assert_called_once_with(["/qa/dir/a.h5parm"])
    plotter_mock.assert_called_once_with(
        path_prefix=os.path.join("/plots", "bandpass"), refant=3
    )
    plotter_mock.return_value.plot.assert_called_once_with(
        read_gaintable_mock.return_value,
        figure_title="Bandpass",
        plot_all_stations=True,
    )
    assert plots == ["/plots/bandpass-amp.png"]


@patch(f"{BANDPASS_PLOTS}.PlotGaintableFrequency")
@patch(f"{BANDPASS_PLOTS}.read_gaintable", Mock())
def test_should_raise_if_bandpass_refant_is_not_recorded(plotter_mock):
    field_metadata = _field_metadata({"gaintable": {"ms_a": "/qa/a.h5parm"}})

    with pytest.raises(RunMetadataError, match="No reference antenna"):
        bandpass_plots._bandpass_gain_plots(field_metadata, "/plots")

    plotter_mock.assert_not_called()


def test_should_leave_out_bandpass_plots_that_cannot_be_drawn(tmp_path):
    field_metadata = _field_metadata({})

    assert get_bandpass_plots(field_metadata, str(tmp_path)) == []
