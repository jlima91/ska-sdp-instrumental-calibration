import os

import pytest
from mock import patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.service import metadata_plots
from ska_sdp_instrumental_calibration.qa_metrics.service.metadata_plots import (  # noqa: E501
    get_metadata_plots,
)

METADATA_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.metadata_plots"
)


@patch(f"{METADATA_PLOTS}.draw_uv_plot")
def test_should_draw_uv_coverage_plot_of_the_field(
    draw_uv_plot_mock, field_metadata
):
    plots = get_metadata_plots(field_metadata, "/qa/report/ms_a")

    draw_uv_plot_mock.assert_called_once_with(
        field_metadata, [metadata_plots._uv_coverage_plot], "/qa/report/ms_a"
    )
    assert plots == draw_uv_plot_mock.return_value


@patch(
    f"{METADATA_PLOTS}.plot_uv_coverage",
    return_value="/plots/metadata_uv_coverage.png",
)
def test_should_draw_uv_coverage_of_each_baseline_at_each_timestamp(
    plot_mock, field_metadata
):
    plots = metadata_plots._uv_coverage_plot(field_metadata, "/plots")

    uv_coverage, path_prefix = plot_mock.call_args.args
    assert uv_coverage.u.shape == (3, 1)
    assert path_prefix == os.path.join("/plots", "metadata")
    assert plots == ["/plots/metadata_uv_coverage.png"]


def test_should_raise_if_phase_centre_is_not_recorded(
    build_field_metadata,
):
    field_metadata = build_field_metadata(phase_centre=None)

    with pytest.raises(RunMetadataError, match="phase centre"):
        metadata_plots._uv_coverage_plot(field_metadata, "/plots")
