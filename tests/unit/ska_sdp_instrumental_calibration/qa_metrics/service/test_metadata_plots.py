import os

import pytest
from mock import patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.service import metadata_plots
from ska_sdp_instrumental_calibration.qa_metrics.service.metadata_plots import (  # noqa: E501
    get_metadata_plots,
)

METADATA_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.metadata_plots"
)
METADATA_SUMMARY = {
    "timestamps": {"ms_a": [10.0, 20.0, 30.0]},
    "stations": {
        "s0": {"name": "0", "position": [0.0, 0.0, 0.0]},
        "s1": {"name": "1", "position": [100.0, 0.0, 0.0]},
    },
    "phase_centre": {"ra": 90.0, "dec": -30.0},
}


def _field_metadata(metadata_summary):
    return FieldMetadata(
        "field_a", "/qa/dir", sections={"metadata_summary": metadata_summary}
    )


@patch(f"{METADATA_PLOTS}.draw_plots")
def test_should_draw_uv_coverage_plot_of_the_field(draw_plots_mock):
    field_metadata = _field_metadata(METADATA_SUMMARY)

    plots = get_metadata_plots(field_metadata, "/qa/report/ms_a")

    draw_plots_mock.assert_called_once_with(
        field_metadata, [metadata_plots._uv_coverage_plot], "/qa/report/ms_a"
    )
    assert plots == draw_plots_mock.return_value


@patch(
    f"{METADATA_PLOTS}.plot_uv_coverage",
    return_value="/plots/metadata_uv_coverage.png",
)
def test_should_draw_uv_coverage_of_each_baseline_at_each_timestamp(
    plot_mock,
):
    plots = metadata_plots._uv_coverage_plot(
        _field_metadata(METADATA_SUMMARY), "/plots"
    )

    uv_coverage, path_prefix = plot_mock.call_args.args
    assert uv_coverage.u.shape == (3, 1)
    assert path_prefix == os.path.join("/plots", "metadata")
    assert plots == ["/plots/metadata_uv_coverage.png"]


def test_should_raise_if_phase_centre_is_not_recorded():
    metadata_summary = {
        label: data
        for label, data in METADATA_SUMMARY.items()
        if label != "phase_centre"
    }

    with pytest.raises(RunMetadataError, match="phase centre"):
        metadata_plots._uv_coverage_plot(
            _field_metadata(metadata_summary), "/plots"
        )
