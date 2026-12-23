import os

import pytest
from mock import patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.metadata_plots import (  # noqa: E501
    get_metadata_plot,
)

METADATA_PLOTS = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.metadata_plots"
)


@patch(
    f"{METADATA_PLOTS}.plot_uv_coverage",
    return_value="/plots/metadata_uv_coverage.png",
)
def test_should_draw_uv_coverage_of_each_baseline_at_each_timestamp(
    plot_mock, field_metadata, tmp_path
):
    plot = get_metadata_plot(field_metadata, str(tmp_path))

    uv_coverage, path_prefix = plot_mock.call_args.args
    assert uv_coverage.u.shape == (3, 1)
    assert path_prefix == os.path.join(
        str(tmp_path), "plots", "field_a", "metadata"
    )
    assert plot == "/plots/metadata_uv_coverage.png"


def test_should_raise_if_phase_centre_is_not_recorded(
    build_field_metadata, tmp_path
):
    field_metadata = build_field_metadata(phase_centre=None)

    with pytest.raises(RunMetadataError, match="phase centre"):
        get_metadata_plot(field_metadata, str(tmp_path))

    # No plot is drawn, so no plots directory is left behind
    assert not (tmp_path / "plots").exists()
