import os

import numpy as np

from ska_sdp_instrumental_calibration.qa_metrics.domain.metadata import (
    UVCoverage,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.uv_coverage import (  # noqa: E501
    plot_uv_coverage,
)


def test_should_save_uv_coverage_plot(tmp_path):
    uv_coverage = UVCoverage(
        u=np.array([[100.0, -50.0]]), v=np.array([[20.0, 80.0]])
    )

    path = plot_uv_coverage(uv_coverage, str(tmp_path / "metadata"))

    assert path == str(tmp_path / "metadata_uv_coverage.png")
    assert os.path.exists(path)
