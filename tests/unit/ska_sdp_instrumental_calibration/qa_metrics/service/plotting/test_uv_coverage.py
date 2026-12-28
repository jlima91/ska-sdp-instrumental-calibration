import numpy as np
from mock import MagicMock, patch

from ska_sdp_instrumental_calibration.qa_metrics.domain.metadata import (
    UVCoverage,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.plotting.uv_coverage import (  # noqa: E501
    plot_uv_coverage,
)

UV_COVERAGE = (
    "ska_sdp_instrumental_calibration.qa_metrics.service.plotting.uv_coverage"
)


@patch(f"{UV_COVERAGE}.plt")
def test_should_save_uv_coverage_plot(plt_mock):
    fig, ax = MagicMock(name="fig"), MagicMock(name="ax")
    plt_mock.subplots.return_value = (fig, ax)
    uv_coverage = UVCoverage(
        u=np.array([[100.0, -50.0]]), v=np.array([[20.0, 80.0]])
    )

    path = plot_uv_coverage(uv_coverage, "/plots/metadata")

    u, v, _ = ax.plot.call_args.args
    np.testing.assert_allclose(u, [0.1, -0.05, -0.1, 0.05])
    np.testing.assert_allclose(v, [0.02, 0.08, -0.02, -0.08])
    assert path == "/plots/metadata_uv_coverage.png"
    fig.savefig.assert_called_once_with(path, bbox_inches="tight")
    plt_mock.close.assert_called_once_with(fig)
