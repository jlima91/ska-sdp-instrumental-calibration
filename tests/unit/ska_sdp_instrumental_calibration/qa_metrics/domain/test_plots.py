import dataclasses

import pytest
from mock import Mock

from ska_sdp_instrumental_calibration.qa_metrics.domain.plots import Plot


def test_should_save_plot_to_its_path_in_its_report_folder():
    plot = Plot("/qa/report/ms_a", "plots/field_a/delay.png", Mock())

    assert plot.path == "/qa/report/ms_a/plots/field_a/delay.png"


def test_should_not_change_a_plot():
    # A value object: its path and drawing are set once, by its builder
    plot = Plot("/qa/report/ms_a", "plots/field_a/delay.png", Mock())

    with pytest.raises(dataclasses.FrozenInstanceError):
        plot.src = "plots/field_b/delay.png"
