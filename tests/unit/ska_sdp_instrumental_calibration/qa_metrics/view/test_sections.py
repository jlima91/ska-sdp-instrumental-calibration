import pytest

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    QAReportException,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.sections import (
    BandpassFitSection,
    CableDelaysSection,
    ErrorSection,
    FlaggingStatisticsSection,
    PlotsSection,
)


@pytest.mark.parametrize(
    "title, page_name",
    [
        ("Delay Plots", "delay-plots.html"),
        ("Gain Flagging Plots", "gain-flagging-plots.html"),
    ],
)
def test_should_name_plots_page_after_its_title(title, page_name):
    assert PlotsSection(title).page_name == page_name


def test_should_have_no_plots_by_default():
    assert PlotsSection("Delay Plots").plots == []


@pytest.mark.parametrize(
    "section_type",
    [CableDelaysSection, BandpassFitSection, FlaggingStatisticsSection],
)
def test_should_set_plots_of_a_table_section(section_type):
    plots = PlotsSection("Plots", ["/report/plots/a.png"])

    assert section_type(plots=plots).plots is plots


@pytest.mark.parametrize(
    "section_type",
    [CableDelaysSection, BandpassFitSection, FlaggingStatisticsSection],
)
def test_should_have_no_plots_page_unless_set(section_type):
    assert section_type().plots is None


def test_should_not_set_plots_of_a_section_without_table():

    error_section = ErrorSection("Cable Delays", QAReportException("error"))

    assert error_section.plots is None
    with pytest.raises(TypeError, match="plots"):
        # pylint: disable-next=unexpected-keyword-arg
        ErrorSection(
            "Cable Delays",
            QAReportException("error"),
            plots=PlotsSection("Delay Plots"),
        )
