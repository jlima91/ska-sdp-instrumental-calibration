import pytest

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    QAReportException,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.qa_metric_report import (
    QAMetricReport,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.sections import (
    CableDelaysSection,
    ErrorSection,
    FlaggingStatisticsSection,
    PlotsSection,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.tables import (
    CABLE_DELAYS_COLUMNS,
    FLAGGING_STATISTICS_COLUMNS,
)

REPORT_PAGE = "inst-field_a_ms_a-qa-metric.html"
PLOTS_BUTTON = ">Plots</button>"


def _report(*sections):
    report = (
        QAMetricReport("QA").add_field_name("field_a").add_ms_prefix("ms_a")
    )
    for section in sections:
        report.add_section(section)
    return report


def _cable_delays_section(plots=None):
    return CableDelaysSection(
        columns=CABLE_DELAYS_COLUMNS, rows=[], plots=plots
    )


@pytest.fixture
def delay_plots(tmp_path):
    return PlotsSection(
        "Delay Plots",
        [
            str(tmp_path / "plots" / "field_a" / "delay-amp-freq.png"),
            str(tmp_path / "plots" / "field_a" / "delay_station_delay.png"),
        ],
    )


def test_should_write_plots_page_of_a_section_with_plots(
    tmp_path, delay_plots
):
    _report(_cable_delays_section(delay_plots)).write_report_to_dir(
        str(tmp_path)
    )

    assert {path.name for path in tmp_path.iterdir() if path.is_file()} == {
        REPORT_PAGE,
        "delay-plots.html",
    }


def test_should_open_plots_page_from_its_section(tmp_path, delay_plots):
    _report(_cable_delays_section(delay_plots)).write_report_to_dir(
        str(tmp_path)
    )

    page = (tmp_path / REPORT_PAGE).read_text()
    assert page.count(PLOTS_BUTTON) == 1
    assert 'data-href="delay-plots.html"' in page


def test_should_show_plots_relative_to_their_page(tmp_path, delay_plots):
    _report(_cable_delays_section(delay_plots)).write_report_to_dir(
        str(tmp_path)
    )

    page = (tmp_path / "delay-plots.html").read_text()
    assert "<h1>Delay Plots</h1>" in page
    assert 'src="plots/field_a/delay-amp-freq.png"' in page
    assert 'src="plots/field_a/delay_station_delay.png"' in page
    assert str(tmp_path) not in page
    assert f'data-href="{REPORT_PAGE}"' in page


def test_should_show_message_if_no_plots_could_be_drawn(tmp_path):
    _report(
        _cable_delays_section(PlotsSection("Delay Plots", []))
    ).write_report_to_dir(str(tmp_path))

    page = (tmp_path / "delay-plots.html").read_text()
    assert "No delay plots could be drawn" in page


def test_should_write_no_plots_page_for_sections_without_plots(tmp_path):
    _report(
        _cable_delays_section(),
        ErrorSection("Bandpass Fit Metric", QAReportException("error")),
    ).write_report_to_dir(str(tmp_path))

    assert [path.name for path in tmp_path.iterdir()] == [REPORT_PAGE]
    assert PLOTS_BUTTON not in (tmp_path / REPORT_PAGE).read_text()


def test_should_open_plots_page_of_a_section_with_its_own_template(
    tmp_path,
):
    flagging_section = FlaggingStatisticsSection(
        columns=FLAGGING_STATISTICS_COLUMNS,
        rows=[],
        totals={"flagged_before": 1.0, "flagged_after": 2.0},
        plots=PlotsSection("Gain Flagging Plots", []),
    )

    _report(flagging_section).write_report_to_dir(str(tmp_path))

    page = (tmp_path / REPORT_PAGE).read_text()
    assert 'data-href="gain-flagging-plots.html"' in page
    assert (tmp_path / "gain-flagging-plots.html").exists()


def test_should_write_one_plots_page_per_section_with_plots(
    tmp_path, delay_plots
):
    flagging_section = FlaggingStatisticsSection(
        columns=FLAGGING_STATISTICS_COLUMNS,
        rows=[],
        totals={"flagged_before": 1.0, "flagged_after": 2.0},
        plots=PlotsSection("Gain Flagging Plots", []),
    )

    _report(
        flagging_section, _cable_delays_section(delay_plots)
    ).write_report_to_dir(str(tmp_path))

    assert (tmp_path / REPORT_PAGE).read_text().count(PLOTS_BUTTON) == 2
    assert (tmp_path / "delay-plots.html").exists()
    assert (tmp_path / "gain-flagging-plots.html").exists()
