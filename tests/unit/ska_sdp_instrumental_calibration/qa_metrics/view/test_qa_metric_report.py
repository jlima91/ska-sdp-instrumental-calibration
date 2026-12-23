import os

import pytest
from mock import MagicMock

from ska_sdp_instrumental_calibration.qa_metrics.domain.metadata import (
    FileInformation,
    ObservationParameters,
    StationConfiguration,
)
from ska_sdp_instrumental_calibration.qa_metrics.domain.plots import Plot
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
    MetadataSection,
    PlotsSection,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.tables import (
    CABLE_DELAYS_COLUMNS,
    FLAGGING_STATISTICS_COLUMNS,
)

REPORT_FOLDER = "/qa/report/ms_a"
REPORT_PAGE = os.path.join(REPORT_FOLDER, "index.html")
DELAY_PLOTS_PAGE = os.path.join(REPORT_FOLDER, "delay-plots.html")
GAIN_FLAGGING_PLOTS_PAGE = os.path.join(
    REPORT_FOLDER, "gain-flagging-plots.html"
)
PLOTS_BUTTON = ">Plots</button>"


def _report(*sections):
    report = (
        QAMetricReport("QA").add_field_name("field_a").add_ms_prefix("ms_a")
    )
    for section in sections:
        report.add_section(section)
    return report


def _cable_delays_section(plots):
    return CableDelaysSection(
        columns=CABLE_DELAYS_COLUMNS, rows=[], plots=plots
    )


def _metadata_section(uv_coverage_plot):
    return MetadataSection(
        file_information=FileInformation(
            input_ms=["/data/a.ms"], output_path="/qa/dir"
        ),
        observation_parameters=ObservationParameters(
            start_time=5.0,
            observation_length=30.0,
            integration_time=10.0,
            channels=64,
        ),
        station_configuration=StationConfiguration({"station_a": "0"}),
        uv_coverage_plot=uv_coverage_plot,
    )


@pytest.fixture
def delay_plots():
    return PlotsSection(
        "Delay Plots",
        [
            Plot(
                REPORT_FOLDER, "plots/field_a/delay-amp-freq.png", MagicMock()
            ),
            Plot(
                REPORT_FOLDER,
                "plots/field_a/delay_station_delay.png",
                MagicMock(),
            ),
        ],
    )


def test_should_write_plots_page_of_a_section_with_plots(
    text_files, delay_plots
):
    _report(_cable_delays_section(delay_plots)).write_report_to_dir(
        REPORT_FOLDER
    )

    assert set(text_files) == {REPORT_PAGE, DELAY_PLOTS_PAGE}


def test_should_open_plots_page_from_its_section(text_files, delay_plots):
    _report(_cable_delays_section(delay_plots)).write_report_to_dir(
        REPORT_FOLDER
    )

    page = text_files[REPORT_PAGE]
    assert page.count(PLOTS_BUTTON) == 1
    assert 'data-href="delay-plots.html"' in page


def test_should_show_plots_relative_to_their_page(text_files, delay_plots):
    _report(_cable_delays_section(delay_plots)).write_report_to_dir(
        REPORT_FOLDER
    )

    page = text_files[DELAY_PLOTS_PAGE]
    assert "<h1>Delay Plots</h1>" in page
    assert 'src="plots/field_a/delay-amp-freq.png"' in page
    assert 'src="plots/field_a/delay_station_delay.png"' in page
    assert REPORT_FOLDER not in page
    assert f'data-href="{os.path.basename(REPORT_PAGE)}"' in page


def test_should_encode_special_characters_in_plot_paths(text_files):
    _report(
        _cable_delays_section(
            PlotsSection(
                "Delay Plots",
                [
                    Plot(
                        REPORT_FOLDER,
                        "plots/field#a/delay-amp-freq.png",
                        MagicMock(),
                    )
                ],
            )
        )
    ).write_report_to_dir(REPORT_FOLDER)

    page = text_files[DELAY_PLOTS_PAGE]
    assert 'src="plots/field%23a/delay-amp-freq.png"' in page


def test_should_show_message_if_no_plots_could_be_drawn(text_files):
    _report(
        _cable_delays_section(PlotsSection("Delay Plots", []))
    ).write_report_to_dir(REPORT_FOLDER)

    page = text_files[DELAY_PLOTS_PAGE]
    assert "No delay plots could be drawn" in page


def test_should_write_no_plots_page_for_sections_without_plots(text_files):
    # Neither is a table section: no plots page, and no button to one
    _report(
        ErrorSection("Cable Delays", QAReportException("error")),
        ErrorSection("Bandpass Fit Metric", QAReportException("error")),
    ).write_report_to_dir(REPORT_FOLDER)

    assert list(text_files) == [REPORT_PAGE]
    assert PLOTS_BUTTON not in text_files[REPORT_PAGE]


def test_should_open_plots_page_of_a_section_with_its_own_template(
    text_files,
):
    flagging_section = FlaggingStatisticsSection(
        columns=FLAGGING_STATISTICS_COLUMNS,
        rows=[],
        totals={"flagged_before": 1.0, "flagged_after": 2.0},
        plots=PlotsSection("Gain Flagging Plots", []),
    )

    _report(flagging_section).write_report_to_dir(REPORT_FOLDER)

    page = text_files[REPORT_PAGE]
    assert 'data-href="gain-flagging-plots.html"' in page
    assert GAIN_FLAGGING_PLOTS_PAGE in text_files


def test_should_write_one_plots_page_per_section_with_plots(
    text_files, delay_plots
):
    flagging_section = FlaggingStatisticsSection(
        columns=FLAGGING_STATISTICS_COLUMNS,
        rows=[],
        totals={"flagged_before": 1.0, "flagged_after": 2.0},
        plots=PlotsSection("Gain Flagging Plots", []),
    )

    _report(
        flagging_section, _cable_delays_section(delay_plots)
    ).write_report_to_dir(REPORT_FOLDER)

    assert text_files[REPORT_PAGE].count(PLOTS_BUTTON) == 2
    assert DELAY_PLOTS_PAGE in text_files
    assert GAIN_FLAGGING_PLOTS_PAGE in text_files


def test_should_list_plots_of_every_section_in_section_order(delay_plots):
    flagging_plots = PlotsSection(
        "Gain Flagging Plots",
        [Plot(REPORT_FOLDER, "plots/gain_flagging.png", MagicMock())],
    )
    flagging_section = FlaggingStatisticsSection(
        columns=FLAGGING_STATISTICS_COLUMNS,
        rows=[],
        totals={"flagged_before": 1.0, "flagged_after": 2.0},
        plots=flagging_plots,
    )

    report = _report(
        flagging_section,
        ErrorSection("Bandpass Fit Metric", QAReportException("error")),
        _cable_delays_section(delay_plots),
    )

    assert report.plots == flagging_plots.plots + delay_plots.plots


def test_should_show_uv_coverage_plot_beside_the_stations(text_files):
    _report(
        _metadata_section("plots/field_a/metadata_uv_coverage.png")
    ).write_report_to_dir(REPORT_FOLDER)

    page = text_files[REPORT_PAGE]
    start = page.index('class="subsection array-configuration"')
    array_configuration = page[start:]
    assert 'class="stations-panel"' in array_configuration
    assert (
        '<img class="uv-coverage" '
        'src="plots/field_a/metadata_uv_coverage.png"' in array_configuration
    )
    assert "No UV coverage plot could be drawn" not in page


def test_should_show_message_if_uv_coverage_plot_could_not_be_drawn(
    text_files,
):
    # uv_coverage_plot is None, not undefined: no image of a None path
    _report(_metadata_section(None)).write_report_to_dir(REPORT_FOLDER)

    page = text_files[REPORT_PAGE]
    assert "No UV coverage plot could be drawn" in page
    assert 'class="uv-coverage"' not in page
