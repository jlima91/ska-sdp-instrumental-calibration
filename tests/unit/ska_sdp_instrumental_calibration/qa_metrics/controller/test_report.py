import os

import pytest
from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.controller.report import (
    REPORT_SECTIONS,
    generate_qa_metric,
)
from ska_sdp_instrumental_calibration.qa_metrics.controller.sections import (
    section_registry,
)
from ska_sdp_instrumental_calibration.qa_metrics.domain.plots import Plot
from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    QAValidationError,
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.manifest_schema import (  # noqa: E501
    ManifestSchema,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.run_manifest import (  # noqa: E501
    RunManifest,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.qa_metric_report import (  # noqa: E501
    QAMetricReport,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.sections import (
    BandpassFitSection,
    CableDelaysSection,
    FlaggingStatisticsSection,
    MetadataSection,
    PlotsSection,
)

# Report of the whole run, written when no field report can be built: it
# is written at the top of the folder, so it cannot overwrite the report of
# a field, which is in the folder of its measurement set
ERROR_REPORT = "index.html"
BUILD = (
    "ska_sdp_instrumental_calibration.qa_metrics.controller.report"
    ".section_registry.build"
)
THRESHOLDS = {"phase_fit_threshold": 0.75, "gain_fit_threshold": 0.75}
LOGGER = "ska_sdp_instrumental_calibration.qa_metrics.controller.report.logger"
REPORT = "ska_sdp_instrumental_calibration.qa_metrics.controller.report"
QA_DIR = "/qa/dir"
REPORT_FOLDER = "/qa/report_folder"


@pytest.fixture(autouse=True)
def draw_plots_mock():
    # No process is started by the report tests: the drawing of the plots
    # is tested in test_plots
    with patch(f"{REPORT}.draw_plots") as draw_plots_mock:
        yield draw_plots_mock


def _field_report(report_folder, field_name):
    ms_prefix = f"ms_{field_name}"
    return os.path.join(
        report_folder,
        ms_prefix,
        "index.html",
    )


def _write_run_metadata(qa_dir, field_names):
    """
    Run metadata of fields with only their measurement set recorded: their
    products are missing, so each section of their report is an error.
    Each field has one MS, with prefix ``ms_<field name>``.
    """
    run_metadata = RunManifest(qa_dir)
    for field_name in field_names:
        run_metadata.add_for_field(
            field_name,
            ManifestSchema.METADATA_SUMMARY.MS,
            f"/data/{field_name}.ms",
            prefix=f"ms_{field_name}",
        )
    run_metadata.to_json()


def test_should_show_sections_in_report_order():
    assert REPORT_SECTIONS == (
        MetadataSection,
        FlaggingStatisticsSection,
        BandpassFitSection,
        CableDelaysSection,
    )


def test_should_have_a_builder_for_every_report_section():
    # A section added to the report without a builder would fail every run
    assert set(REPORT_SECTIONS) <= set(section_registry._builders)


def test_should_write_one_report_per_field(text_files):
    _write_run_metadata(QA_DIR, ["field_a", "field_b"])

    generate_qa_metric(QA_DIR, **THRESHOLDS)

    assert _field_report(QA_DIR, "field_a") in text_files
    assert _field_report(QA_DIR, "field_b") in text_files
    assert os.path.join(QA_DIR, ERROR_REPORT) not in text_files


def test_should_show_missing_products_in_their_sections(text_files):
    # The field has no gaintable or delay table: the
    # report is still written, with an error in each section
    _write_run_metadata(QA_DIR, ["field_a"])

    generate_qa_metric(QA_DIR, title="Test QA Metrics", **THRESHOLDS)

    page = text_files[_field_report(QA_DIR, "field_a")]
    assert "Test QA Metrics" in page
    assert "Source: <strong>field_a</strong>" in page
    for section_type in REPORT_SECTIONS:
        assert f"{section_type.title} of field field_a cannot be built" in page


@patch(BUILD, wraps=section_registry.build)
def test_should_build_report_sections_in_order_for_each_field(build_mock):
    _write_run_metadata(QA_DIR, ["field_a"])

    generate_qa_metric(QA_DIR, **THRESHOLDS)

    built = [args[0] for args, _ in build_mock.call_args_list]
    assert built == list(REPORT_SECTIONS)


def test_should_write_error_report_if_no_run_metadata(text_files):
    with patch(LOGGER) as logger_mock:
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    page = text_files[os.path.join(QA_DIR, ERROR_REPORT)]
    assert f"QA metric report of the INST run in {QA_DIR}" in page
    assert f"No run metadata found in {QA_DIR}" in page
    # The report of the run has no source
    assert "Source:" not in page
    # A run metadata error is expected: logged without its traceback
    logger_mock.warning.assert_called_once()
    assert logger_mock.warning.call_args.kwargs == {"exc_info": False}


def test_should_write_reports_to_report_folder(text_files):
    _write_run_metadata(QA_DIR, ["field_a"])

    generate_qa_metric(QA_DIR, REPORT_FOLDER, **THRESHOLDS)

    assert _field_report(REPORT_FOLDER, "field_a") in text_files


def test_should_write_error_report_to_report_folder(text_files):
    generate_qa_metric(QA_DIR, REPORT_FOLDER, **THRESHOLDS)

    assert os.path.join(REPORT_FOLDER, ERROR_REPORT) in text_files


def test_should_not_overwrite_report_of_a_field_named_null(text_files):
    # A field can be named NULL by upstream errors: its report is its own
    _write_run_metadata(QA_DIR, ["NULL"])

    generate_qa_metric(QA_DIR, **THRESHOLDS)

    page = text_files[_field_report(QA_DIR, "NULL")]
    assert "Source: <strong>NULL</strong>" in page
    assert os.path.join(QA_DIR, ERROR_REPORT) not in text_files


@pytest.mark.parametrize(
    "run_metadata, cause",
    [
        # Truncated, e.g. by a failed write
        ('{"field_a": {', "JSONDecodeError"),
        # A field of an unexpected shape
        ('{"field_a": {"unexpected": 1}}', "TypeError"),
    ],
)
def test_should_write_error_report_if_run_metadata_is_corrupt(
    text_files, run_metadata, cause
):
    text_files[os.path.join(QA_DIR, "run_metadata.json")] = run_metadata

    with patch(LOGGER) as logger_mock:
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    page = text_files[os.path.join(QA_DIR, ERROR_REPORT)]
    assert f"QA metric report of the INST run in {QA_DIR}" in page
    assert f"Caused by {cause}" in page
    # An unexpected error is logged with its traceback, to trace it
    assert logger_mock.warning.call_args.kwargs == {"exc_info": True}


def test_should_report_other_fields_if_one_fails(text_files):
    # A bug in the report of one field is logged, and the other fields are
    # still reported
    _write_run_metadata(QA_DIR, ["field_a", "field_b"])
    metadata_builder = section_registry._builders[MetadataSection]

    def _buggy_metadata_section(field_metadata, **kwargs):
        if field_metadata.field_name == "field_a":
            raise ZeroDivisionError("bug in the computation")
        return metadata_builder(field_metadata, **kwargs)

    with (
        patch.dict(
            section_registry._builders,
            {MetadataSection: _buggy_metadata_section},
        ),
        patch(LOGGER) as logger_mock,
    ):
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    assert _field_report(QA_DIR, "field_a") not in text_files
    assert _field_report(QA_DIR, "field_b") in text_files
    logger_mock.exception.assert_called_once_with(
        "QA metric report of field %s cannot be written", "field_a"
    )


def _failing_bandpass_section(field_metadata, **kwargs):
    return BandpassFitSection(
        columns=[],
        rows=[],
        exit_status="Station s1 fails",
        plots=PlotsSection("Bandpass Plots"),
    )


def test_should_raise_after_writing_reports_if_a_section_has_exit_status(
    text_files,
):
    _write_run_metadata(QA_DIR, ["field_a"])

    with (
        patch.dict(
            section_registry._builders,
            {BandpassFitSection: _failing_bandpass_section},
        ),
        pytest.raises(QAValidationError, match="field_a .* Station s1 fails"),
    ):
        generate_qa_metric(QA_DIR, fail_on_error=True, **THRESHOLDS)

    assert _field_report(QA_DIR, "field_a") in text_files


def test_should_not_raise_on_exit_status_unless_fail_on_error(text_files):
    _write_run_metadata(QA_DIR, ["field_a"])

    with patch.dict(
        section_registry._builders,
        {BandpassFitSection: _failing_bandpass_section},
    ):
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    assert _field_report(QA_DIR, "field_a") in text_files


def test_should_raise_after_writing_reports_if_a_report_cannot_be_written(
    text_files,
):
    # A bug in the report of one field fails the run once the other fields
    # are reported
    _write_run_metadata(QA_DIR, ["field_a", "field_b"])
    metadata_builder = section_registry._builders[MetadataSection]

    def _buggy_metadata_section(field_metadata, **kwargs):
        if field_metadata.field_name == "field_a":
            raise ZeroDivisionError("bug in the computation")
        return metadata_builder(field_metadata, **kwargs)

    with (
        patch.dict(
            section_registry._builders,
            {MetadataSection: _buggy_metadata_section},
        ),
        pytest.raises(
            QAValidationError, match="field_a .* report cannot be written"
        ),
    ):
        generate_qa_metric(QA_DIR, fail_on_error=True, **THRESHOLDS)

    assert _field_report(QA_DIR, "field_b") in text_files


def test_should_raise_after_writing_error_report_if_no_run_metadata(
    text_files,
):
    with pytest.raises(
        RunMetadataError, match=f"No run metadata found in {QA_DIR}"
    ):
        generate_qa_metric(QA_DIR, fail_on_error=True, **THRESHOLDS)

    assert os.path.join(QA_DIR, ERROR_REPORT) in text_files


def test_should_raise_after_writing_error_report_if_no_field_is_recorded(
    text_files,
):
    RunManifest(QA_DIR).to_json()

    with pytest.raises(RunMetadataError, match="No field recorded"):
        generate_qa_metric(QA_DIR, fail_on_error=True, **THRESHOLDS)

    assert os.path.join(QA_DIR, ERROR_REPORT) in text_files


def test_should_write_error_report_if_no_field_is_recorded(text_files):
    # e.g. the run failed before loading data
    RunManifest(QA_DIR).to_json()

    with patch(LOGGER) as logger_mock:
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    page = text_files[os.path.join(QA_DIR, ERROR_REPORT)]
    assert f"QA metric report of the INST run in {QA_DIR}" in page
    assert f"No field recorded in the run metadata of {QA_DIR}" in page
    # The reason is also logged
    (_, logged_error), _ = logger_mock.warning.call_args
    assert str(logged_error) == (
        f"No field recorded in the run metadata of {QA_DIR}"
    )


@patch(BUILD, wraps=section_registry.build)
def test_should_build_sections_with_report_folder_of_their_ms(build_mock):
    _write_run_metadata(QA_DIR, ["field_a", "field_b"])

    generate_qa_metric(QA_DIR, **THRESHOLDS)

    report_folders = {
        (args[1].field_name, kwargs["report_folder"])
        for args, kwargs in build_mock.call_args_list
    }
    assert report_folders == {
        ("field_a", os.path.join(QA_DIR, "ms_field_a")),
        ("field_b", os.path.join(QA_DIR, "ms_field_b")),
    }


def _bandpass_section_with_plots(field_metadata, report_folder, **kwargs):
    src = f"plots/{field_metadata.field_name}/bandpass.png"
    return BandpassFitSection(
        columns=[],
        rows=[],
        plots=PlotsSection(
            "Bandpass Plots", [Plot(report_folder, src, _draw)]
        ),
    )


def _draw(path):
    """Drawing of a plot, never called: the plots are not drawn"""


def test_should_draw_plots_of_every_report_once_every_report_is_written(
    draw_plots_mock,
):
    _write_run_metadata(QA_DIR, ["field_a", "field_b"])
    calls = Mock()
    calls.attach_mock(draw_plots_mock, "draw_plots")

    with (
        patch.dict(
            section_registry._builders,
            {BandpassFitSection: _bandpass_section_with_plots},
        ),
        patch.object(QAMetricReport, "write_report_to_dir") as write_mock,
    ):
        calls.attach_mock(write_mock, "write_report_to_dir")
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    # One pool for the whole run, started once every report is written
    assert [name for name, _, _ in calls.mock_calls] == [
        "write_report_to_dir",
        "write_report_to_dir",
        "draw_plots",
    ]
    # Each plot keeps the report folder of its MS, for its absolute path
    (plots,), _ = draw_plots_mock.call_args
    assert [(plot.path, plot.draw) for plot in plots] == [
        (
            os.path.join(QA_DIR, "ms_field_a", "plots/field_a/bandpass.png"),
            _draw,
        ),
        (
            os.path.join(QA_DIR, "ms_field_b", "plots/field_b/bandpass.png"),
            _draw,
        ),
    ]


def test_should_not_draw_plots_of_a_report_that_cannot_be_written(
    draw_plots_mock,
):
    _write_run_metadata(QA_DIR, ["field_a", "field_b"])
    write_report_to_dir = QAMetricReport.write_report_to_dir

    def _buggy_write(report, report_folder):
        if report.field_name == "field_a":
            raise ZeroDivisionError("bug in the report")
        write_report_to_dir(report, report_folder)

    with (
        patch.dict(
            section_registry._builders,
            {BandpassFitSection: _bandpass_section_with_plots},
        ),
        patch.object(QAMetricReport, "write_report_to_dir", _buggy_write),
    ):
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    (plots,), _ = draw_plots_mock.call_args
    assert [plot.src for plot in plots] == ["plots/field_b/bandpass.png"]


def test_should_raise_after_writing_reports_if_plots_cannot_be_drawn(
    text_files, draw_plots_mock
):
    # e.g. the pool cannot start: a failure of the run, not tied to a field,
    # so it is listed once, as the plots, and no field gets an exit status
    _write_run_metadata(QA_DIR, ["field_a", "field_b"])
    draw_plots_mock.side_effect = OSError("cannot start the pool")

    with (
        patch.dict(
            section_registry._builders,
            {BandpassFitSection: _bandpass_section_with_plots},
        ),
        patch(LOGGER) as logger_mock,
        pytest.raises(QAValidationError) as raised,
    ):
        generate_qa_metric(QA_DIR, fail_on_error=True, **THRESHOLDS)

    failed = [line for line in str(raised.value).splitlines() if line]
    assert failed == [
        "QA metric report of the plots failed with exit status cannot be drawn"
    ]
    logger_mock.exception.assert_called_once_with(
        "QA metric report plots cannot be drawn"
    )
    assert _field_report(QA_DIR, "field_a") in text_files
    assert _field_report(QA_DIR, "field_b") in text_files


def test_should_list_plots_failure_after_the_exit_status_of_each_field(
    draw_plots_mock,
):
    _write_run_metadata(QA_DIR, ["field_a"])
    draw_plots_mock.side_effect = OSError("cannot start the pool")

    with (
        patch.dict(
            section_registry._builders,
            {BandpassFitSection: _failing_bandpass_section},
        ),
        patch(LOGGER),
        pytest.raises(QAValidationError) as raised,
    ):
        generate_qa_metric(QA_DIR, fail_on_error=True, **THRESHOLDS)

    failed = [line for line in str(raised.value).splitlines() if line]
    assert failed == [
        "QA metric report of field field_a failed with exit status "
        "Station s1 fails",
        "QA metric report of the plots failed with exit status "
        "cannot be drawn",
    ]


def test_should_not_raise_if_plots_cannot_be_drawn_unless_fail_on_error(
    text_files, draw_plots_mock
):
    _write_run_metadata(QA_DIR, ["field_a"])
    draw_plots_mock.side_effect = TypeError("cannot pickle")

    with (
        patch.dict(
            section_registry._builders,
            {BandpassFitSection: _bandpass_section_with_plots},
        ),
        patch(LOGGER),
    ):
        generate_qa_metric(QA_DIR, **THRESHOLDS)

    assert _field_report(QA_DIR, "field_a") in text_files
