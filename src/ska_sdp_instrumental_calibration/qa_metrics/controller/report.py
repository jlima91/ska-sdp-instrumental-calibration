import logging
import os

from ..exceptions import QAReportException, QAValidationError, RunMetadataError
from ..repository.run_manifest import RunManifest
from ..service.field_service import get_fields_per_ms
from ..view.qa_metric_report import QAMetricReport
from ..view.sections import (
    BandpassFitSection,
    CableDelaysSection,
    ErrorSection,
    FlaggingStatisticsSection,
    MetadataSection,
)
from .sections import section_registry

logger = logging.getLogger(__name__)

REPORT_SECTIONS = (
    MetadataSection,
    FlaggingStatisticsSection,
    BandpassFitSection,
    CableDelaysSection,
)

PLOTS_DIR = "plots"


def generate_qa_metric(
    qa_dir: str,
    report_folder: str = None,
    title: str = "Bandpass QA Metrics",
    **kwargs,
):
    """
    Write the QA metric HTML reports of an INST run, one per field, from
    its run metadata.

    Each field report, ``<qa_dir>/inst-<field-name>-qa-metric.html``, has
    the sections of ``REPORT_SECTIONS``, in that order. A section whose
    products are missing or unreadable shows its error instead of its
    content.

    If the run metadata cannot be loaded or records no field, a single
    error report of the run, ``<qa_dir>/inst-qa-metric.html``, is written
    instead. If a field report fails with an unexpected error, i.e. a bug,
    the error is logged with its traceback, no report is written for that
    field, and the other fields are still reported.

    Parameters
    ----------
    qa_dir : str
        QA directory of the INST run, with its ``run_metadata.json``: the
        logs directory of the latest INST run in the SDM, or the output
        directory.
    report_folder : str, optional
        Directory the reports are written to, with their plots in
        ``plots/<field-name>_<ms-prefix>/``, so it can be shipped on its
        own. The QA directory if not given.
    title : str, optional
        Page title of the reports.
    """
    if report_folder is None:
        report_folder = qa_dir
    exit_status: dict[str, list] = {}
    try:
        run_metadata = RunManifest.initialize(qa_dir)
        if not run_metadata.field_metadata:
            raise RunMetadataError(
                f"No field recorded in the run metadata of {qa_dir}"
            )

    except Exception as error:  # pylint: disable=broad-exception-caught
        logger.warning(
            "%s", error, exc_info=not isinstance(error, RunMetadataError)
        )

        report_error = QAReportException(
            f"QA metric report of the INST run in {qa_dir} cannot be built",
            cause=error,
        )

        QAMetricReport(title).add_section(
            ErrorSection("Run metadata", report_error)
        ).write_report_to_dir(report_folder)

        return

    for ms_prefix, field_metadata in get_fields_per_ms(run_metadata).items():
        ms_report_folder = os.path.join(report_folder, f"{ms_prefix}")
        try:
            report = (
                QAMetricReport(title)
                .add_field_name(field_metadata.field_name)
                .add_ms_prefix(ms_prefix)
            )

            for section in REPORT_SECTIONS:
                report_section = section_registry.build(
                    section,
                    field_metadata,
                    report_folder=ms_report_folder,
                    **kwargs,
                )
                report.add_section(report_section)
                if report_section.exit_status is not None:
                    exit_status.setdefault(
                        field_metadata.field_name, []
                    ).append(report_section.exit_status)

            report.write_report_to_dir(ms_report_folder)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception(
                "QA metric report of field %s cannot be written",
                field_metadata.field_name,
            )

    if exit_status:
        messages = ""
        for field_name, statuses in exit_status.items():
            reason = "; ".join([status for status in statuses])
            messages += (
                "\nQA metric report of field %s failed with exit status %s"
                % (field_name, reason)
            )
            logger.error(
                "QA metric report of field %s failed with exit status %s",
                field_name,
                reason,
            )
            logger.error(messages)
        raise QAValidationError(messages)
