"""
Generation of the QA metric reports of an INST run: one report per
measurement set of each field, built from the run metadata.
"""

import logging
import multiprocessing
import os

from ..exceptions import QAReportException, QAValidationError, RunMetadataError
from ..repository.run_manifest import RunManifest
from ..service.field_service import get_fields_per_ms
from ..service.plots import draw_plots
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
    report_folder: os.PathLike | None = None,
    title: str = "Bandpass QA Metrics",
    fail_on_error: bool = False,
    **kwargs,
):
    """
    Write the QA metric HTML reports of an INST run, one per measurement
    set of each field, from its run metadata.

    Each report, ``<report_folder>/<ms-prefix>/index.html``, has the
    sections of ``REPORT_SECTIONS``, in that order. A section whose
    products are missing or unreadable shows its error instead of its
    content.

    If the run metadata cannot be loaded or records no field, a single
    error report of the run, ``<report_folder>/index.html``, is written
    instead. If a report fails with an unexpected error, i.e. a bug, the
    error is logged with its traceback, that report is not written, and
    the other measurement sets are still reported.

    Parameters
    ----------
    qa_dir : str
        QA directory of the INST run, with its ``run_metadata.json``: the
        logs directory of the latest INST run in the SDM, or the output
        directory.
    report_folder : str, optional
        Directory the reports are written to, with their plots in
        ``<ms-prefix>/plots/<field-name>/``, so it can be shipped on its
        own. The QA directory if not given.
    title : str, optional
        Page title of the reports.
    fail_on_error : bool, optional
        Raise on errors, so the caller can exit with a non zero status.
        If False, errors are only logged and shown in the reports.
    **kwargs
        Keyword arguments passed on to the section builders: must include
        ``phase_fit_threshold`` and ``gain_fit_threshold``, see
        :func:`.sections.bandpass_fit_section`.

    Raises
    ------
    Exception
        If ``fail_on_error`` and the run metadata cannot be loaded or
        records no field, raised once the error report is written.
    QAValidationError
        If ``fail_on_error`` and a section of a field has an exit status,
        i.e. fails QA, or a report cannot be written, raised once every
        report is written.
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

    except Exception as error:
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

        if fail_on_error:
            raise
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

            plots_process = multiprocessing.Process(
                target=draw_plots,
                args=(field_metadata, report.plots, ms_report_folder),
            )
            plots_process.start()
            report.write_report_to_dir(ms_report_folder)
            plots_process.join()
        except Exception:
            logger.exception(
                "QA metric report of field %s cannot be written",
                field_metadata.field_name,
            )
            exit_status.setdefault(field_metadata.field_name, []).append(
                "report cannot be written"
            )

    if exit_status and fail_on_error:
        messages = ""
        for field_name, statuses in exit_status.items():
            reason = "; ".join([status for status in statuses])
            messages += (
                "\nQA metric report of field %s failed with exit status %s"
                % (field_name, reason)
            )
        logger.error(messages)
        raise QAValidationError(messages)
