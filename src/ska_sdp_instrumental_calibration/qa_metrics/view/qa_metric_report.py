import logging
import os

import jinja2

from .sections import PlotsSection, Section

logger = logging.getLogger(__name__)

# Templates live in the templates folder of this view package. Its name is
# taken from __name__, a str, rather than __package__, typed str | None
template_env = jinja2.Environment(
    loader=jinja2.PackageLoader(__name__.rpartition(".")[0]),
    autoescape=jinja2.select_autoescape(),
)


class QAMetricReport:
    """
    Builder of the QA metric HTML report of one field. Sections are shown
    in the order they are added.

    A section whose input is missing shows an error message instead of its
    content.

    Without a field name, e.g. for the error report of a run whose fields
    cannot be reported, the report is of the whole run: it shows no source
    and is written without a field name in its file name.

    Parameters
    ----------
    title : str
        Page title.
    """

    def __init__(self, title: str):
        self.title = title
        self.sections: list[Section] = []

        # None rather than a placeholder name, which a real field could
        # have: the report of the run then cannot overwrite a field report
        self.field_name: str | None = None

    def add_field_name(self, field_name: str):
        """
        Set the field of the report, shown as its source and used in its
        file name. Returns the report, for chaining.
        """
        self.field_name = field_name
        return self

    def add_ms_prefix(self, ms_prefix: str):
        """
        Set the MS prefix of the report, used in its file name so each MS
        of a field gets its own report. Returns the report, for chaining.
        """
        self.ms_prefix = ms_prefix
        return self

    def add_section(self, section_data: Section):
        """
        Append a section, shown after the sections added before it.
        Returns the report, for chaining.
        """
        self.sections.append(section_data)
        return self

    @property
    def file_name(self) -> str:
        """
        File name of the report: ``inst-<field-name>_<ms-prefix>-qa-metric
        .html``, or ``inst-qa-metric.html`` without a field name.
        """
        return (
            "inst-qa-metric.html"
            if self.field_name is None
            else f"inst-{self.field_name}_{self.ms_prefix}-qa-metric.html"
        )

    def write_main_report(self, report_folder: str):
        html = template_env.get_template("qa_metric.html").render(
            title=self.title,
            field_name=self.field_name,
            sections=self.sections,
        )
        self._write_to_disk(report_folder, self.file_name, html)

    def write_plots_page(self, plots: PlotsSection, report_folder: str):
        html = template_env.get_template(plots.template).render(
            title=plots.title,
            field_name=self.field_name,
            report_page=self.file_name,
            plots=[
                os.path.relpath(plot, report_folder) for plot in plots.plots
            ],
        )
        self._write_to_disk(report_folder, plots.page_name, html)

    def write_report_to_dir(self, report_folder: str):
        """
        Write the report and the plots pages of its sections to
        ``report_folder``, created if missing: the report of a measurement
        set to ``inst-<field-name>_<ms-prefix>-qa-metric.html``, or the
        report of the whole run, without a field name, to
        ``inst-qa-metric.html``.

        Each section with plots gets a page of its own next to the report,
        named after the title of its plots, e.g. ``delay-plots.html`` for
        ``Delay Plots``, opened by the Plots button of the section and with
        a button back to the report. A section without plots gets no page.

        The plots are shown by their path relative to ``report_folder``, so
        the folder can be copied or moved with the plots saved in it.

        Parameters
        ----------
        report_folder : str
            Directory to write the report and its plots pages to: the report
            folder of the measurement set, with its plots saved in it.
        """
        os.makedirs(report_folder, exist_ok=True)
        self.write_main_report(report_folder)
        for section in self.sections:
            if section.plots is not None:
                self.write_plots_page(section.plots, report_folder)

    def _write_to_disk(self, output_dir: str, file_name: str, html: str):
        """Write a page of the report to ``<output_dir>/<file_name>``."""
        page_path = os.path.join(output_dir, file_name)
        with open(page_path, "w", encoding="utf-8") as page_file:
            page_file.write(html)

        logger.info("QA metric written to %s", page_path)
