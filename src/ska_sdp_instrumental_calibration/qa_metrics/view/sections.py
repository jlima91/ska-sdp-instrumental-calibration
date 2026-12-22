"""
View models of the sections of the QA metric report: the data needed to
draw a section, built by the builders of :mod:`..controller.sections` and
drawn by QAMetricReport.

Each section type draws with its own template, a class variable, so it is
never passed in. Sections with a fixed title set it as a default left out of
``__init__``; the others take it as their first argument.

A section with a plots page is a :class:`TableSection`; the other sections
have no ``plots`` attribute.
"""

from dataclasses import dataclass, field
from typing import ClassVar

from ..domain.metadata import (
    FileInformation,
    ObservationParameters,
    StationConfiguration,
)
from ..domain.plots import Plot
from ..exceptions import QAReportException
from .tables import Column, ColumnGroup


@dataclass
class PlotsSection:
    """
    Plots of a section, shown on their own page, opened by the plots
    button of that section.

    Parameters
    ----------
    title : str
        Header of the plots page, e.g. ``Delay Plots``.
    plots : list[Plot]
        Plots shown on the page, by their path relative to the report
        folder, ``Plot.src``.
    """

    template: ClassVar[str] = "qa_metric_plots.html"
    title: str
    plots: list[Plot] = field(default_factory=list)

    @property
    def page_name(self) -> str:
        """
        File name of the plots page.

        Returns
        -------
        str
            Title in lower case with dashes, e.g. ``delay-plots.html``.
        """
        return f"{self.title.lower().replace(' ', '-')}.html"


@dataclass
class Section:
    """
    A collapsible section of the QA metric report.

    Attributes
    ----------
    title : str
        Header of the section. Set by each subclass, either as a fixed
        default or as an ``__init__`` argument.
    template : str
        Template that draws the content of the section. Class variable of
        each subclass.
    exit_status : str or None
        Why the section fails QA, e.g. a station below a threshold. None
        if it passes. Set only by the sections that take it as an
        ``__init__`` argument, e.g. BandpassFitSection.
    """

    title: str = field(init=False)
    template: ClassVar[str]
    exit_status: str | None = field(init=False, default=None)


@dataclass
class ErrorSection(Section):
    """
    A section that could not be built, shown with its error.

    Parameters
    ----------
    title : str
        Title of the section that could not be built.
    error : QAReportException
        Why the section could not be built.
    """

    template: ClassVar[str] = "sections/error_template.html"
    title: str = field(init=True)
    error: QAReportException


@dataclass
class MetadataSection(Section):
    """
    Metadata summary of a field.

    Parameters
    ----------
    file_information : FileInformation
        Measurement sets of the field and output folder of the run.
    observation_parameters : ObservationParameters
        Observation parameters of the field.
    station_configuration : StationConfiguration
        Stations of the field.
    uv_coverage_plots : list[str]
        Paths of the UV coverage plot, relative to the report folder,
        shown next to the stations. Empty if it could not be drawn.
    """

    title: str = field(default="Metadata summary", init=False)
    template: ClassVar[str] = "sections/metadata.html"
    file_information: FileInformation
    observation_parameters: ObservationParameters
    station_configuration: StationConfiguration
    uv_coverage_plots: list[str] = field(default_factory=list)


@dataclass
class TableSection(Section):
    """
    A section with a sortable, paginated table, and a plots page linked by
    a button on the section.

    The report shows the button and writes the plots page of each
    TableSection, and lists its plots in :attr:`.QAMetricReport.plots`, for
    :func:`.report.generate_qa_metric` to draw. Templates test it with
    ``section.plots is defined``, as the other sections have no ``plots``.

    Parameters
    ----------
    title : str
        Header of the section.
    columns : list[Column | ColumnGroup]
        Columns of the table.
    rows : list[dict], optional
        Rows of the table.
    item_name : str, optional
        Name of the rows, shown in the pagination. Defaults to
        ``stations``.
    plots : PlotsSection
        Plots page of the section. Keyword only, so it can be required
        after the fields with defaults.
    """

    template: ClassVar[str] = "sections/table.html"
    title: str = field(init=True)
    columns: list[Column | ColumnGroup] = field(default_factory=list)
    rows: list[dict] | None = None
    item_name: str = "stations"
    plots: PlotsSection = field(kw_only=True)


@dataclass
class FlaggingStatisticsSection(TableSection):
    """
    Flagging statistics table, with the totals over all stations.

    Parameters
    ----------
    columns : list[Column | ColumnGroup]
        Columns of the table.
    rows : list[dict], optional
        Rows of the table.
    item_name : str, optional
        Name of the rows, shown in the pagination. Defaults to
        ``stations``.
    plots : PlotsSection
        Gain flagging plots of the measurement set.
    totals : dict[str, float | None], optional
        ``flagged_before`` and ``flagged_after`` average percentage.
    """

    title: str = field(default="Flagging Statistics", init=False)
    template: ClassVar[str] = "sections/flagging_statistics.html"
    totals: dict[str, float | None] | None = None


@dataclass
class CableDelaysSection(TableSection):
    """
    Cable delays table: the X and Y delay of each station.

    Parameters
    ----------
    columns : list[Column | ColumnGroup]
        Columns of the table.
    rows : list[dict], optional
        Rows of the table.
    item_name : str, optional
        Name of the rows, shown in the pagination. Defaults to
        ``stations``.
    plots : PlotsSection
        Delay plots of the measurement set.
    """

    title: str = field(default="Cable Delays", init=False)


@dataclass
class BandpassFitSection(TableSection):
    """
    Bandpass fit table: the phase and gain amplitude fit quality of each
    station in X and Y polarisation.

    Parameters
    ----------
    columns : list[Column | ColumnGroup]
        Columns of the table.
    rows : list[dict], optional
        Rows of the table.
    item_name : str, optional
        Name of the rows, shown in the pagination. Defaults to
        ``stations``.
    plots : PlotsSection
        Bandpass plots of the measurement set.
    exit_status : str, optional
        Why the field fails QA, e.g. a station below a fit quality
        threshold. None if it passes.
    """

    title: str = field(default="Bandpass Fit Metric", init=False)
    exit_status: str | None = field(init=True, default=None)


@dataclass
class InstLogsSection(Section):
    """
    Logs of the INST run, shown as written to its log file.

    Parameters
    ----------
    lines : list[str]
        Lines of the log file of the run.
    """

    title: str = field(default="INST Logs", init=False)
    template: ClassVar[str] = "sections/inst_logs.html"
    lines: list[str]
