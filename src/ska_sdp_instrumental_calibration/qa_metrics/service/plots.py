"""
Plots of the measurement sets of a field, drawn as INST draws them to the
plots directory of their report, given by the report: the generic drawing
of the plots of a section, used by the plot services of each section,
e.g. :mod:`.delay_plots`.

The plots shown on the plots pages of the report sections are drawn
apart from the reports: :func:`.report.generate_qa_metric` collects the
:class:`..domain.plots.Plot` of each plot of every report of a run, and
:func:`draw_plots` draws them together in one pool, one process per CPU
the process may run on.
"""

import logging
import multiprocessing
import os

from ..domain.plots import Plot
from ..exceptions import RunMetadataError
from ..repository.field_metadata import FieldMetadata

logger = logging.getLogger(__name__)


def get_plot_dir(report_folder: str, field_metadata: FieldMetadata) -> str:
    """
    Get the plots directory of a field in a report folder,
    ``<report_folder>/plots/<field-name>``, created if missing.

    Parameters
    ----------
    report_folder : str
        Report folder of the measurement set.
    field_metadata : FieldMetadata
        Run metadata of the field.

    Returns
    -------
    str
        Path of the plots directory.
    """
    plots_dir = os.path.join(
        report_folder,
        "plots",
        f"{field_metadata.field_name}",
    )
    os.makedirs(plots_dir, exist_ok=True)
    return plots_dir


def _run_plotter(plot: Plot):
    """
    Draw one plot to its path, in a process of :func:`draw_plots`:
    ``plot.draw(plot.path)``.

    As INST's ``@safe`` plots, an error is logged and never raised, so a
    plot that cannot be drawn leaves out only itself: a missing or
    unreadable input is logged as a warning, any other error, a bug, with
    its traceback. The path of the plot names its field, e.g.
    ``plots/<field-name>/``.

    Parameters
    ----------
    plot : Plot
        The plot to draw.
    """
    try:
        plot.draw(plot.path)
    except RunMetadataError as error:
        logger.warning("Plot %s not drawn: %s", plot.path, error)
    except Exception:
        logger.exception("Plot %s not drawn", plot.path)


def draw_plots(plots: list[Plot]):
    """
    Draw plots in parallel, in one process per CPU this process may run
    on, and wait for every plot. No process is started without plots.

    The CPUs are those of the process affinity, ``os.sched_getaffinity``,
    e.g. as limited by SLURM or a container, rather than every CPU of the
    node. ``os.sched_getaffinity`` is only available on Linux. The plots of
    every measurement set of a run are drawn together, so one pool is used
    for the whole run and every CPU is kept busy.

    Each plot is drawn by :func:`_run_plotter`, so a plot that cannot be drawn
    is logged and left out, and never stops the others.

    Parameters
    ----------
    plots : list[Plot]
        Plots to draw, e.g. of every report of a run, collected by
        :func:`.report.generate_qa_metric`.

    Raises
    ------
    Exception
        An error :func:`_run_plotter` cannot catch, as it is raised before
        the plot is drawn, e.g. a plotter that cannot be pickled to be sent
        to its process.
    """
    if not plots:
        return

    # os.cpu_count() counts every CPU of the node, even those the job may
    # not use, e.g. under SLURM --cpus-per-task
    with multiprocessing.Pool(processes=len(os.sched_getaffinity(0))) as pool:
        pool.map(_run_plotter, plots)
