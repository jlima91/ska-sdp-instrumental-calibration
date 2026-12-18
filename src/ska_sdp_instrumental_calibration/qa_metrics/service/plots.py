"""
Plots of the measurement sets of a field, drawn as INST draws them to the
plots directory of their report, given by the report: the generic drawing
of the plots of a section, used by the plot services of each section,
e.g. :mod:`.delay_plots`.

A section declares its kinds of plot as a list of ``draw_ms_plots``
functions: each takes the run metadata of the field and the plots
directory, looks up and reads its input products through
:mod:`..repository`, e.g. its delay table, draws its plots to the plots
directory and returns their paths. To add the plots of a section, write a
``<part>_plots`` service module with its drawings, and draw them with
:func:`draw_uv_plot`.

The plots of the report sections are drawn in parallel, one process per
plot, by :func:`draw_plots`.
"""

import logging
import multiprocessing
import os
import traceback
from typing import Callable

from ..exceptions import RunMetadataError
from ..repository.field_metadata import FieldMetadata

logger = logging.getLogger(__name__)

InputPathLookup = Callable[[FieldMetadata], dict[str, str]]

MSPlotDrawer = Callable[[FieldMetadata, str, str], list[str]]

Plotter = Callable[[FieldMetadata, str], None]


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


def draw_uv_plot(
    field_metadata: FieldMetadata,
    plot_kinds: list[MSPlotDrawer],
    report_folder: str,
) -> list[str]:
    """
    Draw each kind of plot for each measurement set of a field.

    Each kind of plot is drawn on its own, so one that cannot be drawn
    leaves out only its plots: its error is collected, and
    all errors are logged together once every plot is tried. Errors other
    than a missing or unreadable input are bugs, logged with their
    traceback. No error is raised, so plots never fail their section.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field.
    plot_kinds : list[MSPlotDrawer]
        ``draw_ms_plots`` of each kind of plot, called with the run
        metadata of the field and the plots directory.
    report_folder : str
        Report folder of the measurement set; the plots are saved in its
        plots directory, see :func:`get_plot_dir`.

    Returns
    -------
    list[str]
        Paths of the drawn plots, as written. The report makes them
        relative to the page that shows them.
    """
    plot_paths: list[str] = []
    errors: list[str] = []

    plots_dir = get_plot_dir(report_folder, field_metadata)

    for draw_ms_plots in plot_kinds:

        try:
            plot_paths.extend(draw_ms_plots(field_metadata, plots_dir))
        except RunMetadataError as error:
            errors.append(
                f"{draw_ms_plots.__name__} of field "
                f"{field_metadata.field_name}: {error}"
            )
        except Exception:
            errors.append(
                f"{draw_ms_plots.__name__} of field "
                f"{field_metadata.field_name}: {traceback.format_exc()}"
            )

    if errors:
        logger.warning(
            "Plots of field %s not drawn:\n%s",
            field_metadata.field_name,
            "\n".join(errors),
        )

    return plot_paths


def _run_plotter(path: str, plotter: Plotter, field_metadata: FieldMetadata):
    """
    Draw one plot of a field to ``path``, in a process of
    :func:`draw_plots`.

    As INST's ``@safe`` plots, an error is logged and never raised, so a
    plot that cannot be drawn leaves out only itself: a missing or
    unreadable input is logged as a warning, any other error, a bug, with
    its traceback.

    Parameters
    ----------
    path : str
        Path to save the plot to.
    plotter : Plotter
        Drawing of the plot, ``plotter(field_metadata, path)``.
    field_metadata : FieldMetadata
        Run metadata of the field, with the input of the plot.
    """
    try:
        plotter(field_metadata, path)
    except RunMetadataError as error:
        logger.warning(
            "Plot %s of field %s not drawn: %s",
            path,
            field_metadata.field_name,
            error,
        )
    except Exception:
        logger.exception(
            "Plot %s of field %s not drawn", path, field_metadata.field_name
        )


def draw_plots(
    field_metadata: FieldMetadata,
    plots: list[tuple[str, Plotter]],
    report_folder: str,
):
    """
    Draw plots of a field in parallel, one process per plot, up to one per
    CPU, and wait for every plot.

    Each plot is drawn by :func:`_run_plotter`, so a plot that cannot be drawn
    is logged and left out, and never stops the others.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the input of the plots.
    plots : list[tuple[str, Plotter]]
        ``(path, plotter)`` of each plot: where it is saved, relative to
        ``report_folder``, and its drawing, ``plotter(field_metadata,
        path)``, e.g. ``report.plots``.
    report_folder : str
        Report folder of the measurement set.

    Raises
    ------
    Exception
        An error :func:`_run_plotter` cannot catch, e.g. a plotter that
        cannot be sent to its process.
    """
    if not plots:
        return

    with multiprocessing.Pool(
        processes=min(len(plots), os.cpu_count() or 1)
    ) as pool:
        pool.starmap(
            _run_plotter,
            [
                (os.path.join(report_folder, path), plotter, field_metadata)
                for path, plotter in plots
            ],
        )
