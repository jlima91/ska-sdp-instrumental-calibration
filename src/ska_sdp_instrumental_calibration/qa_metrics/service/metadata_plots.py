"""
Plots of the metadata summary of a field, drawn from its run metadata to
the plots directory of its report, and shown next to its array
configuration: its UV coverage.

To add a metadata plot, write its ``_<name>_plot`` drawing here and add it
to the plot kinds drawn by :func:`get_metadata_plots` (see :mod:`.plots`).
"""

import os

import numpy as np

from ..exceptions import RunMetadataError
from ..repository import metadata as repository
from ..repository.field_metadata import FieldMetadata
from .plots import draw_uv_plot
from .plotting.uv_coverage import plot_uv_coverage
from .uv_coverage import get_uv_coverage

_METADATA_PLOT_NAME = "metadata"


def get_metadata_plots(
    field_metadata: FieldMetadata, report_folder: str
) -> list[str]:
    """
    Draw the metadata plots of a field.

    A plot that cannot be drawn is logged and left out: see
    :func:`.plots.draw_uv_plot`.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its station positions, timestamps
        and phase centre.
    report_folder : str
        Report folder of the measurement set; the plots are saved in its
        plots directory.

    Returns
    -------
    list[str]
        Paths of the drawn plots, as written.
    """
    return draw_uv_plot(field_metadata, [_uv_coverage_plot], report_folder)


def _uv_coverage_plot(
    field_metadata: FieldMetadata, plots_dir: str
) -> list[str]:
    """
    Draw the UV coverage of a field.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its station positions, timestamps
        and phase centre.
    plots_dir : str
        Directory to save the plot to.

    Returns
    -------
    list[str]
        Path of the saved plot.

    Raises
    ------
    RunMetadataError
        If the station positions, timestamps or phase centre are not
        recorded.
    """
    station_xyz = repository.get_station_xyz(field_metadata)
    timestamps = repository.get_timestamps(field_metadata)
    phase_centre = repository.get_phase_centre(field_metadata)
    if station_xyz is None or timestamps is None or phase_centre is None:
        raise RunMetadataError(
            "No station positions, timestamps or phase centre recorded for "
            f"field {field_metadata.field_name}"
        )

    uv_coverage = get_uv_coverage(
        np.array(list(station_xyz.values())),
        np.concatenate(timestamps),
        phase_centre["ra"],
        phase_centre["dec"],
    )

    return [
        plot_uv_coverage(
            uv_coverage, os.path.join(plots_dir, _METADATA_PLOT_NAME)
        )
    ]
