"""
Plots of the metadata summary of a field, drawn from its run metadata to
the plots directory of its report, and shown next to its array
configuration: its UV coverage.

The metadata plot is drawn while its report is built, not in the pool of
:func:`.plots.draw_plots`: it is cheap, and the metadata section needs to
know whether it was drawn.
"""

import os

import numpy as np

from ..exceptions import RunMetadataError
from ..repository import metadata as repository
from ..repository.field_metadata import FieldMetadata
from .plots import get_plot_dir
from .plotting.uv_coverage import plot_uv_coverage
from .uv_coverage import get_uv_coverage

_METADATA_PLOT_NAME = "metadata"


def get_metadata_plot(
    field_metadata: FieldMetadata, report_folder: str
) -> str:
    """
    Draw the UV coverage plot of a field.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its station positions, timestamps
        and phase centre.
    report_folder : str
        Report folder of the measurement set; the plot is saved in its
        plots directory, see :func:`.plots.get_plot_dir`.

    Returns
    -------
    str
        Path of the drawn plot, as written.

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

    # Created only once the plot can be drawn, so a field without its
    # metadata leaves no empty plots directory
    plots_dir = get_plot_dir(report_folder, field_metadata)
    return plot_uv_coverage(
        uv_coverage, os.path.join(plots_dir, _METADATA_PLOT_NAME)
    )
