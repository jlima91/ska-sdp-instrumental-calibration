"""
Delay plots of each measurement set of a field, drawn as INST draws them,
with the plot code copied to :mod:`.plotting`, and saved as INST names
them, ``delay-*.png``, to the plots directory of their report.

``DELAY_PLOTS`` declares the kinds of delay plot, as
``(get_input_path_per_ms, draw_ms_plots)`` pairs (see :mod:`.plots`). To
add a kind of delay plot, write its ``_<name>_plot`` drawing of one
measurement set here and add it to ``DELAY_PLOTS``.
"""

import os

import numpy as np

from ..exceptions import RunMetadataError
from ..repository import metadata as repository
from ..repository.delaytable import get_delaytable_paths, read_delaytable
from ..repository.field_metadata import FieldMetadata
from ..repository.gaintable import get_delay_gaintable_paths, read_gaintable
from ..repository.refant import get_delay_refant
from .plots import draw_plots
from .plotting.gaintable_frequency import PlotGaintableFrequency
from .plotting.station_delays import plot_station_delays

_DELAY_PLOT_NAME = "delay"


def get_delay_plots(
    field_metadata: FieldMetadata, report_folder: str
) -> list[str]:
    """
    Draw the delay plots of each measurement set of a field.

    A plot that cannot be drawn is logged and left out: see
    :func:`.plots.draw_plots`.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the delay refant, the station
        positions, and the delay gaintable and delay table of each of its
        measurement sets.
    plots_dir : str
        Directory to save the plots to, in the report folder.

    Returns
    -------
    list[str]
        Paths of the drawn plots, as written.
    """
    return draw_plots(
        field_metadata,
        [_delay_gain_plots, _station_delays_plot],
        report_folder,
    )


def _delay_gain_plots(
    field_metadata: FieldMetadata, plots_dir: str
) -> list[str]:
    """
    Draw the delay corrections of each station of a measurement set: gain
    amplitude and phase against frequency, of the parallel and the cross
    polarisations, referenced to the delay refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the delay refant.
    gaintable_path : str
        Delay gaintable of the measurement set.
    plots_dir : str
        Directory to save the plots to.

    Returns
    -------
    list[str]
        Paths of the saved plots.

    Raises
    ------
    RunMetadataError
        If the delay refant is not recorded or the gaintable cannot be
        read.
    """
    gaintable = read_gaintable(get_delay_gaintable_paths(field_metadata))

    refant = get_delay_refant(field_metadata)
    if refant is None:
        raise RunMetadataError(
            "No reference antenna recorded for field in delay calibration"
        )

    return PlotGaintableFrequency(
        path_prefix=os.path.join(plots_dir, _DELAY_PLOT_NAME), refant=refant
    ).plot(gaintable, figure_title="Delay")


def _station_delays_plot(
    field_metadata: FieldMetadata, plots_dir: str
) -> list[str]:
    """
    Draw the delay of each station of a measurement set against its
    position and its name, per polarisation.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its station positions.
    plots_dir : str
        Directory to save the plot to.

    Returns
    -------
    list[str]
        Path of the saved plot.

    Raises
    ------
    RunMetadataError
        If the station positions are not recorded, the delay table cannot
        be read, or a station of the delay table has no position.
    """
    delaytable = read_delaytable(get_delaytable_paths(field_metadata))
    station_xyz = repository.get_station_xyz(field_metadata)

    if station_xyz is None:
        raise RunMetadataError(
            f"No station position record for field {field_metadata.field_name}"
        )

    station_names = delaytable.antenna_name.data.tolist()

    missing = [name for name in station_names if name not in station_xyz]
    if missing:
        raise RunMetadataError(f"No position recorded for stations {missing}")

    station_np = np.array([station_xyz[name] for name in station_names])

    return [
        plot_station_delays(
            delaytable,
            station_np,
            os.path.join(plots_dir, _DELAY_PLOT_NAME),
        )
    ]
