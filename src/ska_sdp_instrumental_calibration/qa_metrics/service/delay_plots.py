"""
Delay plots of each measurement set of a field, drawn as INST draws them,
with the plot code copied to :mod:`.plotting`, and saved as INST names
them, ``delay*.png``, to the plots directory of their report.

To add a kind of delay plot, write its ``<name>_plot`` drawing here and
add it to the plots of the cable delays section in
:mod:`..controller.sections`.
"""

import numpy as np

from ..exceptions import RunMetadataError
from ..repository import metadata as repository
from ..repository.delaytable import get_delaytable_paths, read_delaytable
from ..repository.field_metadata import FieldMetadata
from ..repository.gaintable import get_delay_gaintable_paths, read_gaintable
from ..repository.refant import get_delay_refant
from .plotting.gaintable_frequency import (
    _BANDPASS_PLOTS__,
    PlotGaintableFrequency,
)
from .plotting.station_delays import plot_station_delays


def delay_gain_phase_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the phase of the delay corrections of the gains of each station
    against frequency, referenced to the delay refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the delay refant and the
        delay gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the delay refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_delay_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.GAINS,
        True,
        path,
        figure_title="Delay",
    )


def delay_gain_amp_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the amplitude of the delay corrections of the gains of each
    station against frequency, referenced to the delay refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the delay refant and the
        delay gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the delay refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_delay_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.GAINS,
        False,
        path,
        figure_title="Delay",
    )


def delay_leakage_phase_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the phase of the delay corrections of the leakages of each
    station against frequency, referenced to the delay refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the delay refant and the
        delay gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the delay refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_delay_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.LEAKAGES,
        True,
        path,
        figure_title="Delay",
    )


def delay_leakage_amp_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the amplitude of the delay corrections of the leakages of each
    station against frequency, referenced to the delay refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the delay refant and the
        delay gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the delay refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_delay_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.LEAKAGES,
        False,
        path,
        figure_title="Delay",
    )


def station_delays_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the delay of each station of a measurement set against its
    position and its name, per polarisation.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its station positions and the
        delay table.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the station positions are not recorded, the delay table is not
        recorded or cannot be read, or a station of the delay table has
        no position.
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

    plot_station_delays(delaytable, station_np, path)


def _read_delay_gaintable(field_metadata: FieldMetadata):
    """
    Read the delay gaintable of a field, with its delay refant.

    Raises
    ------
    RunMetadataError
        If the delay refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable = read_gaintable(get_delay_gaintable_paths(field_metadata))

    refant = get_delay_refant(field_metadata)
    if refant is None:
        raise RunMetadataError(
            "No reference antenna recorded for field in delay calibration"
        )

    return gaintable, refant
