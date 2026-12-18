"""
Bandpass plots of each measurement set of a field, drawn as INST draws
them, with the plot code copied to :mod:`.plotting`, and saved as INST
names them, ``bandpass-*.png``, to the plots directory of their report.

To add a kind of bandpass plot, write its ``bandpass_<name>_plot`` drawing
here and add it to the plots of the bandpass fit section in
:mod:`..controller.sections`.
"""

from ..exceptions import RunMetadataError
from ..repository.field_metadata import FieldMetadata
from ..repository.gaintable import get_bandpass_gaintable_paths, read_gaintable
from ..repository.refant import get_bandpass_refant
from .plotting.gaintable_frequency import (
    _BANDPASS_PLOTS__,
    PlotGaintableFrequency,
)


def bandpass_all_stations_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the bandpass gain amplitude of all stations together against
    frequency, referenced to the bandpass refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the bandpass refant and the
        bandpass gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the bandpass refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_bandpass_gaintable(field_metadata)

    plotter = PlotGaintableFrequency(refant=refant)
    plotter._plot_all_stations(
        plotter._prepare_gaintable(gaintable, _BANDPASS_PLOTS__.GAINS.sols),
        path,
    )


def bandpass_gain_phase_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the phase of the bandpass gains of each station against
    frequency, referenced to the bandpass refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the bandpass refant and the
        bandpass gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the bandpass refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_bandpass_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.GAINS,
        True,
        path,
        figure_title="Bandpass",
    )


def bandpass_gain_amp_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the amplitude of the bandpass gains of each station against
    frequency, referenced to the bandpass refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the bandpass refant and the
        bandpass gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the bandpass refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_bandpass_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.GAINS,
        False,
        path,
        figure_title="Bandpass",
    )


def bandpass_leakage_phase_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the phase of the bandpass leakages of each station against
    frequency, referenced to the bandpass refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the bandpass refant and the
        bandpass gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the bandpass refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_bandpass_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.LEAKAGES,
        True,
        path,
        figure_title="Bandpass",
    )


def bandpass_leakage_amp_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the amplitude of the bandpass leakages of each station against
    frequency, referenced to the bandpass refant.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the bandpass refant and the
        bandpass gaintable.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the bandpass refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable, refant = _read_bandpass_gaintable(field_metadata)

    PlotGaintableFrequency(refant=refant).plot_bandpass_term(
        gaintable,
        _BANDPASS_PLOTS__.LEAKAGES,
        False,
        path,
        figure_title="Bandpass",
    )


def _read_bandpass_gaintable(field_metadata: FieldMetadata):
    """
    Read the bandpass gaintable of a field, with its bandpass refant.

    Raises
    ------
    RunMetadataError
        If the bandpass refant is not recorded or the gaintable is not
        recorded or cannot be read.
    """
    gaintable = read_gaintable(get_bandpass_gaintable_paths(field_metadata))

    refant = get_bandpass_refant(field_metadata)
    if refant is None:
        raise RunMetadataError(
            "No reference antenna recorded for field in bandpass calibration"
        )

    return gaintable, refant
