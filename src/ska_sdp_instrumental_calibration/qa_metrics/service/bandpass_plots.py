"""
Bandpass plots of each measurement set of a field, drawn as INST draws
them, with the plot code copied to :mod:`.plotting`, and saved as INST
names them, ``bandpass-*.png``, to the plots directory of their report.

To add a kind of bandpass plot, write its ``_<name>_plots`` drawing of one
measurement set here and add it to the list drawn by
:func:`get_bandpass_plots`.
"""

import os

from ..exceptions import RunMetadataError
from ..repository.field_metadata import FieldMetadata
from ..repository.gaintable import get_bandpass_gaintable_paths, read_gaintable
from ..repository.refant import get_bandpass_refant
from .plots import draw_plots
from .plotting.gaintable_frequency import PlotGaintableFrequency

_BANDPASS_PLOT_NAME = "bandpass"


def get_bandpass_plots(
    field_metadata: FieldMetadata, report_folder: str
) -> list[str]:
    """
    Draw the bandpass plots of each measurement set of a field.

    A plot that cannot be drawn is logged and left out: see
    :func:`.plots.draw_plots`.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the bandpass refant and the
        bandpass gaintable of each of its measurement sets.
    report_folder : str
        Report folder of the measurement set, the plots are saved in.

    Returns
    -------
    list[str]
        Paths of the drawn plots, as written.
    """
    return draw_plots(field_metadata, [_bandpass_gain_plots], report_folder)


def _bandpass_gain_plots(
    field_metadata: FieldMetadata, plots_dir: str
) -> list[str]:
    """
    Draw the bandpass solutions of each station of a measurement set: gain
    amplitude and phase against frequency, of the parallel and the cross
    polarisations, referenced to the bandpass refant, with a plot of all
    stations together.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the bandpass refant and the
        bandpass gaintable.
    plots_dir : str
        Directory to save the plots to.

    Returns
    -------
    list[str]
        Paths of the saved plots.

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

    return PlotGaintableFrequency(
        path_prefix=os.path.join(plots_dir, _BANDPASS_PLOT_NAME),
        refant=refant,
    ).plot(gaintable, figure_title="Bandpass", plot_all_stations=True)
