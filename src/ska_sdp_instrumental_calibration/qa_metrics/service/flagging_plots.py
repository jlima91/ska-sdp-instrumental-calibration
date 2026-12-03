"""
Gain flagging plots of each measurement set of a field, drawn as INST
draws them, with the plot code copied to :mod:`.plotting`, and saved as
INST names them, ``gain_flagging-*.png`` and ``curve_fit_gain-*.png``, to
the plots directory of their report.

Both are drawn from the gain fits store of gain flagging, which keeps the
gains as gain flagging returns them, so the flagged gains are shown.

To add a kind of gain flagging plot, write its ``_<name>_plots`` drawing
of one measurement set here and add it to the list drawn by
:func:`get_flagging_plots`.
"""

import os

from ..repository.field_metadata import FieldMetadata
from ..repository.gain_fits import get_gain_fits_paths, read_gain_fits
from .plots import draw_plots
from .plotting.gain_flagging import plot_curve_fit, plot_flag_gain

_GAIN_FLAGGING_PLOT_NAME = "gain_flagging"
_CURVE_FIT_PLOT_NAME = "curve_fit_gain"


def get_flagging_plots(
    field_metadata: FieldMetadata, report_folder: str
) -> list[str]:
    """
    Draw the gain flagging plots of each measurement set of a field.

    A plot that cannot be drawn is logged and left out: see
    :func:`.plots.draw_plots`.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the gain fits store of each of its
        measurement sets.
    report_folder : str
        Report folder of the measurement set, the plots are saved in.

    Returns
    -------
    list[str]
        Paths of the drawn plots, as written.
    """
    return draw_plots(
        field_metadata, [_gain_flagging_plots, _curve_fit_plots], report_folder
    )


def _gain_flagging_plots(
    field_metadata: FieldMetadata, plots_dir: str
) -> list[str]:
    """
    Draw the gain weights of each station of a measurement set against
    channel, after gain flagging.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the gain fits store.
    plots_dir : str
        Directory to save the plots to.

    Returns
    -------
    list[str]
        Paths of the saved plots.

    Raises
    ------
    RunMetadataError
        If the gain fits store is not recorded or cannot be read.
    """
    gain_fits = read_gain_fits(get_gain_fits_paths(field_metadata))

    return plot_flag_gain(
        gain_fits,
        os.path.join(plots_dir, _GAIN_FLAGGING_PLOT_NAME),
        figure_title="Gain Flagging",
    )


def _curve_fit_plots(
    field_metadata: FieldMetadata, plots_dir: str
) -> list[str]:
    """
    Draw the gains of each station of a measurement set against channel,
    with the curves gain flagging fitted to them.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the gain fits store.
    plots_dir : str
        Directory to save the plots to.

    Returns
    -------
    list[str]
        Paths of the saved plots.

    Raises
    ------
    RunMetadataError
        If the gain fits store is not recorded or cannot be read.
    """
    gain_fits = read_gain_fits(get_gain_fits_paths(field_metadata))

    return plot_curve_fit(
        gain_fits,
        gain_fits,
        gain_fits.attrs["soltype"],
        os.path.join(plots_dir, _CURVE_FIT_PLOT_NAME),
        normalize_gains=bool(gain_fits.attrs["normalize_gains"]),
        figure_title="Curve fit of Gain Flagging",
    )
