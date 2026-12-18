"""
Gain flagging plots of each measurement set of a field, drawn as INST
draws them, with the plot code copied to :mod:`.plotting`, and saved as
INST names them, ``gain_flagging.png`` and ``curve_fit_gain.png``, to the
plots directory of their report.

Both are drawn from the gain fits store of gain flagging, which keeps the
gains as gain flagging returns them, so the flagged gains are shown.

To add a kind of gain flagging plot, write its ``<name>_plot`` drawing
here and add it to the plots of the flagging statistics section in
:mod:`..controller.sections`.
"""

from ..repository.field_metadata import FieldMetadata
from ..repository.gain_fits import get_gain_fits_paths, read_gain_fits
from .plotting.gain_flagging import plot_curve_fit, plot_flag_gain


def gain_flagging_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the gain weights of each station of a measurement set against
    channel, after gain flagging.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the gain fits store.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the gain fits store is not recorded or cannot be read.
    """
    gain_fits = read_gain_fits(get_gain_fits_paths(field_metadata))

    plot_flag_gain(
        gain_fits,
        path,
        figure_title="Gain Flagging",
    )


def curve_fit_plot(field_metadata: FieldMetadata, path: str):
    """
    Draw the gains of each station of a measurement set against channel,
    with the curves gain flagging fitted to them.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the gain fits store.
    path : str
        Path to save the plot to.

    Raises
    ------
    RunMetadataError
        If the gain fits store is not recorded or cannot be read.
    """
    gain_fits = read_gain_fits(get_gain_fits_paths(field_metadata))

    plot_curve_fit(
        gain_fits,
        gain_fits,
        gain_fits.attrs["soltype"],
        path,
        normalize_gains=bool(gain_fits.attrs["normalize_gains"]),
        figure_title="Curve fit of Gain Flagging",
    )
