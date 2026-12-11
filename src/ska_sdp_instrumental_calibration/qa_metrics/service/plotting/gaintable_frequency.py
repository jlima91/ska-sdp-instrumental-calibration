"""
Gain amplitude and phase against frequency, per station, as INST draws
them: a copy of ``plot.plot_gaintable`` for the QA report.

Changes from the INST copy: the drawing runs when called, not as an INST
deferred task, raises its errors instead of logging them, and returns the
paths of the images it saves.
"""

import logging
from collections import namedtuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time
from matplotlib.colors import ListedColormap

from ....data_managers.gaintable import (
    divide_bandpass_by_ref_ant_preserve_phase,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)


class _BANDPASS_PLOTS__:
    """Jones solutions plotted together: the gains and the leakages."""

    __model = namedtuple("__bp_plot_type__", ["name", "sols"])
    GAINS = __model("gain", ["J_XX", "J_YY"])
    LEAKAGES = __model("leakage", ["J_XY", "J_YX"])


class PlotGaintable:
    """
    Base class for plotting gaintable solutions (amplitude and phase).

    This class provides the core logic for preparing gaintable data
    (an xarray.Dataset) and generating faceted scatter plots. It is
    intended to be subclassed (e.g., by `PlotGaintableFrequency`) to
    specify the x-axis dimension and its corresponding secondary axis.

    Parameters
    ----------
    refant : int, optional
        The reference antenna index used for normalizing the bandpass
        solutions. If provided, the gains will be divided by the reference
        antenna's gains while preserving phase.
    path_prefix : str, optional
        A prefix used to construct the output filenames for the plots.
        Defaults to None.

    Attributes
    ----------
    _plot_args : dict
        Default arguments passed to the `xarray.plot.scatter` method.
    _x_label : str
        Label for the primary x-axis.
    _x_sec_label : str
        Label for the secondary x-axis (top).
    _x_data : array-like
        Data used to map between the primary and secondary x-axes.
    _x_sec_data : array-like
        Data used to map between the primary and secondary x-axes.
    _path_prefix : str
        Storage for the provided `path_prefix`.
    """

    def __init__(self, refant=None, path_prefix=None):
        """
        Initialize the base gaintable plotter.

        Parameters
        ----------
        refant : int, optional
            The reference antenna index used for normalizing the bandpass
            solutions. Defaults to None: not normalized.
        path_prefix : str, optional
            A prefix used to construct the output filenames for the plots.
            Defaults to None.
        """
        self.__plot_path = f"{path_prefix}-{{plot_type}}-{self.xdim}.png"
        self._post_title = ""

        self._plot_args = dict(
            x=None,
            hue="Jones_Solutions",
            col="Station",
            col_wrap=4,
            add_legend=True,
            add_colorbar=False,
            sharex=True,
            sharey=True,
            edgecolors="none",
            aspect=1,
            s=8,
        )

        self._x_label = None
        self._x_sec_label = None
        self._x_data = None
        self._x_sec_data = None
        self._path_prefix = path_prefix
        self.refant = refant

    @property
    def xdim(self):
        """
        str: Abstract property for the x-dimension name.

        This property defines a short string used in the output plot filename
        to identify the x-axis dimension (e.g., 'time' or 'freq').

        Raises
        ------
        NotImplementedError
            This property must be overridden by a subclass.
        """
        raise NotImplementedError("xdim property not implemented")

    def observation_start_time(self, gaintable):
        """
        Extract the observation start time from the gaintable.

        Converts the first time timestamp in the gaintable (assumed to be
        seconds) to a UTC datetime object.

        Parameters
        ----------
        gaintable : xarray.Dataset
            The input gaintable containing a 'time' coordinate.

        Returns
        -------
        numpy.datetime64
            The start time of the observation in UTC.
        """
        return Time(
            gaintable.time[0] / 86400.0, format="mjd", scale="utc"
        ).datetime64

    def plot(
        self,
        gaintable,
        figure_title="",
        drop_cross_pols=False,
        fixed_axis=False,
        phase_only=False,
        plot_all_stations=False,
    ) -> list[str]:
        """
        Generate and save the phase and amplitude plots of the gains and,
        unless dropped, of the leakages.

        Parameters
        ----------
        gaintable : xarray.Dataset
            The input gaintable dataset to plot.
        figure_title : str, optional
            A prefix for the main figure title. Defaults to "".
        drop_cross_pols : bool, optional
            If True, the leakages (J_XY, J_YX) are not plotted. Defaults
            to False.
        fixed_axis : bool, optional
            If True, the y-axes are fixed: phase between -180 and 180,
            amplitude between 0 and 1. Defaults to False.
        phase_only : bool, optional
            If True, only the phase plots are generated and saved.
            Defaults to False.
        plot_all_stations : bool, optional
            If True, an overview plot of the gains of all stations is
            added. Defaults to False.

        Returns
        -------
        list[str]
            Paths of the saved plots.
        """
        jones_sols = (
            [_BANDPASS_PLOTS__.GAINS]
            if drop_cross_pols
            else [_BANDPASS_PLOTS__.GAINS, _BANDPASS_PLOTS__.LEAKAGES]
        )

        return [
            path
            for sol in jones_sols
            for path in self._plot_bandpass_terms(
                gaintable=gaintable,
                figure_title=figure_title,
                fixed_axis=fixed_axis,
                phase_only=phase_only,
                plot_all_stations=plot_all_stations,
                jones_term=sol,
            )
        ]

    def _plot_bandpass_terms(
        self,
        gaintable,
        figure_title,
        fixed_axis,
        phase_only,
        plot_all_stations,
        jones_term,
    ):
        """
        Generate and save facet plots for gaintable phase and amplitude.

        Creates two plots (unless
        `phase_only` is True): one for the phase and one for the amplitude
        of the gains, faceted by station and colored by Jones solution.
        The plots are saved to disk using the `path_prefix`.

        Parameters
        ----------
        gaintable : xarray.Dataset
            The input gaintable dataset to plot.
        figure_title : str
            A prefix for the main figure title.
        fixed_axis : bool
            If True, the y-axes are fixed: phase between -180 and 180,
            amplitude between 0 and 1.
        phase_only : bool
            If True, only the phase plot is generated and saved.
        plot_all_stations : bool
            If True and ``jones_term`` is the gains, calls the
            `_plot_all_stations` method to generate an additional
            overview plot.
        jones_term : namedtuple
            Jones solutions to plot, ``_BANDPASS_PLOTS__.GAINS`` or
            ``_BANDPASS_PLOTS__.LEAKAGES``.

        Returns
        -------
        list[str]
            Paths of the saved plots.
        """
        sol_term = jones_term.name
        paths = [self.__plot_path.format(plot_type=f"{sol_term}-phase")]
        figure_sub_title = sol_term.capitalize()
        logger.info(
            "Gaintable plotting started for figure: %s %s",
            figure_title,
            figure_sub_title,
        )
        gaintable = self._prepare_gaintable(gaintable, jones_term.sols)
        gain_phase = gaintable.CALPARAM_GAIN.copy()
        gain_phase.data = np.angle(gaintable.CALPARAM_GAIN, deg=True)
        ylim = (-180, 180) if fixed_axis else None
        gain_phase_fig = self._get_gain_facet(
            gain_phase, ylim, "Phase (degree)"
        ).fig

        gain_phase_fig.suptitle(
            f"{figure_title} {figure_sub_title} Solutions (Phase)"
            f"{self._post_title}",
            fontsize="x-large",
            y=1.02,
        )
        gain_phase_fig.tight_layout()

        gain_phase_fig.savefig(paths[0], bbox_inches="tight")

        if not phase_only:
            gain_amplitude = np.abs(gaintable.CALPARAM_GAIN)
            ylim = (0, 1) if fixed_axis else None
            gain_amp_fig = self._get_gain_facet(
                gain_amplitude,
                ylim,
                "Amplitude",
            ).fig

            gain_amp_fig.suptitle(
                f"{figure_title} {figure_sub_title} Solutions (Amplitude)"
                f"{self._post_title}",
                fontsize="x-large",
                y=1.02,
            )
            gain_amp_fig.tight_layout()
            paths.append(self.__plot_path.format(plot_type=f"{sol_term}-amp"))
            gain_amp_fig.savefig(paths[-1], bbox_inches="tight")

        plt.close()

        if plot_all_stations and jones_term == _BANDPASS_PLOTS__.GAINS:
            paths = [self._plot_all_stations(gaintable)] + paths

        logger.info(f"Gaintable plots saved with prefix {self._path_prefix}.")
        return paths

    def _get_cmap(self, gain_component):
        """
        Determine the appropriate colormap for the given gain component.

        Parameters
        ----------
        gain_component : xarray.DataArray
            The gain data variable (e.g., amplitude or phase) for which to
            determine the colormap.

        Returns
        -------
        matplotlib.colors.Colormap
            The colormap to use for plotting the given gain component.
        """
        if len(gain_component["Jones_Solutions"]) > 2:
            return ListedColormap(["#e15759", "#E69F00", "#009E73", "#0072B2"])
        else:
            return ListedColormap(["#e15759", "#0072B2"])

    def _get_gain_facet(self, gain_component, y_lim, y_label):
        """
        Create a facet grid scatter plot for a specific gain component.

        Parameters
        ----------
        gain_component : xarray.DataArray
            The gain data (e.g., amplitude or phase) to plot.
        y_lim : tuple or None
            Desired y-axis limits (e.g., `(-180, 180)`).
        y_label : str
            The label for the y-axis.

        Returns
        -------
        xarray.plot.FacetGrid
            The generated FacetGrid object.
        """
        plot_kwargs = self._plot_args.copy()
        cmap = self._get_cmap(gain_component)
        facet_plot = gain_component.plot.scatter(
            **plot_kwargs, cmap=cmap, ylim=y_lim
        )
        self._update_facet(facet_plot, y_label)

        return facet_plot

    def _primary_sec_ax_mapper(self, map_from, map_to, reverse=False):
        """
        Create a mapping function between primary and secondary axes.

        Abstract function to be implemented by subclasses to handle the
        interpolation or calculation required to map x-axis values (e.g.,
        Frequency to Channel ID).

        Parameters
        ----------
        map_from : array-like
            The array of data to map from.
        map_to : array-like
            The array of data to map to.
        reverse : bool, optional
            If False returns direct mapper. If True returns the inverse map.
            Defaults to False.

        Returns
        -------
        callable
            The interpolation function.

        Raises
        ------
        NotImplementedError
            If not overridden by subclass.
        """
        raise NotImplementedError("_primary_sec_ax_mapper not defined")

    def _add_main_axes_labels(self, facet_plot, y_label):
        """
        Add labels to the main axes of the facet plot.

        This method sets the x and y axis labels for the facet plot. The x
        label is set to `self._x_label` and the y label is set to the provided
        `y_label`. The labels are only added to the leftmost column (for y)
        and bottom row (for x) to avoid redundancy in the faceted layout.

        Parameters
        ----------
        facet_plot : xarray.plot.FacetGrid
            The FacetGrid object to modify.
        y_label : str
            The label to apply to the y-axis of the first column.
        """
        for ax in facet_plot.axs.flat:
            if ax.get_subplotspec().is_last_row():
                ax.set_xlabel(self._x_label, fontsize="small")
            if ax.get_subplotspec().is_first_col():
                ax.set_ylabel(y_label, fontsize="small")

    def _add_secondary_axis(self, facet_plot):
        """
        Add a secondary x-axis to the given facet grid.

        Parameters
        ----------
        facet_plot : xarray.plot.FacetGrid
            The FacetGrid object to modify.
        """
        for ax in facet_plot.axs.flat:
            sec_ax = ax.secondary_xaxis(
                "top",
                functions=(
                    self._primary_sec_ax_mapper(
                        self._x_data, self._x_sec_data
                    ),
                    self._primary_sec_ax_mapper(
                        self._x_data, self._x_sec_data, reverse=True
                    ),
                ),
            )

            sec_ax.tick_params(labeltop=False)
            if ax.get_subplotspec().is_first_row():
                sec_ax.set_xlabel(self._x_sec_label, fontsize="small")
                sec_ax.tick_params(labeltop=True)

    def _add_subplot_titles(self, facet_plot):
        """
        Update subplot titles information.

        Parameters
        ----------
        facet_plot : xarray.plot.FacetGrid
            The FacetGrid object containing the subplots to update.
        """
        facet_plot.set_titles("")
        axes = facet_plot.axs.flat
        for idx, title in enumerate(facet_plot.col_names):
            ax = axes[idx]
            ax.text(
                0.02,
                0.96,
                title,
                fontsize=8,
                transform=ax.transAxes,
                va="top",
                ha="left",
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.6},
            )
        return facet_plot

    def _create_top_headroom(self, facet_plot):
        """
        Create headroom at the top of each subplot for title.

        Parameters
        ----------
        facet_plot : xarray.plot.FacetGrid
            The FacetGrid object containing the subplots to update.
        """
        for ax in facet_plot.axs.flat:
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, ymax + 0.003 * (ymax - ymin))

    def _update_facet(self, facet_plot, y_label):
        """
        Update facet plot labels and add a secondary x-axis.

        This method formats the facet plot, setting labels and font sizes,
        and adds a secondary x-axis to the top of each subplot using the
        mapping functions defined in the subclass.

        Parameters
        ----------
        facet_plot : xarray.plot.FacetGrid
            The FacetGrid object to modify.
        y_label : str
            The label to apply to the y-axis of the first column.
        """

        self._add_main_axes_labels(facet_plot, y_label)
        self._create_top_headroom(facet_plot)
        self._add_secondary_axis(facet_plot)
        self._add_subplot_titles(facet_plot)

    def _plot_all_stations(self, gaintable):
        """
        Generate a summary plot of all stations on a single figure.

        Abstract method.

        Parameters
        ----------
        gaintable : xarray.Dataset
            The processed gaintable dataset.

        Returns
        -------
        str
            Path of the saved plot.

        Raises
        ------
        NotImplementedError
            This method must be overridden by a subclass.
        """
        raise NotImplementedError("plot_all_stations not implemented")

    def _prepare_gaintable(self, gaintable, sols):
        """
        Prepare the gaintable xarray.Dataset for plotting.

        This method divides the gains by those of the reference antenna,
        if one is set, renames the polarization dimension to
        'Jones_Solutions' dimension, renames the coordinates to
        strings (e.g., 'J_XX'), selects the Jones solutions ``sols``, and
        renames the antenna dimension to 'Station'.

        Parameters
        ----------
        gaintable : xarray.Dataset
            The raw gaintable dataset to process.
        sols : list[str]
            Jones solutions to keep, e.g. ``["J_XX", "J_YY"]``.

        Returns
        -------
        xarray.Dataset
            The processed gaintable ready for plotting.
        """
        if self.refant is not None:
            gaintable = divide_bandpass_by_ref_ant_preserve_phase(
                gaintable, self.refant
            )

        gaintable = gaintable.rename(polarization="Jones_Solutions")

        polstrs = [
            f"J_{pol}".upper() for pol in gaintable["Jones_Solutions"].data
        ]
        gaintable = gaintable.assign_coords({"Jones_Solutions": polstrs})

        return gaintable.sel(Jones_Solutions=sols).rename(
            antenna_name="Station"
        )


class PlotGaintableFrequency(PlotGaintable):
    """
    Plots gaintable solutions against frequency/channel.

    This class extends `PlotGaintable` to handle plotting where the primary
    x-axis represents 'Channel' (index) and the secondary x-axis represents
    'Frequency [MHz]'. It interpolates between these two domains to provide
    dual-axis visualizations.

    Parameters
    ----------
    **kwargs
        Keyword arguments passed to the `PlotGaintable` parent class, such
        as `path_prefix`.
    """

    def __init__(self, **kwargs):
        """
        Initialize the frequency-based gaintable plotter.

        Sets the primary x-axis label to 'Channel' and the secondary x-axis
        label to 'Frequency [MHz]'.

        Parameters
        ----------
        **kwargs
            Keyword arguments passed to the `PlotGaintable` parent class.
        """
        super(PlotGaintableFrequency, self).__init__(**kwargs)
        self._plot_args["x"] = "Channel"
        self._x_label = "Channel"
        self._x_sec_label = "Frequency [MHz]"

    def _prepare_gaintable(self, gain_table, sols):
        """
        Prepare the gaintable for frequency-axis plotting.

        Calls the parent preparation method and then adds a 'Channel'
        coordinate dimension by mapping the 'frequency' dimension to integer
        indices. It stores the frequency values (converted to MHz) in
        `self._x_data` to facilitate axis mapping.

        Parameters
        ----------
        gain_table : xarray.Dataset
            The raw gaintable dataset to process.
        sols : list[str]
            Jones solutions to keep, e.g. ``["J_XX", "J_YY"]``.

        Returns
        -------
        xarray.Dataset
            The processed gaintable with a 'Channel' coordinate, with
            dimensions swapped such that 'Channel' is the active dimension.
        """
        gaintable = super(PlotGaintableFrequency, self)._prepare_gaintable(
            gain_table, sols
        )
        self._x_data = gaintable.frequency / 1e6
        self._x_sec_data = np.arange(len(self._x_data))
        gaintable.coords["Channel"] = (
            "frequency",
            np.arange(len(gaintable.frequency)),
        )

        return gaintable.swap_dims({"frequency": "Channel"})

    @property
    def xdim(self):
        """
        str: Specifies the x-dimension name for frequency plots.

        Returns
        -------
        str
            Returns "freq".
        """
        return "freq"

    def _primary_sec_ax_mapper(self, frequency, channel, reverse=False):
        """
        Create an interpolation function for axis mapping.

        Generates a function to map between channel indices and frequency
        values (in MHz) using linear interpolation. This is used by the
        plotting engine to render the secondary top axis.

        Parameters
        ----------
        frequency : array-like
            The array of frequency values (in MHz).
        channel : array-like
            The array of channel indices.
        reverse : bool, optional
            If False (default), returns a function that maps
            Channel index -> Frequency.
            If True, returns a function that maps
            Frequency -> Channel index.

        Returns
        -------
        callable
            The interpolation function.
        """
        if reverse:
            return lambda freq: np.interp(freq, frequency, channel)

        return lambda ch: np.interp(ch, channel, frequency)

    def _plot_all_stations(self, gaintable):
        """
        Plot amplitude vs. frequency for all stations on one figure.

        Generates a summary line plot showing the amplitude of the J_XX and
        J_YY solutions (at the first time-slice) against frequency. Each
        station is represented by a different colored line. The resulting
        figure is saved to disk using the configured path prefix.

        Parameters
        ----------
        gaintable : xarray.Dataset
            The processed gaintable dataset (must have 'Channel' coord).

        Returns
        -------
        str
            Path of the saved plot.
        """
        path = f"{self._path_prefix}-all_station_amp_vs_freq.png"
        amplitude = np.abs(
            gaintable.CALPARAM_GAIN.sel(Jones_Solutions=["J_XX", "J_YY"]).isel(
                time=0
            )
        ).swap_dims({"Channel": "frequency"})
        facet_plot = amplitude.plot.line(
            x="frequency",
            col="Jones_Solutions",
            hue="Station",
            figsize=(18, 10),
        )
        facet_plot.set_axis_labels("Freq [HZ]", "Amplitude")

        facet_plot.fig.savefig(path, bbox_inches="tight")
        plt.close(facet_plot.fig)
        return path
