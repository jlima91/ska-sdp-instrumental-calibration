"""
Gain flagging weights and the curve fits of gain flagging, per station, as
INST draws them: a copy of ``plot.plot_flag_gain`` and
``plot.plot_curve_fit``, with the ``normalize_data`` they use, for the QA
report.

Changes from the INST copy: the drawing runs when called, not as an INST
deferred task, raises its errors instead of logging them, and returns the
paths of the images it saves.
"""

from math import ceil

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from .gaintable_frequency import PlotGaintableFrequency

# No display where the QA report is generated
matplotlib.use("Agg")


def plot_flag_gain(
    gaintable,
    path_prefix,
    figure_title="",
) -> list[str]:
    """
    Plot gain weights for each station across frequency channels.

    This function generates diagnostic plots to inspect the weights associated
    with antenna gains. It handles large arrays by splitting stations into
    groups (pages) and plotting them on a 4x4 grid layout. The resulting
    figures are saved to disk with filenames derived from the station names.

    Parameters
    ----------
    gaintable : xarray.Dataset
        The input gain table, with ``CALPARAM_WEIGHT`` of dimensions
        (time, antenna_name, frequency, polarization). The weights of the
        first time and polarization are plotted.
    path_prefix : str
        The file path prefix for saving the plots. The full filename will be
        constructed as `{path_prefix}-weights_freq-{first}-{last}.png`.
    figure_title : str, optional
        The overall title text for the generated figures. Default is an
        empty string.

    Returns
    -------
    list[str]
        Paths of the saved plots.
    """
    gaintable = gaintable.rename(polarization="pol")

    polstrs = [f"{pol}".upper() for pol in gaintable.pol.data]
    gaintable = gaintable.assign_coords({"pol": polstrs})
    stations = gaintable.antenna_name

    n_cols = 4
    n_rows = ceil(stations.size / n_cols)

    plots_per_group = int(n_rows * n_cols)

    plot_groups = np.split(
        stations,
        range(plots_per_group, stations.size, plots_per_group),
    )

    paths = []
    for stations in plot_groups:
        station_names = stations.values
        fig = plt.figure(layout="constrained", figsize=(18, 4.5 * n_rows))
        subfigs = fig.subfigures(n_rows, n_cols).reshape(-1)
        primary_axes = None

        for idx, subfig in enumerate(subfigs):
            if idx >= stations.size:
                break
            weight = gaintable.CALPARAM_WEIGHT.isel(time=0, pol=0).sel(
                antenna_name=station_names[idx]
            )
            weight_ax = subfig.subplots(1, 1, sharex=True)
            primary_axes = weight_ax
            weight_ax.set_ylabel("Weights")
            weight_ax.set_xlabel("Channel")
            weight_ax.plot(weight)
            subfig.suptitle(
                f"Station - {station_names[idx]}", fontsize="large"
            )

        handles, labels = primary_axes.get_legend_handles_labels()
        path = (
            f"{path_prefix}-weights_freq-"
            f"{station_names[0]}-{station_names[-1]}.png"
        )
        fig.suptitle(f"{figure_title}", fontsize="x-large")
        fig.legend(handles, labels, loc="outside upper right")
        fig.savefig(path)
        plt.close()
        paths.append(path)

    return paths


def plot_curve_fit(
    gaintable,
    fits,
    soltype,
    path_prefix,
    normalize_gains=False,
    figure_title="",
) -> list[str]:
    """
    Plot the fitted curve on gains.

    Parameters
    ----------
    gaintable : xr.Dataset
        Gaintable to plot, with ``CALPARAM_GAIN``.
    fits : xr.Dataset or dict[str, xr.DataArray]
        Fits of gain flagging, ``amp_fit`` and ``phase_fit``, or
        ``real_fit`` and ``imag_fit`` for ``real-imag``.
    soltype : str
        Solution type used for flagging, e.g. ``amp-phase``.
    path_prefix : str
        Path prefix to save the plots.
    normalize_gains : bool, optional
        Plot for normalized gains. Defaults to False.
    figure_title : str, optional
        Title of the figure. Defaults to "".

    Returns
    -------
    list[str]
        Paths of the saved plots.
    """

    normalize_label = "(normalized)" if normalize_gains else ""
    gaintable = gaintable.rename(polarization="pol")

    # from SKB-1027. J_XX, J_YY, j_xy and j_yx
    polstrs = [f"J_{pol}".upper() for pol in gaintable.pol.data]

    gaintable = gaintable.assign_coords({"pol": polstrs})
    stations = gaintable.antenna_name
    n_cols = 2
    n_rows = ceil(stations.size / n_cols)
    plots_per_group = n_rows * n_cols
    plot_groups = np.split(
        stations,
        range(plots_per_group, stations.size, plots_per_group),
    )

    gain = gaintable.CALPARAM_GAIN.isel(time=0)
    normalize_func = (
        _normalize_data
        if (normalize_gains and soltype != "real-imag")
        else lambda x: x
    )

    if soltype == "real-imag":
        y1_fit = fits["real_fit"].rename(polarization="pol")
        y2_fit = fits["imag_fit"].rename(polarization="pol")
        y1_label = "Real"
        y2_label = "Imaginary"
        y_limit = None
        path_suffix = "real-imag"
        y1_data_func = np.real
        y2_data_func = np.imag
    else:
        if soltype == "amplitude":
            y1_fit = fits["amp_fit"].rename(polarization="pol")
            y2_fit = xr.zeros_like(gaintable.CALPARAM_GAIN, dtype=float)
        elif soltype == "phase":
            y1_fit = xr.zeros_like(gaintable.CALPARAM_GAIN, dtype=float)
            y2_fit = np.rad2deg(fits["phase_fit"].rename(polarization="pol"))
        else:
            y1_fit = fits["amp_fit"].rename(polarization="pol")
            y2_fit = np.rad2deg(fits["phase_fit"].rename(polarization="pol"))
        y1_label = "Amplitude"
        y2_label = "Phase (Degree)"
        y_limit = [-180, 180]
        path_suffix = "amp-phase"
        y1_data_func = np.absolute
        y2_data_func = lambda gain: np.angle(gain, deg=True)  # noqa: E731

    pol_labels = gaintable.pol.values
    frequency = gaintable.frequency / 1e6
    channel = np.arange(len(frequency))

    pol_groups = np.array(polstrs)[[0, 3, 1, 2]].reshape(
        -1, 2
    )  # [['J_XX', 'J_YY'],['J_XY', 'J_YX']]
    plot_freq = PlotGaintableFrequency()

    paths = []
    for stations in plot_groups:
        station_names = stations.values

        cmap = plt.get_cmap("tab10")
        pol_colors = {pol: cmap(i) for i, pol in enumerate(pol_labels)}

        fig = plt.figure(layout="constrained", figsize=(24, 9 * n_rows))
        subfigs = fig.subfigures(n_rows, n_cols).reshape(-1)

        scatter_kwargs = dict(alpha=0.4, s=15)
        plot_kwargs = dict(lw=2)

        path = (
            f"{path_prefix}-curve-{path_suffix}_freq-"
            f"{station_names[0]}-{station_names[-1]}.png"
        )

        fig.suptitle(
            f"{figure_title} Solutions {normalize_label}", fontsize="x-large"
        )

        all_handles = []
        all_labels = []

        for idx, subfig in enumerate(subfigs):
            if idx >= stations.size:
                break
            y1_fit_data = y1_fit.isel(time=0).sel(
                antenna_name=station_names[idx]
            )
            y2_fit_data = y2_fit.isel(time=0).sel(
                antenna_name=station_names[idx]
            )

            y1_data = y1_data_func(gain.sel(antenna_name=station_names[idx]))
            y2_data = y2_data_func(gain.sel(antenna_name=station_names[idx]))

            axes = subfig.subplots(2, 2, sharex=True)

            for grp_idx, lbl_idx in np.ndindex(pol_groups.shape):
                top_ax = axes[0, grp_idx]
                bottom_ax = axes[1, grp_idx]
                bottom_ax.set_ylabel(y1_label)
                top_ax.set_ylabel(y2_label)

                bottom_ax.set_xlabel("Channel")

                top_ax.secondary_xaxis(
                    "top",
                    functions=(
                        plot_freq._primary_sec_ax_mapper(frequency, channel),
                        plot_freq._primary_sec_ax_mapper(
                            frequency, channel, reverse=True
                        ),
                    ),
                ).set_xlabel("Frequency [MHz]")

                if y_limit:
                    top_ax.set_ylim(y_limit)

                pol = pol_groups[grp_idx, lbl_idx]
                if pol in pol_labels:
                    pol_idx = list(pol_labels).index(pol)
                    h1 = top_ax.scatter(
                        channel,
                        y2_data[:, pol_idx],
                        color=pol_colors[pol],
                        label=pol,
                        **scatter_kwargs,
                    )
                    bottom_ax.scatter(
                        channel,
                        normalize_func(y1_data[:, pol_idx].values),
                        color=pol_colors[pol],
                        label=pol,
                        **scatter_kwargs,
                    )
                    top_ax.plot(
                        channel,
                        y2_fit_data[:, pol_idx],
                        color=pol_colors[pol],
                        label=pol,
                        **plot_kwargs,
                    )
                    bottom_ax.plot(
                        channel,
                        y1_fit_data[:, pol_idx],
                        color=pol_colors[pol],
                        label=pol,
                        **plot_kwargs,
                    )
                    if pol not in all_labels:
                        all_handles.append(h1)
                        all_labels.append(pol)

            subfig.suptitle(
                f"Station - {station_names[idx]}", fontsize="large"
            )

        fig.legend(all_handles, all_labels, loc="outside upper right")
        fig.savefig(path)
        plt.close()
        paths.append(path)

    return paths


def _normalize_data(data):
    """
    Scales array data by its L1 norm: a copy of
    ``xarray_processors.normalize_data``.

    Parameters
    ----------
    data : numpy.ndarray
        The input array containing numerical data to be normalized.
        This array is *not* modified in-place.

    Returns
    -------
    numpy.ndarray
        A new array, divided by the L1 norm of the input.
    """
    return data / np.linalg.norm(data, ord=1)
