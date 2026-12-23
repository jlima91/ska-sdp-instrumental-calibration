import logging

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ska_sdp_instrumental_calibration.numpy_processors.rotation_matrix import (
    generate_rotation_matrices,
)

from ..data_managers.schema.polarization import pol_to_jones
from ..scheduler import delayed
from ..xarray_processors import normalize_data
from ._util import ecef_to_lla, safe
from .plot_gaintable import PlotGaintableFrequency

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

__all__ = [
    "plot_station_delays",
    "plot_rm_station",
    "plot_bandpass_stages",
    "plot_flag_gain",
    "plot_curve_fit",
]


@delayed
@safe
def plot_flag_gain(
    gaintable,
    path_prefix,
    figure_title="",
):
    """
    Plot gain weights for each station across frequency channels.

    This function generates diagnostic plots to inspect the weights associated
    with antenna gains. It handles large arrays by splitting stations into
    groups (pages) and plotting them on a 4x4 grid layout. The resulting
    figures are saved to disk with filenames derived from the station names.

    Parameters
    ----------
    gaintable : xarray.Dataset or xarray.DataArray
        The input gain table containing weight data. It must have 'weight'
        data, configuration metadata (for station names), and appropriate
        dimensions (time, antenna, frequency, polarization).
    path_prefix : str
        The file path prefix for saving the plots. The full filename will be
        constructed as `{path_prefix}-weights_freq-{first}-{last}.png`.
    figure_title : str, optional
        The overall title text for the generated figures. Default is an
        empty string.

    Returns
    -------
    None
    """
    gaintable = gaintable.rename(polarization="pol")

    polstrs = [f"{pol}".upper() for pol in gaintable.pol.data]
    gaintable = gaintable.assign_coords({"pol": polstrs})
    stations = gaintable.antenna_name

    n_rows = 4
    n_cols = 4
    plots_per_group = n_rows * n_cols
    plot_groups = np.split(
        stations,
        range(plots_per_group, stations.size, plots_per_group),
    )

    for stations in plot_groups:
        station_names = stations.values
        fig = plt.figure(layout="constrained", figsize=(18, 18))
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


@delayed
@safe
def plot_curve_fit(
    gaintable,
    fits,
    soltype,
    path_prefix,
    normalize_gains=False,
    figure_title="",
):
    """
    Plot the fitted curve on gains

    Parameters
    ----------
        gaintable: xr.Dataset
            Gaintable to plot.
        fits: dict.
           All fits.
        soltype: str.
            Solution type used for flagging.
        path_prefix: str
            Path prefix to save the plots.
        figure_title: str
            Title of the figure.
        normalize_gains: bool
            Plot for normalized gains.
        fixed_axis: bool
            Limit amplitude axis values to [0,1]
    """

    normalize_label = "(normalized)" if normalize_gains else ""
    gaintable = gaintable.rename(polarization="pol")

    # from SKB-1027. J_XX, J_YY, j_xy and j_yx
    polstrs = [f"J_{pol}".upper() for pol in gaintable.pol.data]

    gaintable = gaintable.assign_coords({"pol": polstrs})
    stations = gaintable.antenna_name
    n_rows = 2
    n_cols = 2
    plots_per_group = n_rows * n_cols
    plot_groups = np.split(
        stations,
        range(plots_per_group, stations.size, plots_per_group),
    )

    gain = gaintable.CALPARAM_GAIN.isel(time=0)
    normalize_func = (
        normalize_data
        if (normalize_gains and soltype != "real-imag")
        else lambda x, reference=None: x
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

    for stations in plot_groups:
        station_names = stations.values

        cmap = plt.get_cmap("tab10")
        pol_colors = {pol: cmap(i) for i, pol in enumerate(pol_labels)}

        fig = plt.figure(layout="constrained", figsize=(24, 18))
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
                    y1_values = y1_data[:, pol_idx].values
                    bottom_ax.scatter(
                        channel,
                        normalize_func(y1_values),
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
                    # Scale the fit by the data's norm, so both share
                    # the same axis when normalized
                    bottom_ax.plot(
                        channel,
                        normalize_func(
                            y1_fit_data[:, pol_idx], reference=y1_values
                        ),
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


@delayed
@safe
def plot_station_delays(delaytable, station_xyz, path_prefix):
    """
    Plot the station delays against the station positions

    Parameters
    ----------
        delaytable: xr.Dataset
            Delay dataset
        station_xyz: np.ndarray
            ECEF station positions, in the order of
            ``delaytable.antenna_name``. Shape: (nants, 3).
        path_prefix: str
            Path prefix to save the plots.
    """

    latitude, longitude, _ = ecef_to_lla(*station_xyz.T)
    calibration_delay = delaytable.delay.data / 1e-9
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))

    fig, subfigs = plt.subplots(figsize=(20, 10), ncols=2, nrows=2)
    station_name = delaytable.antenna_name.data
    fig.suptitle("Station Delays")
    for idx, ax in enumerate(subfigs[0]):
        sc = ax.scatter(
            longitude,
            latitude,
            c=calibration_delay[..., idx].reshape(-1),
            cmap="plasma",
            s=10,
        )
        ax.set_xlabel("Longitude (deg)")
        ax.set_ylabel("Latitude (deg)")
        cbar = fig.colorbar(sc, ax=ax, shrink=0.5, aspect=10)
        cbar.set_label("Delay (ns)", rotation=270, labelpad=15)
        ax.grid()
        ax.set_title(delaytable.polarization.data[idx])

    for idx, ax in enumerate(subfigs[1]):
        sc = ax.plot(
            station_name,
            calibration_delay[..., idx].reshape(len(station_name)),
        )
        ax.set_xlabel("Stations")
        ax.set_ylabel("Delay (ns)")
        ax.set_title(delaytable.polarization.data[idx])
        ax.tick_params(axis="x", rotation=90)

    plt.savefig(f"{path_prefix}_station_delay.png")
    plt.close()


def _jones_relative_to_refant(gains, stn, refant):
    """
    Jones matrices of a station relative to the reference antenna, per
    channel of the first solution interval.

    Channels where the reference antenna's Jones matrix cannot be inverted
    (singular, e.g. gains zeroed by ``flag_gain`` with ``apply_flag``, or
    non-finite) are NaN, instead of failing the whole inversion.

    Parameters
    ----------
    gains: numpy.ndarray
        Gains of shape (time, antenna, frequency, polarization).
    stn: int
        Station index.
    refant: int
        Reference antenna index.

    Returns
    -------
    numpy.ndarray
        Relative Jones matrices of shape (frequency, 2, 2).
    """
    gains = np.asarray(gains)
    jones = pol_to_jones(gains[0, stn])
    ref_jones = pol_to_jones(gains[0, refant])

    # det is NaN when any entry is non-finite, and 0 when singular.
    det = np.linalg.det(ref_jones)
    invertible = np.isfinite(det) & (det != 0)

    ref_inverse = np.full_like(ref_jones, np.nan)
    ref_inverse[invertible] = np.linalg.inv(ref_jones[invertible])

    return jones @ ref_inverse


@delayed
@safe
def plot_bandpass_stages(
    gaintable, initialtable, rm_est, refant, plot_path_prefix
):
    """
    Plot RM estimates of stations

    Parameters
    ----------
        gaintable: GainCalibrationSetXds
            Gaintable
        initialtable: Gaintable Dataset
            Initial gaintable
        rm_est: xr.DataArray
            rm estimate array.
        refant: int
            Reference antenna
        plot_path_prefix: str
            plot prefix
    """
    x = gaintable.frequency.data / 1e6
    stns = np.abs(rm_est).argsort()[[len(rm_est) // 4, len(rm_est) // 2, -1]]
    fig, axs = plt.subplots(3, 4, figsize=(16, 16), sharey=True)

    station_names = gaintable.antenna_name.data
    ref_stn_name = station_names[refant]

    for k, stn in enumerate(stns):
        stn_name = station_names[stn]
        J = _jones_relative_to_refant(
            initialtable.CALPARAM_GAIN.data, stn, refant
        )
        ax = axs[k, 0]
        for pol in range(4):
            p = pol // 2
            q = pol % 2
            ax.plot(x, np.real(J[:, p, q]), f"C{pol}", label=f"J{p}{q}")
            ax.plot(x, np.imag(J[:, p, q]), f"C{pol}--")
        ax.set_title(
            f"Bandpass for station {stn_name} \n(in rel to {ref_stn_name})",
            fontsize=10,
        )
        ax.grid()
        ax.legend()

        J = generate_rotation_matrices(rm_est, gaintable.frequency.data)[stn]
        ax = axs[k, 1]
        for pol in range(4):
            p = pol // 2
            q = pol % 2
            ax.plot(x, np.real(J[:, p, q]), f"C{pol}", label=f"J{p}{q}")
            ax.plot(x, np.imag(J[:, p, q]), f"C{pol}--")
        ax.set_title(f"RM model, RM = {rm_est[stn]:.3f}")
        ax.grid()
        ax.legend()

        J = _jones_relative_to_refant(
            gaintable.CALPARAM_GAIN.data, stn, refant
        )
        ax = axs[k, 2]
        for pol in range(4):
            p = pol // 2
            q = pol % 2
            ax.plot(x, np.real(J[:, p, q]), f"C{pol}", label=f"J{p}{q}")
            ax.plot(x, np.imag(J[:, p, q]), f"C{pol}--")
        ax.set_title("De-rotated (re: -, im: --)")
        ax.grid()
        ax.legend()

        ax = axs[k, 3]
        for pol in range(4):
            p = pol // 2
            q = pol % 2
            ax.plot(x, np.abs(J[:, p, q]), f"C{pol}", label=f"J{p}{q}")
            if p == q:
                ax.plot(x, np.angle(J[:, p, p]), f"C{pol}--")
        ax.set_title("De-rotated (abs: -, angle: --)")
        ax.grid()
        ax.legend()

    fig.savefig(f"{plot_path_prefix}-bandpass_stages.png")
    plt.close(fig)


@delayed
@safe
def plot_rm_station(
    gaintable,
    rm_vals,
    rm_spec,
    rm_peak,
    rm_est,
    rm_est_refant,
    J,
    lambda_sq,
    xlim,
    stn,
    plot_path_prefix,
):
    """
    Plot RM estimates of stations

    Parameters
    ----------
        gaintable: GainCalibrationSetXds
            Gaintable
        rm_vals: xr.DataArray
            rm value array.
        rm_spec: xr.DataArray
            rm spec array.
        rm_peak: xr.DataArray
            rm peak array.
        rm_est: xr.DataArray
            rm estimate array.
        rm_est_refant: xr.DataArray
            rm estimate of refant.
        J: xr.DataArray
            Jones array.
        lambda_sq: xr.DataArray
            lambda square array.
        xlim: xr.DataArray
            x-limit array.
        stn: int
            station number.
        plot_path_prefix: str
            plot prefix
    """
    fig = plt.figure(figsize=(14, 12))

    x = gaintable.frequency.data / 1e6
    station_names = gaintable.antenna_name.data
    stn_name = station_names[stn]

    ax = fig.add_subplot(311)
    ax.plot(rm_vals, np.abs(rm_spec), "b", label="abs")
    ax.plot(rm_vals, np.real(rm_spec), "c", label="re")
    ax.plot(rm_vals, np.imag(rm_spec), "m", label="im")
    ax.plot(rm_peak * np.ones(2), ax.get_ylim(), "c-")
    ax.plot(rm_est * np.ones(2), ax.get_ylim(), "b--")
    ax.set_xlim((-xlim, xlim))
    ax.set_title(f"RM spectrum. Peak = {rm_est:.3f} (rad / m^2)")
    ax.set_xlabel("RM (rad / m^2)")
    ax.grid()
    ax.legend()

    ax = fig.add_subplot(323)
    for pol in range(4):
        p = pol // 2
        q = pol % 2
        ax.plot(x, np.real(J[:, p, q]), f"C{pol}", label=f"J{p}{q}")
        ax.plot(x, np.imag(J[:, p, q]), f"C{pol}--")
    ax.set_title(f"Bandpass Jones for station {stn_name} (re: -, im: --)")
    ax.grid()
    ax.legend()

    ax = fig.add_subplot(324)
    d_pa = (rm_est - rm_est_refant) * lambda_sq
    R = np.stack(
        (np.cos(d_pa), np.sin(d_pa), -np.sin(d_pa), np.cos(d_pa)),
        axis=1,
    ).reshape(-1, 2, 2)
    for p in range(4):
        ax.plot(x, np.real(R[:, p // 2, p % 2]), f"C{p}")
        ax.plot(x, np.imag(R[:, p // 2, p % 2]), f"C{p}--")
    ax.set_title("RM rotation matrices")
    ax.grid()

    ax = fig.add_subplot(325)
    B = J @ np.linalg.inv(R[..., :, :])
    for p in range(4):
        ax.plot(x, np.real(B[:, p // 2, p % 2]), f"C{p}")
        ax.plot(x, np.imag(B[:, p // 2, p % 2]), f"C{p}--")
    ax.set_title("De-rotated bandpass Jones (re: -, im: --)")
    ax.set_xlabel("Frequency (MHz)")
    ax.grid()

    ax = fig.add_subplot(326)
    B = J @ np.linalg.inv(R[..., :, :])
    for p in [0, 3]:
        ax.plot(x, np.abs(B[:, p // 2, p % 2]), f"C{p}")
        ax.plot(x, np.angle(B[:, p // 2, p % 2]), f"C{p}--")
    ax.set_title("De-rotated bandpass Jones (abs: -, angle: --)")
    ax.set_xlabel("Frequency (MHz)")
    ax.grid()

    fig.savefig(f"{plot_path_prefix}-rm-station-{stn_name}.png")
    plt.close(fig)
