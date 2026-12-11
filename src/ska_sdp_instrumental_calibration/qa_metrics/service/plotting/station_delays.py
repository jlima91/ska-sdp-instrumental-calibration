"""
Station delays against station position and station name, as INST draws
them: a copy of ``plot.plot_station_delays`` and its ``ecef_to_lla`` for
the QA report.

Changes from the INST copy: the drawing runs when called, not as an INST
deferred task, raises its errors instead of logging them, and returns the
path of the image it saves.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def plot_station_delays(delaytable, station_xyz, path_prefix) -> str:
    """
    Plot the station delays against the station positions and the
    station names, per polarisation.

    Parameters
    ----------
    delaytable : xr.Dataset
        Delay dataset.
    station_xyz : np.ndarray
        ECEF station positions, in the order of
        ``delaytable.antenna_name``. Shape: (nants, 3).
    path_prefix : str
        Path prefix to save the plot.

    Returns
    -------
    str
        Path of the saved plot.
    """

    latitude, longitude, _ = ecef_to_lla(*station_xyz.T)
    calibration_delay = delaytable.delay.data / 1e-9
    fig, ax = plt.subplots(2, 2, figsize=(10, 10))

    fig, subfigs = plt.subplots(figsize=(20, 15), ncols=2, nrows=2)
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
        ax.set_title(delaytable.pol.data[idx])

    for idx, ax in enumerate(subfigs[1]):
        sc = ax.plot(
            station_name,
            calibration_delay[..., idx].reshape(len(station_name)),
        )
        ax.set_xlabel("Stations")
        ax.set_ylabel("Delay (ns)")
        ax.set_title(delaytable.pol.data[idx])
        ax.tick_params(axis="x", rotation=90)

    path = f"{path_prefix}_station_delay.png"
    plt.savefig(path)
    plt.close()
    return path


def ecef_to_lla(x, y, z):
    """Translate Earth-Centred Earth-Fixed (in meters) to
    geodetic (WGS84) coordinates.

    Parameters
    ----------
    x : array of position(s) on x-axis in meters
    y : array of position(s) on y-axis in meters
    z : array of position(s) on z-axis in meters

    Returns
    -------
    tuple
        Latitude(s) and longitude(s) in decimal degrees, and altitude(s)
        in meters.

    Notes
    -----
    Based on Vermeille, H. Journal of Geodesy (2002) 76: 451
    (https://doi.org/10.1007/s00190-002-0273-6) and
    Vermeille, H. Journal of Geodesy (2004) 78: 94
    (https://doi.org/10.1007/s00190-004-0375-4).
    """
    equatorial_radius = 6378137.0  # Semi-major axis of the Earth (in meters).
    polar_radius = 6356752.314245179
    flattening_factor = (
        equatorial_radius - polar_radius
    ) / equatorial_radius  # Flattening of the reference ellipsoid.
    p = (x * x + y * y) / (equatorial_radius * equatorial_radius)
    esq = flattening_factor * (2.0 - flattening_factor)
    q = (1.0 - esq) / (equatorial_radius * equatorial_radius) * z * z
    r = (p + q - esq * esq) / 6.0
    s = esq * esq * p * q / (4 * r * r * r)
    t = np.power(1.0 + s + np.sqrt(s * (2.0 + s)), 1.0 / 3.0)
    u = r * (1.0 + t + 1.0 / t)
    v = np.sqrt(u * u + esq * esq * q)
    w = esq * (u + v - q) / (2.0 * v)
    k = np.sqrt(u + v + w * w) - w
    D = k * np.sqrt(x * x + y * y) / (k + esq)
    altitude = (k + esq - 1.0) / k * np.sqrt(D * D + z * z)
    latitude = np.rad2deg(2.0 * np.arctan2(z, D + np.sqrt(D * D + z * z)))

    sign = 1 if np.any(y) >= 0.0 else -1
    longitude = np.rad2deg(
        sign * 0.5 * np.pi
        - sign * 2.0 * np.arctan2(x, np.sqrt(x * x + y * y) + (sign * y))
    )
    return latitude, longitude, altitude
