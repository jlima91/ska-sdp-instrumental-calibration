"""
UV coverage of a field: the u and v coordinates of its baselines over its
timestamps, computed from the station positions, timestamps and phase
centre recorded by load_data. Drawn by :mod:`.metadata_plots`.
"""

import math

import numpy as np
from astropy.time import Time

from ..domain.metadata import UVCoverage

MAX_TIMESTAMPS = 100


def get_uv_coverage(
    station_xyz: np.ndarray,
    timestamps: np.ndarray,
    ra: float,
    dec: float,
) -> UVCoverage:
    """
    Compute the UV coverage of a field.

    Each pair of stations is one baseline. Its u and v are its ECEF vector
    projected towards the phase centre at each timestamp, with the
    Greenwich hour angle, as the station positions are ECEF, aligned with
    Greenwich. Precession and nutation are left out: they do not show at
    the scale of a coverage plot.

    Parameters
    ----------
    station_xyz : np.ndarray
        ECEF station positions, in metres. Shape: (nstations, 3).
    timestamps : np.ndarray
        Timestamps of the field, in MJD seconds, in any order. At most
        ``MAX_TIMESTAMPS`` of them, evenly spaced, are used.
    ra : float
        Right ascension of the phase centre, in degrees.
    dec : float
        Declination of the phase centre, in degrees.

    Returns
    -------
    UVCoverage
        u and v of each baseline at each used timestamp, in metres.
    """
    station_1, station_2 = np.triu_indices(len(station_xyz), k=1)
    baseline_x, baseline_y, baseline_z = (
        station_xyz[station_2] - station_xyz[station_1]
    ).T

    times = np.sort(timestamps)
    times = times[:: max(1, math.ceil(len(times) / MAX_TIMESTAMPS))]
    greenwich_sidereal_time = (
        Time(times / 86400.0, format="mjd", scale="utc")
        .sidereal_time("apparent", "greenwich")
        .rad
    )
    # One row per timestamp, so u and v are of dimensions (time, baseline)
    hour_angle = (greenwich_sidereal_time - np.deg2rad(ra))[:, np.newaxis]
    dec = np.deg2rad(dec)

    u = np.sin(hour_angle) * baseline_x + np.cos(hour_angle) * baseline_y
    v = (
        -np.sin(dec) * np.cos(hour_angle) * baseline_x
        + np.sin(dec) * np.sin(hour_angle) * baseline_y
        + np.cos(dec) * baseline_z
    )
    return UVCoverage(u=u, v=v)
