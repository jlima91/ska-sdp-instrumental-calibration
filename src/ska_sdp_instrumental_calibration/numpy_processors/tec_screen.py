"""
Pure numpy helpers for sampling OSKAR-style external TEC screens.

These reproduce how OSKAR places stations on a TEC screen and converts TEC
to a phase, so that gains derived from a screen match OSKAR simulations.
"""

import numpy as np
from astropy.time import Time

__all__ = [
    "nearest_time_indices",
    "sample_phasecentre_tec",
    "screen_indices_for_times",
    "station_uv",
    "tec_to_jones_gains",
]


def screen_indices_for_times(
    solution_elapsed_s: np.ndarray,
    dump_elapsed_s: np.ndarray,
    screen_time_interval_s: float,
    number_of_screens: int,
) -> np.ndarray:
    """
    Map gain solution times to TEC-screen planes as OSKAR does.

    All times are seconds elapsed since the start of the observation, i.e.
    the start (not the mid-point) of the first dump. OSKAR evaluates dump
    ``j`` at ``t_start + (j + 0.5) * dt`` and selects plane
    ``round(elapsed / screen_time_interval_s)``.

    Parameters
    ----------
    solution_elapsed_s
        Elapsed time of each gain solution, shape ``(solution,)``.
    dump_elapsed_s
        Elapsed time of each visibility dump mid-point, shape ``(dump,)``.
    screen_time_interval_s
        Time between screen planes. If not positive, OSKAR loads one plane
        per simulation dump.
    number_of_screens
        Number of planes in the screen cube.

    Returns
    -------
    np.ndarray
        Screen plane index for each gain solution, shape ``(solution,)``.
    """
    if number_of_screens <= 0:
        raise ValueError("The TEC screen contains no time planes.")

    if screen_time_interval_s <= 0:
        # One plane per simulation dump: use the dump nearest each solution.
        indices = nearest_time_indices(
            source_time=dump_elapsed_s,
            target_time=solution_elapsed_s,
        )
    else:
        # floor(x + 0.5) matches C round() for the non-negative times here.
        indices = np.floor(
            np.asarray(solution_elapsed_s, dtype=float)
            / screen_time_interval_s
            + 0.5
        ).astype(int)

    # OSKAR reuses the last plane once the observation outlasts the cube.
    return np.clip(indices, 0, number_of_screens - 1)


def sample_phasecentre_tec(
    screen: np.ndarray,
    station_u_m: np.ndarray,
    station_v_m: np.ndarray,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
) -> np.ndarray:
    """
    Sample one TEC screen for all stations at the phase centre.

    At the phase centre, ``l = m = 0``, so the pierce-point coordinates
    depend only on the projected station U and V positions.

    Parameters
    ----------
    screen
        Two-dimensional TEC screen with shape ``(y, x)``.
    station_u_m, station_v_m
        Projected station coordinates with shape ``(antenna,)``.
    pixel_size_x_m, pixel_size_y_m
        Screen pixel sizes in metres.

    Returns
    -------
    np.ndarray
        TEC values with shape ``(antenna,)``.
    """
    screen = np.asarray(screen)

    if screen.ndim != 2:
        raise ValueError(
            f"Expected a two-dimensional TEC screen, got {screen.shape}."
        )

    if pixel_size_x_m <= 0 or pixel_size_y_m <= 0:
        raise ValueError("TEC-screen pixel sizes must be greater than zero.")

    ny, nx = screen.shape

    pixel_x = nx // 2 + np.rint(station_u_m / pixel_size_x_m).astype(int)
    pixel_y = ny // 2 + np.rint(station_v_m / pixel_size_y_m).astype(int)

    valid = (pixel_x >= 0) & (pixel_x < nx) & (pixel_y >= 0) & (pixel_y < ny)

    tec = np.zeros(station_u_m.shape, dtype=float)

    tec[valid] = screen[
        pixel_y[valid],
        pixel_x[valid],
    ]

    return tec


def tec_to_jones_gains(
    tec: np.ndarray,
    frequency_hz: np.ndarray,
    n_receptors: int = 2,
) -> np.ndarray:
    """
    Convert station TEC values into diagonal Jones matrices.

    Parameters
    ----------
    tec
        TEC values with shape ``(time, antenna)`` in TECU.
    frequency_hz
        Gain frequencies with shape ``(frequency,)`` in Hz.
    n_receptors
        Receptors per station: 2 for full-polarisation gains, 1 for scalar.

    Returns
    -------
    np.ndarray
        Gain matrices with shape
        ``(time, antenna, frequency, n_receptors, n_receptors)``.
    """
    tec = np.asarray(tec, dtype=float)
    frequency_hz = np.asarray(frequency_hz, dtype=float)

    if tec.ndim != 2:
        raise ValueError(
            "tec must have shape (time, antenna), " f"received {tec.shape}."
        )

    if frequency_hz.ndim != 1:
        raise ValueError(
            "frequency_hz must be one-dimensional, "
            f"received {frequency_hz.shape}."
        )

    if np.any(frequency_hz <= 0):
        raise ValueError("All gain frequencies must be positive.")

    phase = (
        -8.44797245e9
        * tec[:, :, np.newaxis]
        / frequency_hz[np.newaxis, np.newaxis, :]
    )

    scalar_gain = np.exp(1j * phase)

    # The TEC phase is the same for both receptors: scalar * identity.
    return scalar_gain[..., np.newaxis, np.newaxis] * np.eye(
        n_receptors, dtype=np.complex128
    )


def station_uv(
    xyz,
    array_centre_xyz,
    phasecentre,
    times_mjd,
):
    """
    Project station positions onto the (u, v) plane, as OSKAR does for
    TEC-screen lookups.

    Parameters
    ----------
    xyz
        Station ITRF/ECEF positions in metres, shape ``(antenna, 3)``.
    array_centre_xyz
        ITRF/ECEF array reference position in metres, shape ``(3,)``.
        This must be the reference position the TEC screen is centred on.
    phasecentre
        Phase centre as a ``SkyCoord``.
    times_mjd
        UTC times in MJD, shape ``(time,)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Station ``u`` and ``v`` in metres, each of shape ``(time, antenna)``.
    """
    # Offsets keep the ECEF axis orientation (X towards Greenwich).
    xyz = np.asarray(xyz, dtype=float) - np.asarray(
        array_centre_xyz, dtype=float
    )

    X = xyz[:, 0]
    Y = xyz[:, 1]
    Z = xyz[:, 2]

    times = Time(times_mjd, format="mjd", scale="utc")

    # Greenwich-aligned offsets need the Greenwich hour angle, GAST - RA
    # (see OSKAR's oskar_station_beam.c), not the local hour angle.
    gast = times.sidereal_time("apparent", "greenwich").rad

    H = gast - phasecentre.ra.rad

    dec = phasecentre.dec.rad

    sinH = np.sin(H)[:, None]
    cosH = np.cos(H)[:, None]

    sinD = np.sin(dec)
    cosD = np.cos(dec)

    u = sinH * X[None, :] + cosH * Y[None, :]

    v = (
        -sinD * cosH * X[None, :]
        + sinD * sinH * Y[None, :]
        + cosD * Z[None, :]
    )

    return u, v


def nearest_time_indices(
    source_time: np.ndarray,
    target_time: np.ndarray,
) -> np.ndarray:
    """Map every target time to the nearest source time."""

    source_time = np.asarray(source_time, dtype=float)
    target_time = np.asarray(target_time, dtype=float)

    if source_time.ndim != 1 or target_time.ndim != 1:
        raise ValueError("Time coordinates must be one-dimensional.")

    if source_time.size == 0:
        raise ValueError("source_time is empty.")

    if np.any(np.diff(source_time) < 0):
        raise ValueError("source_time must be sorted.")

    right = np.searchsorted(source_time, target_time)
    right = np.clip(right, 0, source_time.size - 1)
    left = np.clip(right - 1, 0, source_time.size - 1)

    choose_left = np.abs(target_time - source_time[left]) <= np.abs(
        source_time[right] - target_time
    )

    return np.where(choose_left, left, right)
