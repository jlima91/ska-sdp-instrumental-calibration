"""
Pure numpy helpers for Faraday rotation from TEC and the geomagnetic field.
"""

import numpy as np
import ppigrf
from astropy import constants as const
from astropy.coordinates import EarthLocation
from astropy.time import Time

__all__ = [
    "FARADAY_RM_PER_TESLA_TECU",
    "phasecentre_enu",
    "rotation_measure_from_tec",
    "station_geodetic",
    "station_magnetic_field_enu",
]


# ITU-R P.531 eq. 2, as used by OSKAR's TEC-screen Faraday kernel:
# angle [rad] = 236 * B_parallel [T] * TEC [TECU] / f [GHz]^2.
# With angle = RM * lambda^2, RM [rad/m^2] = 236e18 / c^2 * B * TEC.
FARADAY_RM_PER_TESLA_TECU = (
    2.36e2 * 1e18 / const.c.value**2  # pylint: disable=E1101
)


def station_geodetic(
    xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert station ITRF positions to WGS84 geodetic coordinates.

    Parameters
    ----------
    xyz
        Station ITRF/ECEF positions in metres, shape ``(antenna, 3)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Longitude and latitude in radians, and height above the ellipsoid
        in metres, each of shape ``(antenna,)``.
    """
    xyz = np.asarray(xyz, dtype=float)
    location = EarthLocation.from_geocentric(
        xyz[:, 0], xyz[:, 1], xyz[:, 2], unit="m"
    )
    lon, lat, height = location.to_geodetic("WGS84")
    return (
        np.asarray(lon.rad),
        np.asarray(lat.rad),
        np.asarray(height.to_value("m")),
    )


def station_magnetic_field_enu(
    lon_rad: np.ndarray,
    lat_rad: np.ndarray,
    height_m: np.ndarray,
    time_mjd: float,
) -> np.ndarray:
    """
    Evaluate the IGRF-14 geomagnetic field at each station.

    This matches OSKAR, which evaluates IGRF once per station at its
    geodetic ground position for the observation date.

    Parameters
    ----------
    lon_rad, lat_rad
        Geodetic longitude and latitude in radians, shape ``(antenna,)``.
    height_m
        Height above the WGS84 ellipsoid in metres, shape ``(antenna,)``.
    time_mjd
        UTC date of the observation as MJD (days).

    Returns
    -------
    np.ndarray
        Field (east, north, up) in nT, shape ``(antenna, 3)``.
    """
    date = Time(time_mjd, format="mjd", scale="utc").to_datetime()
    # ppigrf returns arrays of shape (n_dates, antenna); there is one date.
    b_east, b_north, b_up = ppigrf.igrf(
        np.degrees(lon_rad),
        np.degrees(lat_rad),
        np.asarray(height_m) / 1000.0,
        date,
    )
    return np.stack(
        [np.ravel(b_east), np.ravel(b_north), np.ravel(b_up)], axis=-1
    )


def phasecentre_enu(
    phasecentre,
    lon_rad: np.ndarray,
    lat_rad: np.ndarray,
    times_mjd: np.ndarray,
) -> np.ndarray:
    """
    Unit vector towards the phase centre in each station's local ENU frame.

    The hour angle uses Greenwich apparent sidereal time plus the station
    longitude, consistent with the TEC-screen geometry.

    Parameters
    ----------
    phasecentre
        Phase centre as a ``SkyCoord``.
    lon_rad, lat_rad
        Station geodetic longitude and latitude in radians,
        shape ``(antenna,)``.
    times_mjd
        UTC times in MJD (days), shape ``(time,)``.

    Returns
    -------
    np.ndarray
        Direction cosines (east, north, up), shape ``(time, antenna, 3)``.
    """
    gast = (
        Time(times_mjd, format="mjd", scale="utc")
        .sidereal_time("apparent", "greenwich")
        .rad
    )
    ra = phasecentre.ra.rad
    dec = phasecentre.dec.rad

    # Local hour angle, shape (time, antenna).
    ha = gast[:, np.newaxis] + lon_rad[np.newaxis, :] - ra
    sin_lat = np.sin(lat_rad)[np.newaxis, :]
    cos_lat = np.cos(lat_rad)[np.newaxis, :]

    east = -np.cos(dec) * np.sin(ha)
    north = cos_lat * np.sin(dec) - sin_lat * np.cos(dec) * np.cos(ha)
    up = sin_lat * np.sin(dec) + cos_lat * np.cos(dec) * np.cos(ha)
    return np.stack([east, north, up], axis=-1)


def rotation_measure_from_tec(
    tec: np.ndarray,
    field_enu_nt: np.ndarray,
    source_enu: np.ndarray,
) -> np.ndarray:
    """
    Station rotation measures from TEC and the geomagnetic field.

    This is the Faraday rotation OSKAR applies with a TEC screen
    (``oskar_evaluate_tec_screen.h``, ITU-R P.531 eq. 2). The field is
    projected on the propagation direction (source to observer), so
    ``B_parallel = -(s . B)`` with ``s`` the direction to the source, and
    OSKAR's rotation angle is ``236e18 / c^2 * B_parallel[T] * TEC[TECU] *
    lambda^2``.

    The returned RM is the negative of OSKAR's coefficient. OSKAR applies
    the rotation in its station beam basis, while the pipeline applies
    ``generate_rotation_matrices`` in the sky frame of the beam model
    (E = Beam @ R), which rotates in the opposite sense. This assumes a
    beam model is used in prediction; without one, R acts in the feed
    frame, where OSKAR's own sign applies.

    Parameters
    ----------
    tec
        TEC in TECU, shape ``(time, antenna)``.
    field_enu_nt
        Geomagnetic field (east, north, up) in nT, shape ``(antenna, 3)``.
    source_enu
        Unit vectors towards the source (east, north, up), shape
        ``(time, antenna, 3)``.

    Returns
    -------
    np.ndarray
        Rotation measures in rad/m^2, shape ``(time, antenna)``.
    """
    # Field along the propagation direction, nT -> T.
    b_parallel_t = (
        -np.sum(
            np.asarray(source_enu)
            * np.asarray(field_enu_nt)[np.newaxis, :, :],
            axis=-1,
        )
        * 1e-9
    )

    # Negated: OSKAR's rotation is in the beam basis, the pipeline's R is
    # in the beam model's sky frame, which has the opposite handedness.
    return -FARADAY_RM_PER_TESLA_TECU * b_parallel_t * np.asarray(tec)
