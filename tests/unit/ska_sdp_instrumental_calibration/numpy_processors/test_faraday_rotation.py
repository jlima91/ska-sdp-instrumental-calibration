import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from mock import patch

from ska_sdp_instrumental_calibration.numpy_processors.faraday_rotation import (  # noqa: E501
    FARADAY_RM_PER_TESLA_TECU,
    phasecentre_enu,
    rotation_measure_from_tec,
    station_geodetic,
    station_magnetic_field_enu,
)


def test_faraday_constant_matches_itu_r_p531():
    # 236 * B * TEC / f_GHz^2 = RM * (c / f)^2
    c = 299792458.0
    np.testing.assert_allclose(FARADAY_RM_PER_TESLA_TECU, 236e18 / c**2)


def test_should_convert_station_positions_to_geodetic():
    location = EarthLocation.from_geodetic([116.7, -10.0], [-26.8, 45.0], 300)
    xyz = np.stack([c.to_value("m") for c in location.geocentric], axis=-1)

    lon, lat, height = station_geodetic(xyz)

    np.testing.assert_allclose(np.degrees(lon), [116.7, -10.0], atol=1e-9)
    np.testing.assert_allclose(np.degrees(lat), [-26.8, 45.0], atol=1e-9)
    np.testing.assert_allclose(height, 300.0, atol=1e-6)


@patch(
    "ska_sdp_instrumental_calibration.numpy_processors."
    "faraday_rotation.ppigrf"
)
def test_should_return_igrf_field_per_station(ppigrf_mock):
    # ppigrf returns arrays of shape (n_dates, antenna).
    ppigrf_mock.igrf.return_value = (
        np.array([[1.0, 2.0]]),
        np.array([[3.0, 4.0]]),
        np.array([[5.0, 6.0]]),
    )

    field = station_magnetic_field_enu(
        np.radians([116.7, 116.8]),
        np.radians([-26.8, -26.9]),
        np.array([300.0, 400.0]),
        51544.5,
    )

    np.testing.assert_allclose(field, [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
    lon, lat, height_km, date = ppigrf_mock.igrf.call_args.args
    np.testing.assert_allclose(lon, [116.7, 116.8])
    np.testing.assert_allclose(lat, [-26.8, -26.9])
    np.testing.assert_allclose(height_km, [0.3, 0.4])
    assert (date.year, date.month, date.day) == (2000, 1, 1)


def test_phasecentre_enu_points_up_for_source_at_zenith():
    location = EarthLocation.from_geodetic(116.76, -26.82, 377.0)
    time_mjd = np.array([51546.9375])
    gast = (
        Time(time_mjd, format="mjd", scale="utc")
        .sidereal_time("apparent", "greenwich")
        .rad
    )
    # Hour angle zero and declination equal to latitude: zenith.
    phasecentre = SkyCoord(
        ra=(gast[0] + location.lon.rad) % (2 * np.pi),
        dec=location.lat.rad,
        unit="rad",
    )

    enu = phasecentre_enu(
        phasecentre,
        np.array([location.lon.rad]),
        np.array([location.lat.rad]),
        time_mjd,
    )

    assert enu.shape == (1, 1, 3)
    np.testing.assert_allclose(enu[0, 0], [0.0, 0.0, 1.0], atol=1e-12)


def test_rotation_measure_uses_field_along_propagation():
    tec = np.array([[0.01, 0.02], [0.03, -0.04]])
    field_enu_nt = np.array(
        [[10.0, 25000.0, 49000.0], [20.0, 26000.0, 48000.0]]
    )
    # Source at zenith: B_parallel is -B_up, since propagation is downwards.
    source_enu = np.broadcast_to([0.0, 0.0, 1.0], (2, 2, 3))

    rm = rotation_measure_from_tec(tec, field_enu_nt, source_enu)

    # The pipeline's sky frame rotates opposite to OSKAR's beam basis.
    expected = -FARADAY_RM_PER_TESLA_TECU * (-field_enu_nt[:, 2] * 1e-9) * tec
    np.testing.assert_allclose(rm, expected)


def test_rotation_measure_ignores_field_across_line_of_sight():
    tec = np.ones((1, 1))
    field_enu_nt = np.array([[30000.0, 0.0, 0.0]])
    # Source at zenith, field purely east: no component along the sight line.
    source_enu = np.array([[[0.0, 0.0, 1.0]]])

    rm = rotation_measure_from_tec(tec, field_enu_nt, source_enu)

    np.testing.assert_allclose(rm, 0.0)
