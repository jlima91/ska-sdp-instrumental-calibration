import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.time import Time

from ska_sdp_instrumental_calibration.numpy_processors.tec_screen import (
    nearest_time_indices,
    sample_phasecentre_tec,
    screen_indices_for_times,
    station_uv,
    tec_to_jones_gains,
)


def test_should_select_screen_planes_by_elapsed_time():
    indices = screen_indices_for_times(
        solution_elapsed_s=np.array([0.0, 4.9, 5.0, 14.9, 100.0]),
        dump_elapsed_s=np.array([5.0, 15.0]),
        screen_time_interval_s=10.0,
        number_of_screens=3,
    )

    # round(t / 10), clipped to the last plane.
    np.testing.assert_array_equal(indices, [0, 0, 1, 1, 2])


def test_should_use_nearest_dump_without_screen_interval():
    indices = screen_indices_for_times(
        solution_elapsed_s=np.array([1.0, 14.0, 26.0]),
        dump_elapsed_s=np.array([5.0, 15.0, 25.0]),
        screen_time_interval_s=0.0,
        number_of_screens=5,
    )

    np.testing.assert_array_equal(indices, [0, 1, 2])


def test_should_raise_for_empty_screen_cube():
    with pytest.raises(ValueError, match="no time planes"):
        screen_indices_for_times(np.zeros(1), np.zeros(1), 10.0, 0)


def test_should_map_targets_to_nearest_source_time():
    indices = nearest_time_indices(
        source_time=np.array([0.0, 10.0, 20.0]),
        target_time=np.array([-5.0, 4.0, 6.0, 25.0]),
    )

    np.testing.assert_array_equal(indices, [0, 0, 1, 2])


def test_should_sample_screen_at_station_pixels():
    screen = np.arange(25.0).reshape(5, 5)  # (y, x), centre pixel (2, 2)

    tec = sample_phasecentre_tec(
        screen,
        station_u_m=np.array([0.0, 10.0, -20.0, 100.0]),
        station_v_m=np.array([0.0, 0.0, 10.0, 0.0]),
        pixel_size_x_m=10.0,
        pixel_size_y_m=10.0,
    )

    # Last station falls off the screen and gets zero.
    np.testing.assert_allclose(tec, [12.0, 13.0, 15.0, 0.0])


def test_should_convert_tec_to_diagonal_phase_gains():
    tec = np.array([[0.1, -0.2]])
    frequency = np.array([50e6, 100e6])

    gains = tec_to_jones_gains(tec, frequency)

    assert gains.shape == (1, 2, 2, 2, 2)
    expected_phase = -8.44797245e9 * tec[..., np.newaxis] / frequency
    np.testing.assert_allclose(gains[..., 0, 0], np.exp(1j * expected_phase))
    np.testing.assert_allclose(gains[..., 0, 0], gains[..., 1, 1])
    np.testing.assert_allclose(gains[..., 0, 1], 0)
    np.testing.assert_allclose(np.abs(gains[..., 0, 0]), 1)


def test_should_convert_tec_to_scalar_gains():
    gains = tec_to_jones_gains(np.zeros((2, 3)), np.array([1e8]), 1)

    assert gains.shape == (2, 3, 1, 1, 1)
    np.testing.assert_allclose(gains, 1)


def test_station_uv_matches_hour_angle_projection():
    time_mjd = np.array([51544.5])
    gast = (
        Time(time_mjd, format="mjd", scale="utc")
        .sidereal_time("apparent", "greenwich")
        .rad[0]
    )
    # Greenwich hour angle zero and dec 0: u = Y offset, v = Z offset.
    phasecentre = SkyCoord(ra=gast, dec=0.0, unit="rad")
    centre = np.array([1000.0, 2000.0, 3000.0])
    xyz = centre + np.array([[0.0, 0.0, 0.0], [5.0, 7.0, 11.0]])

    u, v = station_uv(xyz, centre, phasecentre, time_mjd)

    assert u.shape == v.shape == (1, 2)
    np.testing.assert_allclose(u[0], [0.0, 7.0], atol=1e-9)
    np.testing.assert_allclose(v[0], [0.0, 11.0], atol=1e-9)
