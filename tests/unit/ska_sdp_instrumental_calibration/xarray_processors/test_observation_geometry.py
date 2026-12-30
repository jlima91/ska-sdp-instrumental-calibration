import numpy as np
import pytest
from mock import MagicMock, Mock

from ska_sdp_instrumental_calibration.xarray_processors.ionosphere_solvers import (  # noqa: E501
    ObservationGeometry,
)


def _vis(**msv2_meta):
    vis = MagicMock(name="vis", attrs={"meta": {"MSV2": msv2_meta}})
    vis.configuration.xyz.data = np.zeros((2, 3))
    vis.coords = {"time": Mock(data=[10.0, 20.0])}
    vis.__getitem__.return_value = Mock(values=[5.0, 5.0])
    return vis


def test_should_create_geometry_from_visibility():
    vis = _vis(ARRAY_CENTER=[1.0, 2.0, 3.0])

    geometry = ObservationGeometry.from_visibility(vis)

    np.testing.assert_array_equal(geometry.array_centre, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(geometry.times, [10.0, 20.0])
    assert geometry.station_xyz.shape == (2, 3)
    assert geometry.phase_centre is vis.phasecentre
    assert geometry.integration_time == 5.0


def test_should_create_geometry_from_msv4():
    ms_xdt = Mock(name="ms_xdt")

    geometry = ObservationGeometry.from_msv4(ms_xdt, [1.0, 2.0, 3.0])

    np.testing.assert_array_equal(geometry.array_centre, [1.0, 2.0, 3.0])
    assert geometry.station_xyz is ms_xdt.antenna_positions
    assert geometry.phase_centre is ms_xdt.phase_centre
    assert geometry.times is ms_xdt.time_mjd_seconds
    assert geometry.integration_time is ms_xdt.integration_time


def test_should_raise_without_array_centre():
    with pytest.raises(ValueError, match="no array reference position"):
        ObservationGeometry.from_visibility(_vis())
    with pytest.raises(ValueError, match="no array reference position"):
        ObservationGeometry.from_msv4(Mock(), None)


def test_should_raise_for_invalid_array_centre():
    with pytest.raises(ValueError, match="three ITRF coordinates"):
        ObservationGeometry.from_msv4(Mock(), [1.0, 2.0])
