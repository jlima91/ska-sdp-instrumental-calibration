import numpy as np
import pytest
import xarray as xr
from dask.base import tokenize

from ska_sdp_instrumental_calibration.data_managers.msv4 import (
    MSv4Node,
    field_name_without_xradio_suffix,
    msv4_time_to_mjd_seconds,
)


@pytest.mark.parametrize(
    "field_name, expected",
    [
        ("CAL_FIELD_0", "CAL_FIELD"),
        ("3C286_12", "3C286"),
        # Only the last suffix is the field id added by xradio
        ("FIELD_2_3", "FIELD_2"),
        ("J1939-6342_1", "J1939-6342"),
        # Unnamed MSv2 field
        ("_0", "UNKNOWN_FIELD"),
        ("NO_SUFFIX", "NO_SUFFIX"),
    ],
)
def test_should_remove_xradio_field_id_suffix(field_name, expected):
    assert field_name_without_xradio_suffix(field_name) == expected


def test_should_convert_msv4_time_to_mjd_seconds():
    np.testing.assert_array_equal(
        msv4_time_to_mjd_seconds(np.array([0.0, 1.0])),
        [3506716800.0, 3506716801.0],
    )


@pytest.mark.parametrize("data_groups", [{}, {"base": {}, "model": {}}])
def test_should_require_a_single_data_group(make_ms_xdt, data_groups):
    tree = make_ms_xdt().tree.copy(deep=False)
    tree.attrs = {**tree.attrs, "data_groups": data_groups}

    with pytest.raises(ValueError, match="Expected a single data group"):
        MSv4Node(tree)


def test_should_read_variables_by_role(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    assert ms_xdt.data_group_name == "base"
    assert ms_xdt.data_group["correlated_data"] == "VISIBILITY"
    assert ms_xdt.correlated_data.name == "VISIBILITY"
    assert ms_xdt.flag.name == "FLAG"
    assert ms_xdt.weight.name == "WEIGHT"
    assert ms_xdt.uvw.name == "UVW"
    with pytest.raises(TypeError):
        ms_xdt.data_group["flag"] = "OTHER"


def test_should_give_access_to_the_datatree(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    assert isinstance(ms_xdt.tree, xr.DataTree)
    assert ms_xdt.ds.VISIBILITY.data is ms_xdt.tree.ds.VISIBILITY.data
    assert ms_xdt["VISIBILITY"].data is ms_xdt.tree.ds.VISIBILITY.data
    assert isinstance(ms_xdt["antenna_xds"], xr.DataTree)
    assert set(ms_xdt.children) == {"antenna_xds", "field_and_source_base_xds"}
    assert ms_xdt.attrs["type"] == "visibility"
    xr.testing.assert_identical(ms_xdt.to_dataset(), ms_xdt.tree.to_dataset())


def test_should_negate_uvw_for_prediction(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    uvw = ms_xdt.uvw_for_prediction

    np.testing.assert_array_equal(uvw.values, -ms_xdt.ds.UVW.values)
    assert uvw.attrs == ms_xdt.ds.UVW.attrs


def test_should_read_field_and_phase_centre(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    assert ms_xdt.field_name == "field_0"
    assert ms_xdt.phase_centre.frame.name == "icrs"
    direction = ms_xdt["field_and_source_base_xds"].ds
    expected = direction.FIELD_PHASE_CENTER_DIRECTION.values[0]
    np.testing.assert_allclose(
        [ms_xdt.phase_centre.ra.rad, ms_xdt.phase_centre.dec.rad], expected
    )
    np.testing.assert_array_equal(ms_xdt.delay_directions, expected)


def test_should_raise_for_unsupported_phase_centre_frame(make_ms_xdt):
    ms_xdt = make_ms_xdt()
    ms_xdt["field_and_source_base_xds"].ds.FIELD_PHASE_CENTER_DIRECTION.attrs[
        "frame"
    ] = "galactic"

    with pytest.raises(NotImplementedError, match="frame 'galactic'"):
        _ = ms_xdt.phase_centre


def test_should_read_antennas_and_array_location(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    antenna_xds = ms_xdt["antenna_xds"].ds
    np.testing.assert_array_equal(ms_xdt.antenna_names, ["a0", "a1", "a2"])
    np.testing.assert_allclose(
        [c.to_value("m") for c in ms_xdt.array_location.geocentric],
        antenna_xds.ANTENNA_POSITION.values[0],
    )
    antenna1, antenna2 = ms_xdt.baseline_antenna_indices
    # Baselines keep the antenna order of the data
    np.testing.assert_array_equal(antenna1, [0, 2, 0])
    np.testing.assert_array_equal(antenna2, [1, 1, 2])


def test_should_require_a_phased_array_for_the_station_layout(make_ms_xdt):
    with pytest.raises(ValueError, match="no phased_array_xds"):
        _ = make_ms_xdt().station_layout


def test_should_return_new_nodes_with_correlated_data(make_ms_xdt):
    ms_xdt = make_ms_xdt()
    doubled = (2 * ms_xdt.correlated_data).transpose("polarization", ...)

    replaced = ms_xdt.with_correlated_data(doubled)

    assert isinstance(replaced, MSv4Node)
    np.testing.assert_array_equal(
        replaced.correlated_data.values, 2 * ms_xdt.correlated_data.values
    )
    assert replaced.correlated_data.dims == ms_xdt.correlated_data.dims
    assert replaced.flag.data is ms_xdt.flag.data
    assert set(replaced.children) == set(ms_xdt.children)
    # The input is left untouched
    assert not np.array_equal(
        replaced.correlated_data.values, ms_xdt.correlated_data.values
    )


def test_should_raise_replacing_correlated_data_on_other_coords(make_ms_xdt):
    ms_xdt = make_ms_xdt()
    shifted = ms_xdt.correlated_data.assign_coords(
        frequency=ms_xdt.ds.frequency.values + 1
    )

    with pytest.raises(ValueError, match="frequency coordinate differs"):
        ms_xdt.with_correlated_data(shifted)
    with pytest.raises(ValueError, match="dims"):
        ms_xdt.with_correlated_data(ms_xdt.correlated_data.isel(time=0))


def test_should_assign_variables_to_a_new_node(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    assigned = ms_xdt.assign({"EXTRA": ms_xdt.flag})

    assert isinstance(assigned, MSv4Node)
    assert "EXTRA" in assigned.ds
    assert "EXTRA" not in ms_xdt.ds
    assert assigned.data_group == ms_xdt.data_group


def test_should_tokenize_as_the_datatree(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    assert tokenize(ms_xdt) == tokenize(MSv4Node(ms_xdt.tree))
    assert tokenize(ms_xdt) != tokenize(
        ms_xdt.with_correlated_data(2 * ms_xdt.correlated_data)
    )


def test_should_return_new_nodes_with_flags(make_ms_xdt):
    ms_xdt = make_ms_xdt()
    flagged = xr.ones_like(ms_xdt.flag, dtype=np.uint8).transpose(
        "polarization", ...
    )

    replaced = ms_xdt.with_flag(flagged)

    assert isinstance(replaced, MSv4Node)
    assert replaced.flag.name == "FLAG"
    assert replaced.flag.dtype == ms_xdt.flag.dtype
    assert replaced.flag.dims == ms_xdt.flag.dims
    assert replaced.flag.values.all()
    assert replaced.correlated_data.data is ms_xdt.correlated_data.data
    # The input is left untouched
    assert not np.array_equal(replaced.flag.values, ms_xdt.flag.values)


def test_should_raise_replacing_flags_on_other_coords(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    with pytest.raises(ValueError, match="Flag dims"):
        ms_xdt.with_flag(ms_xdt.flag.isel(time=0))


def test_should_read_antenna_positions_in_antenna_order(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    assert ms_xdt.antenna_positions.shape == (ms_xdt.antenna_names.size, 3)
    np.testing.assert_allclose(
        ms_xdt.antenna_positions[0],
        [c.to_value("m") for c in ms_xdt.array_location.geocentric],
    )


def test_should_read_station_names_or_else_antenna_names(make_ms_xdt):
    tree = make_ms_xdt().tree.copy(deep=False)
    antenna = (
        tree["antenna_xds"]
        .to_dataset()
        .drop_vars("station_name", errors="ignore")
    )
    tree["antenna_xds"] = xr.DataTree(antenna)
    np.testing.assert_array_equal(
        MSv4Node(tree).station_names, antenna.antenna_name.values
    )

    stations = [f"station{i}" for i in range(antenna.antenna_name.size)]
    tree["antenna_xds"] = xr.DataTree(
        antenna.assign_coords(station_name=("antenna_name", stations))
    )
    np.testing.assert_array_equal(MSv4Node(tree).station_names, stations)


def test_should_give_times_in_mjd_seconds(make_ms_xdt):
    ms_xdt = make_ms_xdt()

    np.testing.assert_array_equal(
        ms_xdt.time_mjd_seconds,
        msv4_time_to_mjd_seconds(ms_xdt.ds.time.values),
    )
