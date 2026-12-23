import numpy as np
import pytest

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.delaytable import (
    get_delaytable_paths,
    read_delaytable,
)


def test_should_read_delaytable_written_by_export(
    delaytable, delaytable_paths
):
    actual = read_delaytable([delaytable_paths["ms_a"]])

    # Station names come back without the null the export appends
    assert list(actual.antenna_name.values) == list(
        delaytable.antenna_name.values
    )
    assert list(actual.polarization.values) == ["XX", "YY"]
    np.testing.assert_array_equal(actual.time, [100.0])
    np.testing.assert_allclose(actual.delay, delaytable.delay.isel(time=[0]))
    np.testing.assert_allclose(actual.offset, delaytable.offset.isel(time=[0]))


def test_should_concatenate_delaytables_of_all_ms_in_time_order(
    delaytable_paths,
):
    # MSs are not recorded in time order
    actual = read_delaytable(
        [delaytable_paths["ms_b"], delaytable_paths["ms_a"]]
    )

    np.testing.assert_array_equal(actual.time, [100.0, 200.0])
    np.testing.assert_allclose(
        actual.delay.sel(polarization="XX", antenna_name="station_a"),
        [10e-9, 20e-9],
    )


def test_should_raise_if_no_delaytables():
    with pytest.raises(RunMetadataError, match="No delay table recorded"):
        read_delaytable([])


def test_should_raise_if_delaytable_was_not_produced():
    with pytest.raises(
        RunMetadataError,
        match="Delay table /qa/dir/missing.h5parm was not produced",
    ):
        read_delaytable(["/qa/dir/missing.h5parm"])


def test_should_raise_if_delaytable_is_corrupt(h5parm_files):
    h5parm_files["/qa/dir/corrupt.h5parm"] = OSError("file signature")

    with pytest.raises(
        RunMetadataError,
        match="Delay table /qa/dir/corrupt.h5parm cannot be read",
    ):
        read_delaytable(["/qa/dir/corrupt.h5parm"])


def test_should_raise_if_delaytable_has_no_clock_soltab(h5parm_files):
    h5parm_files["/qa/dir/no_clock.h5parm"] = {}

    with pytest.raises(
        RunMetadataError,
        match="Delay table /qa/dir/no_clock.h5parm cannot be read",
    ):
        read_delaytable(["/qa/dir/no_clock.h5parm"])


def test_should_raise_if_delaytable_axes_are_not_time_ant_pol(
    h5parm_files, delaytable_paths
):
    path = delaytable_paths["ms_a"]
    soltab = h5parm_files[path]["sol000/clock000"]
    soltab["val"].attrs["AXES"] = np.bytes_("ant,time,pol")

    with pytest.raises(RunMetadataError, match="has axes ant,time,pol"):
        read_delaytable([path])


def test_should_raise_if_delaytables_have_different_stations(
    h5parm_files, delaytable, delaytable_paths, delaytable_h5parm
):
    other_path = "/qa/dir/other-delaytable.h5parm"
    h5parm_files[other_path] = delaytable_h5parm(
        delaytable.isel(time=[1]).assign_coords(
            antenna_name=["station_a", "station_c"]
        )
    )

    with pytest.raises(RunMetadataError, match="not have the same stations"):
        read_delaytable([delaytable_paths["ms_a"], other_path])


def test_should_get_delaytable_of_each_ms(build_field_metadata):
    field_metadata = build_field_metadata(
        delaytable={
            "ms_a": "/qa/dir/ms_a-delaytable.h5parm",
            "ms_b": "/qa/dir/ms_b-delaytable.h5parm",
        }
    )

    assert get_delaytable_paths(field_metadata) == [
        "/qa/dir/ms_a-delaytable.h5parm",
        "/qa/dir/ms_b-delaytable.h5parm",
    ]


def test_should_get_no_delaytable_if_none_is_recorded(
    build_field_metadata,
):
    # Not an error here: the reader raises for an empty list
    field_metadata = build_field_metadata(delaytable=None)

    assert get_delaytable_paths(field_metadata) == []
