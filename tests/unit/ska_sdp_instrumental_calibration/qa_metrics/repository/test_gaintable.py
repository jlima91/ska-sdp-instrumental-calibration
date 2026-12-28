import numpy as np
import pytest
from mock import patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.gaintable import (
    get_bandpass_gaintable_paths,
    get_final_gaintable_path,
    get_initial_bandpass_gaintable_paths,
    read_gaintable,
)

CREATE_GAINTABLE_FROM_H5PARM = (
    "ska_sdp_instrumental_calibration.qa_metrics.repository.gaintable"
    ".create_gaintable_from_h5parm"
)


def _gaintable_h5parm(gaintable):
    """Groups and datasets h5py reads from the H5parm of a gaintable."""
    return {"sol000": {"amplitude000": {"time": gaintable.time.data}}}


def test_should_read_gaintable_with_an_unknown_solution_interval(
    h5parm_files, gaintable
):
    h5parm_files["/qa/dir/a.h5parm"] = _gaintable_h5parm(gaintable)

    with patch(
        CREATE_GAINTABLE_FROM_H5PARM, return_value=gaintable
    ) as create_mock:
        actual = read_gaintable(["/qa/dir/a.h5parm"])

    assert actual is gaintable
    path, interval = create_mock.call_args.args
    assert path == "/qa/dir/a.h5parm"
    # The solution interval is not stored in the H5parm
    assert interval.shape == (2,)
    assert np.isnan(interval).all()


def test_should_read_a_gaintable_once_for_the_same_path(
    h5parm_files, gaintable
):
    h5parm_files["/qa/dir/a.h5parm"] = _gaintable_h5parm(gaintable)

    with patch(
        CREATE_GAINTABLE_FROM_H5PARM, return_value=gaintable
    ) as create_mock:
        first = read_gaintable(["/qa/dir/a.h5parm"])
        second = read_gaintable(["/qa/dir/a.h5parm"])

    # A single gaintable is returned as read, with no concatenation
    assert first is second
    create_mock.assert_called_once()


def test_should_concatenate_gaintables_in_time_order(h5parm_files, gaintable):
    # Gaintables are not given in time order
    gaintables = {
        "/qa/dir/later.h5parm": gaintable.assign_coords(time=[30.0, 40.0]),
        "/qa/dir/a.h5parm": gaintable,
    }
    for path, written in gaintables.items():
        h5parm_files[path] = _gaintable_h5parm(written)

    with patch(
        CREATE_GAINTABLE_FROM_H5PARM,
        side_effect=lambda path, interval: gaintables[path],
    ):
        actual = read_gaintable(list(gaintables))

    np.testing.assert_array_equal(actual.time, [10.0, 20.0, 30.0, 40.0])
    assert list(actual.antenna_name.values) == list(
        gaintable.antenna_name.values
    )


def test_should_raise_if_no_gaintables():
    with pytest.raises(RunMetadataError, match="No gaintable recorded"):
        read_gaintable([])


def test_should_raise_if_gaintable_was_not_produced():
    with pytest.raises(
        RunMetadataError,
        match="Gaintable /qa/dir/missing.h5parm was not produced",
    ):
        read_gaintable(["/qa/dir/missing.h5parm"])


def test_should_raise_if_gaintable_is_corrupt(h5parm_files):
    h5parm_files["/qa/dir/corrupt.h5parm"] = OSError("file signature")

    with pytest.raises(
        RunMetadataError,
        match="Gaintable /qa/dir/corrupt.h5parm cannot be read",
    ):
        read_gaintable(["/qa/dir/corrupt.h5parm"])


def test_should_raise_if_gaintable_has_no_gain_soltab(h5parm_files):
    h5parm_files["/qa/dir/no_soltab.h5parm"] = {"sol000": {}}

    with pytest.raises(
        RunMetadataError,
        match="Gaintable /qa/dir/no_soltab.h5parm cannot be read",
    ):
        read_gaintable(["/qa/dir/no_soltab.h5parm"])


def test_should_raise_if_gaintables_have_different_stations(
    h5parm_files, gaintable
):
    gaintables = {
        "/qa/dir/a.h5parm": gaintable,
        "/qa/dir/other.h5parm": gaintable.assign_coords(
            time=[30.0, 40.0], antenna_name=["station_a", "station_c"]
        ),
    }
    for path, written in gaintables.items():
        h5parm_files[path] = _gaintable_h5parm(written)

    with (
        patch(
            CREATE_GAINTABLE_FROM_H5PARM,
            side_effect=lambda path, interval: gaintables[path],
        ),
        pytest.raises(RunMetadataError, match="not have the same stations"),
    ):
        read_gaintable(list(gaintables))


def test_should_not_cache_errors(h5parm_files, gaintable):
    # A gaintable that could not be read is read again on the next query
    path = "/qa/dir/late.h5parm"

    with pytest.raises(RunMetadataError, match="was not produced"):
        read_gaintable([path])

    h5parm_files[path] = _gaintable_h5parm(gaintable)

    with patch(CREATE_GAINTABLE_FROM_H5PARM, return_value=gaintable):
        assert list(read_gaintable([path]).time.values) == [10.0, 20.0]


def test_should_get_final_gaintable_of_a_field(field_metadata):
    assert get_final_gaintable_path(field_metadata) == "/qa/dir/field_a.h5parm"


@pytest.mark.parametrize("recorded_final_gaintable", [None, ""])
def test_should_raise_if_no_final_gaintable_is_recorded(
    build_field_metadata, recorded_final_gaintable
):
    field_metadata = build_field_metadata(
        final_gaintable=recorded_final_gaintable
    )

    with pytest.raises(
        RunMetadataError, match="No final gaintable recorded for field field_a"
    ):
        get_final_gaintable_path(field_metadata)


def test_should_get_bandpass_gaintable_of_each_ms(build_field_metadata):
    field_metadata = build_field_metadata(
        bandpass_gaintable={
            "ms_a": "/qa/dir/ms_a-bandpass.h5parm",
            "ms_b": "/qa/dir/ms_b-bandpass.h5parm",
        }
    )

    assert get_bandpass_gaintable_paths(field_metadata) == [
        "/qa/dir/ms_a-bandpass.h5parm",
        "/qa/dir/ms_b-bandpass.h5parm",
    ]


def test_should_get_no_bandpass_gaintable_if_none_is_recorded(
    build_field_metadata,
):
    # Not an error here: the reader raises for an empty list
    field_metadata = build_field_metadata(bandpass_gaintable=None)

    assert get_bandpass_gaintable_paths(field_metadata) == []


def test_should_get_initial_bandpass_gaintable_of_each_ms(
    build_field_metadata,
):
    # The bandpass gaintable is recorded too: only the initial one is got
    field_metadata = build_field_metadata(
        initial_bandpass_gaintable={
            "ms_a": "/qa/dir/ms_a-bandpass_initialisation.h5parm",
            "ms_b": "/qa/dir/ms_b-bandpass_initialisation.h5parm",
        }
    )

    assert get_initial_bandpass_gaintable_paths(field_metadata) == [
        "/qa/dir/ms_a-bandpass_initialisation.h5parm",
        "/qa/dir/ms_b-bandpass_initialisation.h5parm",
    ]


def test_should_get_no_initial_bandpass_gaintable_if_none_is_recorded(
    build_field_metadata,
):
    # Not an error here: the reader raises for an empty list. The bandpass
    # gaintable is still recorded, but is not the initial one
    field_metadata = build_field_metadata(initial_bandpass_gaintable=None)

    assert get_initial_bandpass_gaintable_paths(field_metadata) == []
