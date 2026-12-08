import json

import numpy as np
import pytest

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.pre_flagging import (  # noqa: E501
    get_pre_flagging_paths,
    read_pre_flagging,
    write_pre_flagging,
)


def test_should_read_pre_flagging_counts_of_each_ms(
    pre_flagging_counts, pre_flagging_path
):
    other_path = "/qa/dir/derived/ms_b/pre-flagging-data.json"
    write_pre_flagging({**pre_flagging_counts, "flagged": [0, 1]}, other_path)

    counts = read_pre_flagging([pre_flagging_path, other_path], nstations=2)

    assert len(counts) == 2
    np.testing.assert_array_equal(counts[0]["flagged"], [2, 0])
    np.testing.assert_array_equal(counts[1]["flagged"], [0, 1])
    assert counts[0]["nchannels"] == 2


def test_should_raise_if_no_pre_flagging_files():
    with pytest.raises(RunMetadataError, match="No pre-flagging data"):
        read_pre_flagging([], nstations=2)


def test_should_raise_if_pre_flagging_file_was_not_produced():
    with pytest.raises(
        RunMetadataError,
        match="Pre-flagging data /qa/dir/missing.json was not produced",
    ):
        read_pre_flagging(["/qa/dir/missing.json"], nstations=2)


def test_should_raise_if_counts_are_not_one_per_station(pre_flagging_path):
    with pytest.raises(RunMetadataError, match="2 flagged counts for 3"):
        read_pre_flagging([pre_flagging_path], nstations=3)


def test_should_raise_if_pre_flagging_file_cannot_be_read(text_files):
    # A file left half written by a failed export
    text_files["/qa/dir/a.json"] = '{"flagged": [1'

    with pytest.raises(
        RunMetadataError, match="Pre-flagging data /qa/dir/a.json cannot be"
    ):
        read_pre_flagging(["/qa/dir/a.json"], nstations=1)


def test_should_raise_if_pre_flagging_counts_are_missing(text_files):
    text_files["/qa/dir/a.json"] = json.dumps({"flagged": [1], "total": [2]})

    with pytest.raises(
        RunMetadataError, match="has no unsolvable, nchannels counts"
    ):
        read_pre_flagging(["/qa/dir/a.json"], nstations=1)


def test_should_get_pre_flagging_data_of_each_ms(build_field_metadata):
    field_metadata = build_field_metadata(
        pre_flagging={
            "ms_a": "/qa/dir/derived/ms_a/pre-flagging-data.json",
            "ms_b": "/qa/dir/derived/ms_b/pre-flagging-data.json",
        }
    )

    assert get_pre_flagging_paths(field_metadata) == [
        "/qa/dir/derived/ms_a/pre-flagging-data.json",
        "/qa/dir/derived/ms_b/pre-flagging-data.json",
    ]


def test_should_get_no_pre_flagging_data_if_none_is_recorded(
    build_field_metadata,
):
    # Not an error here: the reader raises for an empty list
    field_metadata = build_field_metadata(pre_flagging=None)

    assert get_pre_flagging_paths(field_metadata) == []


def test_should_write_pre_flagging_counts_as_json(
    text_files, pre_flagging_counts
):
    output_path = "/qa/dir/derived/ms_a/pre-flagging-data.json"

    write_pre_flagging(pre_flagging_counts, output_path)

    assert json.loads(text_files[output_path]) == pre_flagging_counts


def test_should_read_back_written_pre_flagging(
    pre_flagging_counts, pre_flagging_path
):
    # The writer and reader share the file layout
    (counts,) = read_pre_flagging([pre_flagging_path], nstations=2)

    for key in ("flagged", "total", "unsolvable"):
        np.testing.assert_array_equal(counts[key], pre_flagging_counts[key])
    assert counts["nchannels"] == 2
