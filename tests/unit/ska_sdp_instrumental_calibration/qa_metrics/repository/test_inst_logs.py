import pytest
from mock import patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.inst_logs import (
    get_inst_logs_path,
    read_inst_logs,
)

LOG_FILE = "/qa/dir/ska_sdp_instrumental_calibration.log"
OPEN = "ska_sdp_instrumental_calibration.qa_metrics.repository.inst_logs.open"


def test_should_get_log_file_of_a_field(field_metadata):
    assert get_inst_logs_path(field_metadata) == LOG_FILE


@pytest.mark.parametrize("recorded_log_file", [None, ""])
def test_should_raise_if_no_log_file_is_recorded(
    build_field_metadata, recorded_log_file
):
    field_metadata = build_field_metadata(log_file=recorded_log_file)

    with pytest.raises(
        RunMetadataError, match="No log file recorded for field field_a"
    ):
        get_inst_logs_path(field_metadata)


def test_should_read_lines_of_log_file(text_files):
    text_files[LOG_FILE] = "first line\nsecond line\n"

    assert read_inst_logs(LOG_FILE) == ["first line", "second line"]


def test_should_raise_if_log_file_was_not_found():
    with pytest.raises(
        RunMetadataError, match="Log file /qa/dir/missing.log was not found"
    ):
        read_inst_logs("/qa/dir/missing.log")


def test_should_raise_if_log_file_cannot_be_read():
    with patch(OPEN, side_effect=PermissionError("denied")):
        with pytest.raises(
            RunMetadataError, match=f"Log file {LOG_FILE} cannot be read"
        ):
            read_inst_logs(LOG_FILE)
