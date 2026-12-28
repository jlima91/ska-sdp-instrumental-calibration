import logging

import dask
import dask.array as da
import pytest

from ska_sdp_instrumental_calibration.scheduler.deferred_tasks import (
    DeferredTask,
)
from ska_sdp_instrumental_calibration.scheduler.task_manager import (
    _TaskManager,
)
from ska_sdp_instrumental_calibration.scheduler.task_tracing import (
    TaskMap,
    add_trace_tags_to_logs,
    find_ms_prefix,
    ms_scope,
    trace_task_logs,
)

# Not of this package, as the logger of a library called by a task
library_logger = logging.getLogger("some_library")


class RecordTags(logging.Handler):
    """Handler that keeps the message and tags of each record."""

    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append((record.getMessage(), getattr(record, "tags", "")))


@pytest.fixture
def handlers():
    """Two handlers of the root logger, as the console and the log file."""
    root = logging.getLogger()
    record_factory = logging.getLogRecordFactory()
    handlers = [RecordTags(), RecordTags()]
    for handler in handlers:
        root.addHandler(handler)
    yield handlers
    for handler in handlers:
        root.removeHandler(handler)
    logging.setLogRecordFactory(record_factory)


def log_block(block):
    library_logger.warning("block")
    return block + 1


def log_total(array):
    library_logger.warning("total")
    return array.sum()


def build(start):
    """Array of 4 chunks, each logging one line when computed."""
    array = da.arange(start, start + 8, chunks=2)
    return array.map_blocks(log_block, dtype=int, meta=array._meta)


def test_should_tag_lines_with_the_ms_of_the_scope_once_per_handler(handlers):
    add_trace_tags_to_logs()
    add_trace_tags_to_logs()

    library_logger.warning("before")
    with ms_scope("ms_a"):
        library_logger.warning("stage")
        library_logger.warning("phase", extra={"tags": "sdpPhase:X"})
    library_logger.warning("after")

    for handler in handlers:
        assert handler.lines == [
            ("before", ""),
            ("stage", "ms:ms_a"),
            ("phase", "sdpPhase:X,ms:ms_a"),
            ("after", ""),
        ]


def test_should_reset_the_ms_if_a_stage_fails(handlers):
    add_trace_tags_to_logs()

    with pytest.raises(ValueError):
        with ms_scope("ms_a"):
            raise ValueError
    library_logger.warning("after")

    assert handlers[0].lines == [("after", "")]


def test_should_map_tasks_to_their_ms_and_leave_out_shared_tasks():
    shared = da.ones(4, chunks=2)
    array_a, array_b = shared + 1, shared + 2
    task_a = DeferredTask(log_total, array_a * 3)

    task_map = TaskMap()
    task_map.record("ms_a", [array_a, "not a dask array", None], [task_a])
    task_map.record("ms_b", [array_b], [])
    names = task_map.to_dict()

    assert names[array_a.name] == "ms_a"
    assert names[array_b.name] == "ms_b"
    assert names[task_a.name] == "ms_a"
    # Only an input of the task, not an output of the stage
    assert names[(array_a * 3).name] == "ms_a"
    assert shared.name not in names


@pytest.mark.parametrize(
    "task_name, expected",
    [
        ("solve-1a2b", "ms_a"),
        ("read-multiply-solve-1a2b", "ms_a"),
        ("solve-ffff", None),
        ("read-solve-1a", None),
        ("", None),
    ],
)
def test_should_find_ms_of_a_task_and_of_a_fused_task(task_name, expected):
    assert find_ms_prefix({"solve-1a2b": "ms_a"}, task_name) == expected


@pytest.mark.parametrize("fuse", [None, False])
def test_should_link_lines_of_tasks_on_local_threads(handlers, fuse):
    add_trace_tags_to_logs()
    task_map = TaskMap()
    task_manager = _TaskManager()
    for ms_prefix, start in [("ms_a", 0), ("ms_b", 100)]:
        array = build(start) * 2
        task = DeferredTask(log_total, array)
        task_map.record(ms_prefix, [], [task])
        task_manager.register(task)

    with dask.config.set({"optimization.fuse.active": fuse}):
        with trace_task_logs(None):
            totals = task_manager.compute()

    assert totals == (72, 1672)
    names = task_map.to_dict()
    lines = [
        (message, find_ms_prefix(names, tags.removeprefix("task:")))
        for message, tags in handlers[0].lines
    ]
    assert sorted(lines) == sorted(
        [("block", "ms_a"), ("block", "ms_b")] * 4
        + [("total", "ms_a"), ("total", "ms_b")]
    )


def test_should_name_tasks_nested_in_the_arguments_of_a_task(handlers):
    add_trace_tags_to_logs()
    array = build(0)
    task = DeferredTask(log_total, array)

    # Without persisting the array first, dask nests its tasks
    with trace_task_logs(None):
        assert task.delayed(**task.dask_params).compute() == 36

    tags = [tags for message, tags in handlers[0].lines if message == "block"]
    assert len(tags) == 4
    assert all(array.name in tag for tag in tags)


def test_should_not_change_the_dask_scheduler_after_computing():
    with trace_task_logs(None):
        assert dask.config.get("scheduler", None) is not None
    assert dask.config.get("scheduler", None) is None
