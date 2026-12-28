import logging
import time

import dask
import dask.array as da
import pytest
from dask.distributed import Client, LocalCluster

from ska_sdp_instrumental_calibration.scheduler.task_tracing import (
    TaskMap,
    add_trace_tags_to_logs,
    find_ms_prefix,
    trace_task_logs,
)


@pytest.fixture
def client():
    with LocalCluster(
        n_workers=2, threads_per_worker=1, dashboard_address=None
    ) as cluster:
        with Client(cluster) as client:
            yield client


def test_should_link_lines_of_tasks_on_cluster_workers(client, caplog):
    # Defined here so that it is sent to the workers by value
    def log_block(block):
        logging.getLogger("some_library").warning("block")
        return block + 1

    client.forward_logging()
    add_trace_tags_to_logs()

    task_map = TaskMap()
    arrays = []
    for ms_prefix, start in [("ms_a", 0), ("ms_b", 100)]:
        array = da.arange(start, start + 8, chunks=2)
        array = array.map_blocks(log_block, dtype=int, meta=array._meta) * 2
        task_map.record(ms_prefix, [array], [])
        arrays.append(array)

    with trace_task_logs(client):
        dask.compute(*arrays)

    def lines():
        return [r for r in caplog.records if r.name == "some_library"]

    # The logs of the workers can arrive after the results
    deadline = time.monotonic() + 10
    while len(lines()) < 8 and time.monotonic() < deadline:
        time.sleep(0.05)

    names = task_map.to_dict()
    ms_prefixes = [
        find_ms_prefix(names, record.tags.removeprefix("task:"))
        for record in lines()
    ]
    assert sorted(ms_prefixes) == ["ms_a"] * 4 + ["ms_b"] * 4
