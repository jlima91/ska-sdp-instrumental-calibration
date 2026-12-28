"""
Links the log lines of a run to the measurement set (MS) they belong to,
without the stages or processing functions knowing about it.

Lines logged by a stage, while it builds the dask graph, have the MS the
runner called it for in their tags, e.g. ``ms:obs_1``. See :func:`ms_scope`.

Lines logged by the dask tasks cannot: all measurement sets share one graph,
and any worker can run any task. They are linked from two sides instead:

- Each line logged by a task has the name of the task in its tags, e.g.
  ``task:solve-1a2b``. See :func:`trace_task_logs`.
- The runner records the names of the tasks each MS adds to the graph, and
  saves them as a JSON file. See :class:`TaskMap` and :func:`find_ms_prefix`.
"""

import logging
from collections.abc import Hashable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any

import dask
import dask.threaded
from dask._task_spec import Task, TaskRef, convert_legacy_graph
from dask.base import unpack_collections
from distributed import Client, WorkerPlugin, get_worker

from .deferred_tasks import DeferredTask

MS_TAG = "ms"
TASK_TAG = "task"

# MS prefix that the runner is calling a stage for
_current_ms: ContextVar[str | None] = ContextVar("current_ms", default=None)

# Name of the task running on a local dask thread, i.e. without a cluster
_local_task_name: ContextVar[str | None] = ContextVar(
    "local_task_name", default=None
)


def _task_name(key: Hashable) -> str:
    """
    Name of a task from its dask key: keys of array chunks are tuples of the
    name and the chunk indices, e.g. ``("solve-1a2b", 0, 1)``.
    """
    return str(key[0] if isinstance(key, tuple) else key)


class TaskMap:
    """
    Names of the dask tasks of each measurement set.
    """

    def __init__(self):
        """
        Initialise an empty map.
        """
        self._ms_prefixes: dict[str, set[str]] = {}
        self._recorded_layers: set[tuple[str, str]] = set()

    def record(
        self,
        ms_prefix: str,
        outputs: Iterable[Any],
        deferred_tasks: Iterable[DeferredTask],
    ):
        """
        Record the tasks that a stage adds to the graph for an MS.

        Parameters
        ----------
        ms_prefix : str
            MS prefix the stage was run for.
        outputs : Iterable[Any]
            Outputs of the stage. Those without dask arrays are ignored.
        deferred_tasks : Iterable[DeferredTask]
            Tasks registered by the stage.
        """
        deferred_tasks = list(deferred_tasks)
        for task in deferred_tasks:
            self._add(task.name, ms_prefix)

        collections, _ = unpack_collections(
            list(outputs), [task.dask_params for task in deferred_tasks]
        )
        for collection in collections:
            for name, layer in collection.__dask_graph__().layers.items():
                # Every stage sees the layers of the stages before it
                if (ms_prefix, name) in self._recorded_layers:
                    continue
                self._recorded_layers.add((ms_prefix, name))
                for key in layer.get_output_keys():
                    self._add(_task_name(key), ms_prefix)

    def _add(self, task_name: str, ms_prefix: str):
        self._ms_prefixes.setdefault(task_name, set()).add(ms_prefix)

    def to_dict(self) -> dict[str, str]:
        """
        Get the MS prefix of each task name.

        Returns
        -------
        dict[str, str]
            MS prefix by task name. Tasks shared by several measurement sets
            are left out, as they run, and log, only once for all of them.
        """
        return {
            name: next(iter(ms_prefixes))
            for name, ms_prefixes in self._ms_prefixes.items()
            if len(ms_prefixes) == 1
        }


def find_ms_prefix(task_map: dict[str, str], task_name: str) -> str | None:
    """
    Find the measurement set of a task.

    Dask can fuse a chain of tasks into one, named after all of them, e.g.
    ``read-solve-1a2b`` for ``read-3c4d`` and ``solve-1a2b``. It ends with the
    name of the last task, so that is looked up too.

    Parameters
    ----------
    task_map : dict[str, str]
        MS prefix by task name, from :meth:`TaskMap.to_dict`.
    task_name : str
        Name of the task, from the tags of a log line.

    Returns
    -------
    str | None
        MS prefix, or None if the task is not of a single measurement set.
    """
    while task_name:
        if task_name in task_map:
            return task_map[task_name]
        _, _, task_name = task_name.partition("-")
    return None


def _running_task_name() -> str | None:
    """
    Name of the dask task that calls this function, if any.
    """
    if (task_name := _local_task_name.get()) is not None:
        return task_name
    try:
        return _task_name(get_worker().get_current_task())
    except (ValueError, AttributeError):
        # Not called by a task, e.g. by the worker itself
        return None


def _add_task_name_to_records():
    """
    Add the name of the running task to each log record of this process, as
    its ``task_name`` attribute.
    """
    create_record = logging.getLogRecordFactory()
    if getattr(create_record, "adds_task_name", False):
        return

    # The factory creates the records of every logger, so this also covers
    # the libraries called by the tasks
    def create_record_with_task_name(*args, **kwargs):
        record = create_record(*args, **kwargs)
        record.task_name = _running_task_name()
        return record

    create_record_with_task_name.adds_task_name = True
    logging.setLogRecordFactory(create_record_with_task_name)


class _TaskNamePlugin(WorkerPlugin):
    """
    Adds the name of the running task to each log record of a worker.
    """

    name = "inst-task-name"
    idempotent = True

    def setup(self, worker):
        """
        Overridden function of the WorkerPlugin interface.
        """
        _add_task_name_to_records()


class _NamedTask:
    """
    Runs a dask task with its name set.

    Runs the whole task, not only its function, as dask can nest other tasks
    in the arguments, which are run before the function is called.
    """

    def __init__(self, task: Task):
        self.task = task
        self.dependencies = tuple(task.dependencies)

    def __call__(self, *values):
        token = _local_task_name.set(_task_name(self.task.key))
        try:
            return self.task(dict(zip(self.dependencies, values)))
        finally:
            _local_task_name.reset(token)


def _get_with_task_names(dsk, keys, **kwargs):
    """
    Dask scheduler which runs the tasks on local threads, as
    :func:`dask.threaded.get`, with the name of each task set while it runs.
    Dask itself does not tell a task its name without a cluster.
    """
    # Dask gives the graph as an expression or a mapping, as dask.local does
    if hasattr(dsk, "__dask_graph__"):
        dsk = dsk.__dask_graph__()

    named_dsk = {}
    for key, node in convert_legacy_graph(dict(dsk)).items():
        if isinstance(node, Task):
            named_task = _NamedTask(node)
            node = Task(
                key, named_task, *map(TaskRef, named_task.dependencies)
            )
        named_dsk[key] = node
    return dask.threaded.get(named_dsk, keys, **kwargs)


@contextmanager
def ms_scope(ms_prefix: str) -> Iterator[None]:
    """
    Set the measurement set of the lines logged by this thread in the context.

    Parameters
    ----------
    ms_prefix : str
        MS prefix.
    """
    token = _current_ms.set(ms_prefix)
    try:
        yield
    finally:
        _current_ms.reset(token)


class _TraceTagFilter(logging.Filter):
    """
    Adds the measurement set or task of a record to its SKA log tags. Never
    drops a record.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # Each handler filters the same record: only tag it once
        if getattr(record, "has_trace_tag", False):
            return True
        record.has_trace_tag = True

        if task_name := getattr(record, "task_name", None):
            trace_tag = f"{TASK_TAG}:{task_name}"
        elif ms_prefix := _current_ms.get():
            trace_tag = f"{MS_TAG}:{ms_prefix}"
        else:
            return True

        tags = getattr(record, "tags", "")
        record.tags = f"{tags},{trace_tag}" if tags else trace_tag
        return True


def add_trace_tags_to_logs():
    """
    Add the ``ms:<MS prefix>`` or ``task:<name>`` tag to the lines written by
    the handlers of the root logger.
    """
    # On the handlers, as filters of a logger do not apply to the records of
    # its child loggers. Not removed after the run, as the last records of the
    # workers can arrive after the results.
    for handler in logging.getLogger().handlers:
        if not any(isinstance(f, _TraceTagFilter) for f in handler.filters):
            handler.addFilter(_TraceTagFilter())


def trace_task_logs(client: Client | None) -> AbstractContextManager:
    """
    Add the name of the task to each record logged by a dask task, for
    :func:`add_trace_tags_to_logs`.

    Parameters
    ----------
    client : Client | None
        Client of the dask cluster, which forwards the logs of its workers to
        this process. None if dask runs the tasks on local threads.

    Returns
    -------
    AbstractContextManager
        Context to compute the tasks in.
    """
    if client is not None:
        client.register_plugin(_TaskNamePlugin())
        return nullcontext()

    _add_task_name_to_records()
    return dask.config.set(scheduler=_get_with_task_names)
