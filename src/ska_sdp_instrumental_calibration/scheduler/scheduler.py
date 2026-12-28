import json
import logging
import os
import time
from functools import wraps
from typing import Any, Callable, ParamSpec

from ska_sdp_piper.piper.runners import DaskRunner

from ..data_managers.gaintable import multiply_gaintables
from ..tagger import Tags
from .deferred_tasks import DeferredTask
from .task_manager import task_manager
from .task_tracing import (
    TaskMap,
    add_trace_tags_to_logs,
    ms_scope,
    trace_task_logs,
)

logger = logging.getLogger()

P = ParamSpec("Delayed Func Params")

TASK_MAP_FILE = "task_map.json"


def delayed(func: Callable[P, Any]) -> Callable[P, DeferredTask]:
    """
    Decorator to register a function as a deferred task.

    Parameters
    ----------
    func
        The function to defer.

    Returns
    -------
        The wrapped function returning a DeferredTask.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        deferred_task = DeferredTask(func, *args, **kwargs)

        task_manager.register(deferred_task)
        return deferred_task

    return wrapper


class UpstreamOutput:
    """
    Container for managing outputs and metadata between pipeline stages.

    This class acts as a shared context object, allowing downstream stages to
    access the results of upstream stages via dictionary-style or attribute-
    style access. It also tracks computational tasks, checkpoint keys, and
    execution counts for each stage.

    Attributes
    ----------
    stage_compute_tasks : list
        A list of delayed compute tasks (e.g., Dask graphs) accumulated
        during the pipeline execution.
    checkpoint_keys : list
        A list of keys identifying data that should be checkpointed or
        persisted.
    compute_outputs : list
        A list to store results of computations.
    """

    def __init__(self):
        """
        Initialize the UpstreamOutput container.
        """
        self.__stage_outputs = {}
        self.__call_count = {}
        self.__calibration_tables = []

    def __setitem__(self, key, value):
        """
        Store an output value for a specific stage key.

        Parameters
        ----------
        key : str
            The identifier for the stage output.
        value : any
            The data or object to store.
        """
        self.__stage_outputs[key] = value

    def __getitem__(self, key):
        """
        Retrieve a stage output by key.

        Parameters
        ----------
        key : str
            The identifier of the output to retrieve.

        Returns
        -------
        any
            The value associated with the key.

        Raises
        ------
        AttributeError
            If the key is not present in the outputs.
        """
        if key not in self.__stage_outputs:
            raise AttributeError(f"{key} not present in upstream-output.")
        return self.__stage_outputs[key]

    def __getattr__(self, key):
        """
        Retrieve a stage output using attribute access syntax.

        Parameters
        ----------
        key : str
            The identifier of the output to retrieve.

        Returns
        -------
        any
            The value associated with the key.

        Raises
        ------
        AttributeError
            If the key is not present in the outputs.
        """
        if key not in self.__stage_outputs:
            raise AttributeError(f"{key} not present in upstream-output.")
        return self.__stage_outputs[key]

    def __contains__(self, key):
        """
        Check if a key exists in the stage outputs.

        Parameters
        ----------
        key : str
            The identifier to check.

        Returns
        -------
        bool
            True if the key exists, False otherwise.
        """
        return key in self.__stage_outputs

    def values(self):
        """
        Get all the stage outputs.

        Returns
        -------
        list
            The values stored so far, in order.
        """
        return list(self.__stage_outputs.values())

    def get_call_count(self, stage_name):
        """
        Get the number of times a specific stage has been executed.

        Parameters
        ----------
        stage_name : str
            The name of the stage.

        Returns
        -------
        int
            The execution count (default is 0).
        """
        return self.__call_count.get(stage_name, 0)

    def increment_call_count(self, stage_name):
        """
        Increment the execution counter for a specific stage.

        Parameters
        ----------
        stage_name : str
            The name of the stage to increment.
        """
        self.__call_count[stage_name] = (
            self.__call_count.get(stage_name, 0) + 1
        )

    @property
    def compute_tasks(self):
        """
        list: Get the list of accumulated compute tasks.
        """
        return self.stage_compute_tasks

    @property
    def calibration_table(self):
        if len(self.__calibration_tables) == 0:
            return self.__stage_outputs["gaintable"]

        combined_gaintable = None
        for key in self.__calibration_tables:
            if combined_gaintable is None:
                combined_gaintable = self.__stage_outputs[key]
            else:
                combined_gaintable = multiply_gaintables(
                    combined_gaintable, self.__stage_outputs[key]
                )

        return combined_gaintable

    def add_calibration_table(self, key):
        self.__calibration_tables.append(key)


class InstrumentalDaskRunner(DaskRunner):
    """DaskRunner implementation for Instrumental Calibration"""

    def __init__(self, **kwargs):
        """
        Parameters
        ----------
        **kwargs
            Keyword arguments for the DaskRunner.
        """
        super().__init__(**kwargs)
        self._task_map = TaskMap()

    def _execute_stage(self, stage, output):
        if stage.stage_definition in Tags.BROADCASTER:
            return stage(output)

        outputs = output if isinstance(output, list) else [output]

        if stage.stage_definition in Tags.AGGREGATOR:
            return stage(outputs)

        return [self._execute_traced(stage, output) for output in outputs]

    def _execute_traced(self, stage, output):
        """
        Run a stage for one output. If the output is of a measurement set,
        link the logs of the stage, and the dask tasks it adds to the graph,
        to it.
        """
        if "ms_prefix" not in output:
            return stage(output)

        ms_prefix = output.ms_prefix
        registered_tasks = set(task_manager.tasks)
        with ms_scope(ms_prefix):
            stage_output = stage(output)

        self._task_map.record(
            ms_prefix,
            stage_output.values(),
            [
                task
                for task in task_manager.tasks
                if task not in registered_tasks
            ],
        )
        return stage_output

    def execute(self):
        """
        Execute the provided list of pipeline stages.

        Iterates through the stages, executing each one sequentially. For
        each stage, it:

        1. Logs the start of the stage.
        2. Invokes the stage callable with the current upstream outputs.
        3. Persists any data flagged for checkpointing and any accumulated
           compute tasks using `dask.persist`.
        4. Updates the output container with the persisted results.
        5. Waits for completion if a Dask client is present.
        6. Logs the completion of the stage.

        Parameters
        ----------
        stages : list of Stage
            A list of stage objects to be executed.
        """

        add_trace_tags_to_logs()
        output = UpstreamOutput()

        logger.info("Dask graph build started")
        start_time = time.perf_counter()

        for stage in self.pipeline.executable_stages:
            output = self._execute_stage(stage, output)

        logger.info(
            "Dask graph build finished in %.3f seconds",
            time.perf_counter() - start_time,
        )

        # Pipelines which combine the measurement sets have no map
        if task_map := self._task_map.to_dict():
            path = os.path.join(self.pipeline.qa_dir, TASK_MAP_FILE)
            with open(path, "w", encoding="utf-8") as file:
                json.dump(task_map, file, indent=2)

        logger.info("Dask compute started")
        start_time = time.perf_counter()

        with trace_task_logs(self.dask_context.client):
            task_manager.compute()

        logger.info(
            "Dask compute finished in %.3f seconds",
            time.perf_counter() - start_time,
        )
