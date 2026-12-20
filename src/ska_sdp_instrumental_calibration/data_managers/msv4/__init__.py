"""
Reading visibilities as MSv4 (xradio) nodes.

Inputs are either xradio Processing Sets or MSv2 measurement sets. MSv2
inputs are read in place as MSv4 with xarray-ms, and aligned with the MSv4
that xradio converts an MSv2 to, so callers only deal with the xradio MSv4
schema.

The public API has three levels:

- :class:`MSReader`: all inputs of a pipeline. Applies the selection
  (partitions, scan intents, data group) to each input and runs the checks
  that compare inputs.
- :class:`ProcessingSet`: one input, opened lazily. Detects its type, gives
  its node names, summary and output prefix, and opens one node.
- :class:`MSv4Node`: one node with a single data group, with typed access
  to its variables and metadata.

Modules starting with an underscore are private.
"""

from .node import (
    MSv4Node,
    field_name_without_xradio_suffix,
    msv4_time_to_mjd_seconds,
)
from .processing_set import DataGroup, InputType, ProcessingSet
from .reader import ChannelsPerChunk, MSReader

__all__ = [
    "MSReader",
    "ProcessingSet",
    "MSv4Node",
    "DataGroup",
    "InputType",
    "ChannelsPerChunk",
    "field_name_without_xradio_suffix",
    "msv4_time_to_mjd_seconds",
]
