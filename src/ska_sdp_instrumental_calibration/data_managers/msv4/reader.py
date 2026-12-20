"""
Entry point for reading the inputs of a pipeline as MSv4 nodes.
"""

import logging
from typing import Callable, Optional, Sequence, Union

import numpy as np
import xarray as xr

from .node import MSv4Node, field_name_without_xradio_suffix
from .processing_set import DataGroup, InputType, ProcessingSet

logger = logging.getLogger(__name__)

Shape = tuple[int, int, int, int]

ChannelsPerChunk = Union[int, Callable[[Shape], int]]


class MSReader:
    """
    Reads the selection of every input as one MSv4 node.

    Each input yields a single node holding one field, one spectral window
    and one data group. All partitions (MSv4 nodes) of the input holding
    the selection are combined along time, keeping only the time steps of
    the selected field.

    MSv2 inputs select a FIELD_ID and DATA_DESC_ID. Processing Set inputs
    select a field and spectral window by name.

    Checks that compare inputs run when the reader is built (all inputs of
    the same type, unique output prefixes) and when they are read (inputs
    of the same field are compatible, see :meth:`read`).

    Parameters
    ----------
    paths
        Paths to MSv2 measurement sets or Processing Sets.
    field_id
        MSv2 inputs only: FIELD_ID to select.
    ddi_id
        MSv2 inputs only: DATA_DESC_ID to select.
    field_name
        Processing Set inputs only: field to select. If None, each input
        must hold exactly one field in the selected spectral window.
    spw_name
        Processing Set inputs only: spectral window to select. If None,
        each input must hold exactly one spectral window.
    scan_intents
        If given, only partitions with one of these scan intents are used.
    data_group
        Data group to use, e.g. ``base``, ``corrected`` or ``model``.

    Raises
    ------
    ValueError
        If there are no inputs, if an input is neither an MSv2 nor a
        Processing Set, if the inputs mix both types, or if two inputs share
        an output prefix.
    """

    def __init__(
        self,
        paths: Sequence[str],
        *,
        field_id: int = 0,
        ddi_id: int = 0,
        field_name: Optional[str] = None,
        spw_name: Optional[str] = None,
        scan_intents: Optional[list[str]] = None,
        data_group: DataGroup = "base",
    ):
        if not paths:
            raise ValueError("No input visibilities given")

        self.inputs = [ProcessingSet(path) for path in paths]
        self.field_id = field_id
        self.ddi_id = ddi_id
        self.field_name = field_name
        self.spw_name = spw_name
        self.scan_intents = scan_intents
        self.data_group = data_group

        if len({ps.input_type for ps in self.inputs}) > 1:
            raise ValueError(
                "Inputs mix MSv2 measurement sets and Processing Sets. "
                "Give either only MSv2 inputs or only Processing Set inputs."
            )

        prefixes = [ps.prefix for ps in self.inputs]
        duplicates = sorted({p for p in prefixes if prefixes.count(p) > 1})
        if duplicates:
            raise ValueError(
                "Inputs must have unique names, found duplicates: "
                f"{duplicates}"
            )

    @property
    def input_type(self) -> InputType:
        """``"msv2"`` or ``"ps"``, the type of all inputs."""
        return self.inputs[0].input_type

    def read(self, nchannels_per_chunk: ChannelsPerChunk) -> list[MSv4Node]:
        """
        Read the selection of every input.

        Parameters
        ----------
        nchannels_per_chunk
            Number of channels per chunk, or a function choosing it from
            the shape of each selection, see :meth:`selection_shape`.
            Every other dimension is whole.

        Returns
        -------
            One node per input, in the order of :attr:`inputs`.

        Raises
        ------
        ValueError
            If nothing matches the selection of an input, if it is
            ambiguous, if the data group is missing, or if inputs of the
            same field have different antennas, polarizations or
            frequencies, as their gaintables are combined along time.
        """
        nodes = [
            self.read_input(ps, nchannels_per_chunk) for ps in self.inputs
        ]
        _check_field_compatibility(self.inputs, nodes)
        return nodes

    def read_input(
        self, ps: ProcessingSet, nchannels_per_chunk: ChannelsPerChunk
    ) -> MSv4Node:
        """
        Read the selection of one input, without comparing it to the others.

        See :meth:`read`.
        """
        if callable(nchannels_per_chunk):
            nchannels_per_chunk = nchannels_per_chunk(self.selection_shape(ps))
        chunks = {"frequency": nchannels_per_chunk}

        names, field_name = self._partitions(ps)
        nodes = [ps.node(name, self.data_group, chunks).tree for name in names]
        if field_name is not None:
            nodes = [select_field_times(node, field_name) for node in nodes]
        return MSv4Node(concat_along_time(nodes))

    def selection_shape(self, ps: ProcessingSet) -> Shape:
        """
        Approximate ``(ntimes, nbaselines, nchannels, npols)`` shape of the
        selection of one input, read without opening the data.

        For MSv2 inputs, the number of baselines is the average number of
        rows per time step. For Processing Sets, the number of times is
        that of all time steps of the selected partitions, including those
        of other fields.
        """
        if ps.input_type == "msv2":
            return ps.msv2_selection_shape(self.field_id, self.ddi_id)

        names, _ = self._partitions(ps)
        shapes = ps.summary(self.scan_intents).set_index("name")["shape"]
        shapes = [shapes[name] for name in names]
        ntimes = sum(shape[0] for shape in shapes)
        return (ntimes, *shapes[0][1:])

    def _partitions(
        self, ps: ProcessingSet
    ) -> tuple[list[str], Optional[str]]:
        """
        Names of the partitions of one input holding the selection, and for
        Processing Sets, the selected field, whose time steps are kept.
        Partitions of an MSv2 hold a single field.
        """
        if ps.input_type == "msv2":
            names = ps.msv2_node_names(
                self.field_id, self.ddi_id, self.scan_intents
            )
            if not names:
                raise ValueError(
                    f"No data with FIELD_ID {self.field_id} and DATA_DESC_ID "
                    f"{self.ddi_id} in {ps.path} matches scan_intents "
                    f"{self.scan_intents}"
                )
            logger.info(
                "Selected FIELD_ID %d, DATA_DESC_ID %d, data group %s from %s "
                "(MSv4 nodes: %s)",
                self.field_id,
                self.ddi_id,
                self.data_group,
                ps.path,
                names,
            )
            return names, None

        summary = ps.summary(self.scan_intents)
        if summary.empty:
            raise ValueError(
                f"No MSv4 data in {ps.path} matches scan_intents "
                f"{self.scan_intents}"
            )

        spw_name = resolve_single(
            "spw", self.spw_name, set(summary["spw_name"]), ps.path
        )
        summary = summary[summary["spw_name"] == spw_name]

        fields = {name for names in summary["field_name"] for name in names}
        field_name = resolve_single("field", self.field_name, fields, ps.path)

        names = [
            row["name"]
            for _, row in summary.iterrows()
            if field_name in row["field_name"]
        ]
        logger.info(
            "Selected field %s, spw %s, data group %s from %s "
            "(MSv4 nodes: %s)",
            field_name,
            spw_name,
            self.data_group,
            ps.path,
            names,
        )
        return names, field_name


def _check_field_compatibility(
    inputs: Sequence[ProcessingSet], nodes: Sequence[MSv4Node]
):
    """
    Check that inputs of the same field have the same antennas (in the same
    order), polarizations and frequencies.

    Their gaintables are grouped by field name (without the xradio
    ``_<FIELD_ID>`` suffix) and combined along time on export, which needs
    the other dimensions to match.
    """
    first_of_field: dict[str, tuple[ProcessingSet, MSv4Node]] = {}
    for ps, node in zip(inputs, nodes, strict=True):
        field = field_name_without_xradio_suffix(node.field_name)
        if field not in first_of_field:
            first_of_field[field] = (ps, node)
            continue

        first_ps, first_node = first_of_field[field]
        for what, values, first_values in (
            ("antennas", node.antenna_names, first_node.antenna_names),
            (
                "polarizations",
                node.ds.polarization.values,
                first_node.ds.polarization.values,
            ),
            (
                "frequencies",
                node.ds.frequency.values,
                first_node.ds.frequency.values,
            ),
        ):
            if not np.array_equal(values, first_values):
                raise ValueError(
                    f"Inputs {first_ps.path} and {ps.path} both hold field "
                    f"{field!r} but have different {what}. Inputs of the "
                    "same field must have the same antennas, polarizations "
                    "and frequencies."
                )


def resolve_single(
    kind: str, requested: Optional[str], available: set[str], path: str
) -> str:
    """
    Pick exactly one name from ``available``.

    If ``requested`` is None, there must be exactly one available name.
    Otherwise ``requested`` must be one of them.
    """
    choices = sorted(available)
    if requested is None:
        if len(choices) != 1:
            raise ValueError(
                f"{path} contains {len(choices)} {kind}s {choices}. "
                f"Set {kind}_name to select one."
            )
        return choices[0]

    if requested not in available:
        raise ValueError(
            f"{kind}_name {requested!r} not found in {path}. "
            f"Available {kind}s: {choices}"
        )
    return requested


def select_field_times(node: xr.DataTree, field_name: str) -> xr.DataTree:
    """
    Keep only the time steps of ``field_name`` in an MSv4 node.

    A node may hold several fields along time when the Processing Set was
    not partitioned by field.
    """
    in_field = np.asarray(node.ds.field_name.values) == field_name
    if in_field.all():
        return node

    selected = node.copy(deep=False)
    selected.ds = node.ds.isel(time=np.flatnonzero(in_field))
    return selected


def concat_along_time(nodes: list[xr.DataTree]) -> xr.DataTree:
    """
    Concatenate MSv4 nodes of the same field and spectral window along time.

    The sub-datasets of the first node are kept. All nodes must share the
    same baselines and frequencies. Nodes are not rechunked: the result has
    the time chunks of each node.
    """
    if len(nodes) == 1:
        return nodes[0]

    first = nodes[0].ds
    for node in nodes[1:]:
        for coord in (
            "baseline_antenna1_name",
            "baseline_antenna2_name",
            "frequency",
        ):
            if not np.array_equal(first[coord].values, node.ds[coord].values):
                raise ValueError(
                    f"Cannot combine MSv4 nodes {nodes[0].name} and "
                    f"{node.name}: their {coord} differ"
                )

    combined_ds = xr.concat(
        [node.to_dataset() for node in nodes],
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
    ).sortby("time")

    combined = nodes[0].copy(deep=False)
    combined.ds = combined_ds
    return combined
