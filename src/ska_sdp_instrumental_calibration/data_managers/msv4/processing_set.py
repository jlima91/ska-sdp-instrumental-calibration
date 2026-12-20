"""
One input of the pipeline, an xradio Processing Set or an MSv2, opened
lazily as a tree of MSv4 nodes.

MSv2 inputs are read in place with xarray-ms, and their nodes aligned
with the MSv4 that xradio converts an MSv2 to, so that the rest of the
pipeline only deals with the xradio MSv4 schema. MSv2 subtables are read
with casacore where xarray-ms does not give what is needed (selection by
FIELD_ID and DATA_DESC_ID, the PHASED_ARRAY table).
"""

import logging
import os
from functools import cached_property
from typing import Literal, Mapping, Optional

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from casacore.tables import table

from .node import MSv4Node, _station_layout

logger = logging.getLogger(__name__)

InputType = Literal["msv2", "ps"]

DataGroup = Literal["base", "corrected", "model"]

_INPUT_SUFFIXES = (".ps.zarr", ".zarr", ".ps", ".ms")

_MAIN_DIMS = ("time", "baseline_id", "frequency", "polarization", "uvw_label")


# xarray-ms partitioning of MSv2 inputs: its default columns, as in
# xarray_ms.backend.msv2.structure.DEFAULT_PARTITION_COLUMNS, and FIELD_ID,
# so that each MSv4 node holds a single field, as converted by xradio
PARTITION_SCHEMA = [
    "OBSERVATION_ID",
    "PROCESSOR_ID",
    "DATA_DESC_ID",
    "OBS_MODE",
    "FIELD_ID",
]

# Variables of xarray-ms MSv4 nodes that xradio does not convert
_EXTRA_VARIABLES = ("SIGMA_SPECTRUM",)

# casacore Stokes types of the MSv2 POLARIZATION CORR_TYPE column
_CORR_TYPE_NAMES = {
    1: "I",
    2: "Q",
    3: "U",
    4: "V",
    5: "RR",
    6: "RL",
    7: "LR",
    8: "LL",
    9: "XX",
    10: "XY",
    11: "YX",
    12: "YY",
}


def is_msv2(path: str) -> bool:
    """Whether ``path`` is a casacore table, i.e. an MSv2 measurement set."""
    return os.path.isfile(os.path.join(path, "table.dat"))


def open_tree(
    ms_path: str, chunks: Optional[Mapping[str, int]] = None
) -> xr.DataTree:
    """
    Open an MSv2 lazily as a tree of xarray-ms MSv4 nodes, one per
    partition of :data:`PARTITION_SCHEMA`.

    Parameters
    ----------
    ms_path
        Path to the MSv2.
    chunks
        Chunk sizes along dimensions of the main datasets, given to
        xarray-ms. Dimensions not given are whole.
    """
    return xr.open_datatree(
        ms_path,
        engine="xarray-ms:msv2",
        chunks={},
        preferred_chunks=dict(chunks or {}),
        partition_schema=PARTITION_SCHEMA,
    )


def _ddi_spw_and_pol(ms_path: str, ddi_id: int) -> tuple[int, int]:
    """SPECTRAL_WINDOW_ID and POLARIZATION_ID of a DATA_DESC_ID."""
    with table(f"{ms_path}/DATA_DESCRIPTION", ack=False) as tb:
        if not 0 <= ddi_id < tb.nrows():
            raise ValueError(
                f"DATA_DESC_ID {ddi_id} not found in {ms_path}, which has "
                f"{tb.nrows()} data descriptions"
            )
        return (
            tb.getcell("SPECTRAL_WINDOW_ID", ddi_id),
            tb.getcell("POLARIZATION_ID", ddi_id),
        )


def read_selection_shape(
    ms_path: str, field_id: int, ddi_id: int
) -> tuple[int, int, int, int]:
    """
    Approximate visibility shape of one field and DDI of an MSv2.

    Used to choose the frequency chunk size before opening the MSv2, so
    that it is read with the chunking the pipeline will use.

    Returns
    -------
        ``(ntimes, nbaselines, nchannels, npols)``. The number of baselines
        is the average number of rows per time step.

    Raises
    ------
    ValueError
        If ``ddi_id`` does not exist, or no rows match the selection.
    """
    spw_id, pol_id = _ddi_spw_and_pol(ms_path, ddi_id)

    with table(f"{ms_path}/SPECTRAL_WINDOW", ack=False) as tb:
        nchannels = int(tb.getcell("NUM_CHAN", spw_id))

    with table(f"{ms_path}/POLARIZATION", ack=False) as tb:
        npols = int(tb.getcell("NUM_CORR", pol_id))

    with table(ms_path, ack=False) as tb:
        selected = tb.query(
            f"FIELD_ID=={field_id} AND DATA_DESC_ID=={ddi_id}",
            columns="TIME",
        )
        try:
            nrows = selected.nrows()
            ntimes = len(np.unique(selected.getcol("TIME"))) if nrows else 0
        finally:
            selected.close()

    if nrows == 0:
        raise ValueError(
            f"No rows with FIELD_ID {field_id} and DATA_DESC_ID {ddi_id} "
            f"in {ms_path}"
        )

    return ntimes, nrows // ntimes, nchannels, npols


def _field_names(ms_path: str) -> list[str]:
    with table(f"{ms_path}/FIELD", ack=False) as tb:
        return list(tb.getcol("NAME"))


def field_id(ms_path: str, field_name: str) -> int:
    """
    FIELD_ID of the MSv2 field named ``field_name``.

    Raises
    ------
    ValueError
        If no field has this name.
    NotImplementedError
        If several fields have this name, as their xarray-ms MSv4 nodes
        cannot be told apart.
    """
    names = _field_names(ms_path)
    if names.count(field_name) > 1:
        raise NotImplementedError(
            f"Several fields of {ms_path} are named {field_name!r}. Reading "
            "an MSv2 with duplicate field names is not supported."
        )
    if field_name not in names:
        raise ValueError(f"No field named {field_name!r} in {ms_path}")
    return names.index(field_name)


def _read_selection(
    ms_path: str, field_id_: int, ddi_id: int
) -> tuple[str, np.ndarray, list[str]]:
    """
    Field name, channel frequencies and correlations of a FIELD_ID and
    DATA_DESC_ID of an MSv2, used to find their xarray-ms MSv4 nodes.

    Raises
    ------
    ValueError
        If the field or data description does not exist.
    NotImplementedError
        If another field has the same name, as their MSv4 nodes cannot be
        told apart.
    """
    names = _field_names(ms_path)
    if not 0 <= field_id_ < len(names):
        raise ValueError(
            f"FIELD_ID {field_id_} not found in {ms_path}, which has "
            f"{len(names)} fields"
        )
    field_name = names[field_id_]
    field_id(ms_path, field_name)

    spw_id, pol_id = _ddi_spw_and_pol(ms_path, ddi_id)

    with table(f"{ms_path}/SPECTRAL_WINDOW", ack=False) as tb:
        frequency = np.asarray(tb.getcell("CHAN_FREQ", spw_id))

    with table(f"{ms_path}/POLARIZATION", ack=False) as tb:
        polarization = [
            _CORR_TYPE_NAMES.get(int(corr), str(corr))
            for corr in tb.getcell("CORR_TYPE", pol_id)
        ]

    return field_name, frequency, polarization


def partition_names(
    tree: xr.DataTree, ms_path: str, field_id_: int, ddi_id: int
) -> list[str]:
    """
    Names of the xarray-ms MSv4 nodes of ``tree`` holding a FIELD_ID and
    DATA_DESC_ID of the MSv2 it was opened from.

    xarray-ms nodes do not record their FIELD_ID and DATA_DESC_ID, so nodes
    are matched by field name, channel frequencies and correlations.
    """
    field_name, frequency, polarization = _read_selection(
        ms_path, field_id_, ddi_id
    )
    names = []
    for name, node in tree.children.items():
        ds = node.ds
        if (
            bool((np.asarray(ds.field_name.values) == field_name).all())
            and np.array_equal(ds.frequency.values, frequency)
            and list(ds.polarization.values) == polarization
        ):
            names.append(name)
    return names


def read_phased_array_xds(
    ms_path: str, antenna_xds: xr.Dataset
) -> Optional[xr.Dataset]:
    """
    Read the MSv2 PHASED_ARRAY table as an MSv4 ``phased_array_xds``.

    The dataset has the schema of the one xradio converts an MSv2 to. Only
    the antennas of ``antenna_xds`` are kept, in its order.

    MSv2s exist with ELEMENT_OFFSET and ELEMENT_FLAG cells stored either as
    (3, nelements) and (2, nelements), or transposed (see EveryBeam
    ReadAntennaFieldMSv3). Both are read, as in
    :func:`~..visibility.read_antenna_response_data`.

    Parameters
    ----------
    ms_path
        Path to the MSv2.
    antenna_xds
        MSv4 ``antenna_xds`` of the node the phased array belongs to.

    Returns
    -------
        The ``phased_array_xds``, or None if the MSv2 has no PHASED_ARRAY
        table, or an empty one.

    Raises
    ------
    ValueError
        If the cell shapes of ELEMENT_OFFSET and ELEMENT_FLAG match neither
        supported layout, or an antenna of ``antenna_xds`` is missing from
        the PHASED_ARRAY table.
    """
    phased_array_path = f"{ms_path}/PHASED_ARRAY"
    if not os.path.isdir(phased_array_path):
        return None

    with table(phased_array_path, ack=False) as tb:
        if tb.nrows() == 0:
            return None
        antenna_ids = tb.getcol("ANTENNA_ID")
        coordinate_axes = tb.getcol("COORDINATE_AXES")
        element_offset = tb.getcol("ELEMENT_OFFSET")
        element_flag = tb.getcol("ELEMENT_FLAG")

    # Normalise to the xradio layout, (nrows, 3, nelements) and
    # (nrows, 2, nelements). Both shapes are checked together, as either
    # one alone is ambiguous with 2 or 3 elements per station.
    offset_shape, flag_shape = element_offset.shape[1:], element_flag.shape[1:]
    if not (offset_shape[0] == 3 and flag_shape[0] == 2):
        if offset_shape[1] == 3 and flag_shape[1] == 2:
            element_offset = element_offset.transpose(0, 2, 1)
            element_flag = element_flag.transpose(0, 2, 1)
        else:
            raise ValueError(
                "Unsupported PHASED_ARRAY layout: ELEMENT_OFFSET cell shape "
                f"{offset_shape} and ELEMENT_FLAG cell shape {flag_shape}"
            )

    with table(f"{ms_path}/ANTENNA", ack=False) as tb:
        all_antenna_names = np.asarray(tb.getcol("NAME"))
    row_of_antenna = {
        str(all_antenna_names[antenna_id]): row
        for row, antenna_id in enumerate(antenna_ids)
    }

    antenna_names = [str(name) for name in antenna_xds.antenna_name.values]
    missing = [name for name in antenna_names if name not in row_of_antenna]
    if missing:
        raise ValueError(
            f"Antennas {missing} are missing from the PHASED_ARRAY table of "
            f"{ms_path}"
        )
    rows = [row_of_antenna[name] for name in antenna_names]
    nelements = element_offset.shape[2]

    return xr.Dataset(
        data_vars={
            "PHASED_ARRAY_COORDINATE_AXES": (
                (
                    "antenna_name",
                    "cartesian_pos_label_local",
                    "cartesian_pos_label",
                ),
                coordinate_axes[rows],
                {"type": "rotation_matrix", "units": "dimensionless"},
            ),
            "PHASED_ARRAY_ELEMENT_OFFSET": (
                ("antenna_name", "cartesian_pos_label_local", "element_id"),
                element_offset[rows],
                {
                    "type": "location",
                    "units": "m",
                    "coordinate_system": "topocentric",
                    "origin": "ANTENNA_POSITION",
                },
            ),
            "PHASED_ARRAY_ELEMENT_FLAG": (
                ("antenna_name", "receptor_label", "element_id"),
                element_flag[rows].astype(bool),
            ),
            # Cells of a fixed shape column, so every station has them all
            "PHASED_ARRAY_ELEMENT_COUNT": (
                ("antenna_name",),
                np.full(len(rows), nelements, dtype=np.int64),
            ),
        },
        coords={
            "antenna_name": antenna_names,
            "element_id": np.arange(nelements),
            "receptor_label": antenna_xds.receptor_label.values,
            "polarization_type": (
                ("antenna_name", "receptor_label"),
                antenna_xds.polarization_type.values,
            ),
            "cartesian_pos_label": ["x", "y", "z"],
            "cartesian_pos_label_local": ["p", "q", "r"],
        },
        attrs={"type": "phased_array"},
    )


def align_node(
    node: xr.DataTree,
    field_id_: int,
    phased_array: Optional[xr.Dataset],
) -> xr.DataTree:
    """
    Align an xarray-ms MSv4 node, selected with a single data group, with
    the MSv4 xradio converts an MSv2 to.

    - FLAG is boolean, as xarray-ms reads the uint8 MSv2 column as is.
    - Variables xradio does not convert (SIGMA_SPECTRUM) are dropped.
    - Field names get the ``_<FIELD_ID>`` suffix xradio appends, which
      :func:`~.node.field_name_without_xradio_suffix` removes again.
      Without it, an MSv2 field name ending in ``_<digits>`` would be
      truncated.
    - ``phased_array_xds`` is the one read by :func:`read_phased_array_xds`.
    """
    aligned = node.copy(deep=False)
    ds = node.to_dataset(inherit=False)

    (data_group,) = node.attrs["data_groups"].values()
    flag = data_group["flag"]
    ds = ds.drop_vars(
        [name for name in _EXTRA_VARIABLES if name in ds]
    ).assign({flag: ds[flag].astype(bool)})

    field_name = str(np.asarray(ds.field_name.values)[0])
    xradio_field_name = f"{field_name}_{field_id_}"
    aligned.ds = ds.assign_coords(
        field_name=ds.field_name.copy(
            data=np.full(ds.sizes["time"], xradio_field_name)
        )
    )

    for child_name in node.children:
        child = node[child_name]
        if child.attrs.get("type") == "field_and_source":
            child_ds = child.to_dataset(inherit=False)
            aligned[child_name] = xr.DataTree(
                child_ds.assign_coords(
                    field_name=[
                        xradio_field_name if name == field_name else name
                        for name in child_ds.field_name.values
                    ]
                )
            )

    if "phased_array_xds" in aligned.children:
        del aligned["phased_array_xds"]
    if phased_array is not None:
        aligned["phased_array_xds"] = xr.DataTree(phased_array)

    return aligned


def _is_processing_set(path: str) -> bool:
    """Whether ``path`` is a zarr store holding an xradio Processing Set."""
    if not os.path.isdir(path):
        return False
    try:
        attrs = zarr.open_group(path, mode="r").attrs
    except Exception:  # pylint: disable=broad-exception-caught
        return False
    return attrs.get("type") == "processing_set"


class ProcessingSet:
    """
    One input, an xradio Processing Set (zarr) or an MSv2 measurement set,
    read lazily as MSv4.

    Nothing is opened until needed. MSv2 inputs are read in place with
    xarray-ms, one MSv4 node per partition (OBSERVATION_ID, PROCESSOR_ID,
    DATA_DESC_ID, OBS_MODE and FIELD_ID), and their nodes are aligned with
    the MSv4 xradio converts an MSv2 to.

    Parameters
    ----------
    path
        Path to the Processing Set or MSv2.
    """

    def __init__(self, path: str):
        self.path = path
        self._msv2_trees: dict[tuple, xr.DataTree] = {}

    def __repr__(self) -> str:
        return f"ProcessingSet({self.path!r})"

    @cached_property
    def input_type(self) -> InputType:
        """
        ``"ps"`` for a Processing Set, ``"msv2"`` for an MSv2.

        Raises
        ------
        ValueError
            If the input is neither.
        """
        if _is_processing_set(self.path):
            return "ps"
        if is_msv2(self.path):
            return "msv2"
        raise ValueError(
            f"Input {self.path} is neither an MSv2 measurement set nor an "
            "xradio Processing Set"
        )

    @property
    def prefix(self) -> str:
        """
        Output prefix, i.e. the basename of the input without a known
        suffix, e.g. ``obs1`` for ``/data/obs1.ms`` or
        ``/data/obs1.ps.zarr``.
        """
        name = os.path.basename(os.path.normpath(self.path))
        for suffix in _INPUT_SUFFIXES:
            if name.endswith(suffix) and len(name) > len(suffix):
                return name[: -len(suffix)]
        return name

    def _tree(self, chunks: Optional[Mapping[str, int]] = None) -> xr.DataTree:
        """
        Tree of all MSv4 nodes, opened lazily.

        A Processing Set is opened with its stored chunks: it is only used
        for metadata, :meth:`node` opens a single node with ``chunks``. An
        MSv2 is opened with ``chunks``, as xarray-ms opens all partitions
        at once.
        """
        if self.input_type == "ps":
            return self._ps_tree
        key = tuple(sorted((chunks or {}).items()))
        if key not in self._msv2_trees:
            self._msv2_trees[key] = open_tree(self.path, chunks)
        return self._msv2_trees[key]

    @cached_property
    def _ps_tree(self) -> xr.DataTree:
        return xr.open_datatree(self.path, engine="zarr", chunks={})

    def _query(self, scan_intents: Optional[list[str]]) -> xr.DataTree:
        tree = self._tree()
        if scan_intents is None:
            return tree
        return tree.xr_ps.query(scan_intents=scan_intents)

    def node_names(
        self, scan_intents: Optional[list[str]] = None
    ) -> list[str]:
        """
        Names of the MSv4 nodes.

        Parameters
        ----------
        scan_intents
            If given, only nodes with one of these scan intents.
        """
        return list(self._query(scan_intents).children)

    def summary(
        self, scan_intents: Optional[list[str]] = None
    ) -> pd.DataFrame:
        """
        xradio summary of the MSv4 nodes, one row per node: name, shape,
        field names, spectral window name, polarizations, scan intents,
        frequency range, ...

        For MSv2 inputs, field names are those of the MSv2, without the
        ``_<FIELD_ID>`` suffix :meth:`node` adds, and spectral windows are
        unnamed.

        Parameters
        ----------
        scan_intents
            If given, only nodes with one of these scan intents.

        Returns
        -------
            One row per node, or an empty DataFrame without nodes.
        """
        tree = self._query(scan_intents)
        if not tree.children:
            return pd.DataFrame()
        return tree.xr_ps.summary()

    def node(
        self,
        name: str,
        data_group: DataGroup = "base",
        chunks: Optional[Mapping[str, int]] = None,
    ) -> MSv4Node:
        """
        Open one MSv4 node, with a single data group.

        Parameters
        ----------
        name
            Node name, see :meth:`node_names`.
        data_group
            Data group to keep. Variables of other data groups are dropped.
            MSv2 columns DATA, CORRECTED_DATA and MODEL_DATA are read as the
            data groups ``base``, ``corrected`` and ``model``.
        chunks
            Chunk sizes along dimensions of the main dataset, e.g.
            ``{"frequency": 32}``. Dimensions not given are whole. They are
            given to the engine (zarr or xarray-ms), so the node is read
            with them and does not need rechunking.

        Returns
        -------
            The node, opened lazily.

        Raises
        ------
        KeyError
            If there is no node ``name``.
        ValueError
            If the node has no data group ``data_group``.
        """
        if self.input_type == "ps":
            tree = self._open_ps_node(name, chunks)
        else:
            tree = self._tree(chunks)[name]

        available = list(tree.attrs["data_groups"])
        if data_group not in available:
            raise ValueError(
                f"Data group {data_group!r} not found in {self.path}/{name}. "
                f"Available data groups: {available}"
            )
        tree = tree.xr_ms.sel(data_group_name=data_group)

        if self.input_type == "msv2":
            tree = self._align_msv2_node(tree)
        return MSv4Node(tree)

    def _open_ps_node(
        self, name: str, chunks: Optional[Mapping[str, int]]
    ) -> xr.DataTree:
        if name not in self._ps_tree.children:
            raise KeyError(f"No MSv4 node {name!r} in {self.path}")
        engine_chunks = {dim: -1 for dim in _MAIN_DIMS} | dict(chunks or {})
        tree = xr.open_datatree(
            self.path, engine="zarr", group=name, chunks=engine_chunks
        )
        tree.name = name
        return tree

    def _align_msv2_node(self, tree: xr.DataTree) -> xr.DataTree:
        field_name = str(tree.ds.field_name.values[0])
        antenna_xds = tree["antenna_xds"].to_dataset(inherit=False)
        return align_node(
            tree,
            field_id(self.path, field_name),
            read_phased_array_xds(self.path, antenna_xds),
        )

    def _require_msv2(self, val: str):
        if self.input_type != "msv2":
            raise ValueError(f"{val} is only defined for MSv2 inputs")

    def msv2_node_names(
        self,
        field_id: int,
        ddi_id: int,
        scan_intents: Optional[list[str]] = None,
    ) -> list[str]:
        """
        Names of the MSv4 nodes of an MSv2 holding a FIELD_ID and
        DATA_DESC_ID.

        Parameters
        ----------
        field_id
            MSv2 FIELD_ID.
        ddi_id
            MSv2 DATA_DESC_ID.
        scan_intents
            If given, only nodes with one of these scan intents.

        Raises
        ------
        ValueError
            If the input is not an MSv2, or the field or data description
            does not exist.
        NotImplementedError
            If another field has the same name, as their nodes cannot be
            told apart.
        """
        self._require_msv2("Selection by FIELD_ID and DATA_DESC_ID")
        return partition_names(
            self._query(scan_intents), self.path, field_id, ddi_id
        )

    def msv2_selection_shape(
        self, field_id: int, ddi_id: int
    ) -> tuple[int, int, int, int]:
        """
        Approximate visibility shape of a FIELD_ID and DATA_DESC_ID of an
        MSv2, read from its tables without opening it.

        Returns
        -------
            ``(ntimes, nbaselines, nchannels, npols)``. The number of
            baselines is the average number of rows per time step.

        Raises
        ------
        ValueError
            If the input is not an MSv2, ``ddi_id`` does not exist, or no
            rows match the selection.
        """
        self._require_msv2("Selection by FIELD_ID and DATA_DESC_ID")
        return read_selection_shape(self.path, field_id, ddi_id)

    def station_layout(self) -> dict[str, np.ndarray]:
        """
        Station layout needed by EveryBeam, see
        :attr:`~.node.MSv4Node.station_layout`.

        It does not depend on the field or spectral window, so it is read
        from any node, or for an MSv2, from its tables.

        Raises
        ------
        ValueError
            If there is no MSv4 node, or it has no phased array.
        """
        if self.input_type == "msv2":
            # pylint: disable-next=import-outside-toplevel
            from ..visibility import read_antenna_response_data

            return {
                key: value
                for key, value in read_antenna_response_data(self.path).items()
                if key != "delay_directions"
            }

        first_node = next(iter(self._ps_tree.children.values()), None)
        if first_node is None:
            raise ValueError(f"No MSv4 data in {self.path}")
        return _station_layout(first_node)
