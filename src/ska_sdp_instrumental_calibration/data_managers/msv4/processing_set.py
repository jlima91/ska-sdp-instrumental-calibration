"""
One input of the pipeline, an xradio Processing Set or an MSv2, opened
lazily as a tree of MSv4 nodes.

MSv2 inputs are read in place with xarray-ms, and their nodes aligned
with the MSv4 that xradio converts an MSv2 to, so that the rest of the
pipeline only deals with the xradio MSv4 schema. MSv2 subtables are read
with arcae where xarray-ms does not give what is needed (selection by
FIELD_ID and DATA_DESC_ID).
"""

import logging
import os
from functools import cached_property
from typing import Literal, Mapping, Optional

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from arcae import table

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

# Coordinates of the xarray-ms phased_array_xds, copied from its
# antenna_xds, that xradio does not convert
_EXTRA_PHASED_ARRAY_COORDS = ("telescope_name", "mount", "station_name")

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


def _getcell(tb, column: str, row: int):
    """One cell of an arcae table, as python-casacore ``getcell``."""
    return tb.getcol(column, (np.array([row]),))[0]


def _ddi_spw_and_pol(ms_path: str, ddi_id: int) -> tuple[int, int]:
    """SPECTRAL_WINDOW_ID and POLARIZATION_ID of a DATA_DESC_ID."""
    with table(f"{ms_path}/DATA_DESCRIPTION") as tb:
        if not 0 <= ddi_id < tb.nrow():
            raise ValueError(
                f"DATA_DESC_ID {ddi_id} not found in {ms_path}, which has "
                f"{tb.nrow()} data descriptions"
            )
        return (
            _getcell(tb, "SPECTRAL_WINDOW_ID", ddi_id),
            _getcell(tb, "POLARIZATION_ID", ddi_id),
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

    with table(f"{ms_path}/SPECTRAL_WINDOW") as tb:
        nchannels = int(_getcell(tb, "NUM_CHAN", spw_id))

    with table(f"{ms_path}/POLARIZATION") as tb:
        npols = int(_getcell(tb, "NUM_CORR", pol_id))

    with table(ms_path) as tb:
        rows = np.flatnonzero(
            (tb.getcol("FIELD_ID") == field_id)
            & (tb.getcol("DATA_DESC_ID") == ddi_id)
        )
        nrows = len(rows)
        # arcae reads every row for an empty index
        ntimes = len(np.unique(tb.getcol("TIME", (rows,)))) if nrows else 0

    if nrows == 0:
        raise ValueError(
            f"No rows with FIELD_ID {field_id} and DATA_DESC_ID {ddi_id} "
            f"in {ms_path}"
        )

    return ntimes, nrows // ntimes, nchannels, npols


def _field_names(ms_path: str) -> list[str]:
    with table(f"{ms_path}/FIELD") as tb:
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

    with table(f"{ms_path}/SPECTRAL_WINDOW") as tb:
        frequency = np.asarray(_getcell(tb, "CHAN_FREQ", spw_id))

    with table(f"{ms_path}/POLARIZATION") as tb:
        polarization = [
            _CORR_TYPE_NAMES.get(int(corr), str(corr))
            for corr in _getcell(tb, "CORR_TYPE", pol_id)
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


def align_node(
    node: xr.DataTree,
    field_id_: int,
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
    - ``phased_array_xds`` is the one xarray-ms (>= 0.5.16) reads from the
      MSv2 PHASED_ARRAY table, without the antenna coordinates xradio does
      not convert (telescope_name, mount, station_name).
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

    if "phased_array_xds" in node.children:
        phased_array = node["phased_array_xds"].to_dataset(inherit=False)
        aligned["phased_array_xds"] = xr.DataTree(
            phased_array.drop_vars(
                [
                    name
                    for name in _EXTRA_PHASED_ARRAY_COORDS
                    if name in phased_array.coords
                ]
            )
        )

    return aligned


def _require_filled_weights(ms_path: str, field_id_: int) -> None:
    """
    Check that the weights xarray-ms reads for a field are defined.

    xarray-ms reads WEIGHT_SPECTRUM whenever the column exists, and gives
    NaN weights if its cells are not filled. The MSv2 Visibility reader
    falls back to WEIGHT in this case, which xarray-ms does not support.

    Raises
    ------
    ValueError
        If the MSv2 has a WEIGHT_SPECTRUM column without data.
    """
    from ..visibility import _column_has_data

    with table(ms_path) as tb:
        if "WEIGHT_SPECTRUM" not in tb.columns():
            return
        first_row = np.flatnonzero(tb.getcol("FIELD_ID") == field_id_)[0]
        if not _column_has_data(tb, "WEIGHT_SPECTRUM", first_row):
            raise ValueError(
                f"The WEIGHT_SPECTRUM column of {ms_path} exists but has no "
                "data. Fill it, or remove it to use the WEIGHT column."
            )


def _is_processing_set(path: str) -> bool:
    """Whether ``path`` is a zarr store holding an xradio Processing Set."""
    if not os.path.isdir(path):
        return False
    try:
        attrs = zarr.open_group(path, mode="r").attrs
    except Exception:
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
        field_id_ = field_id(self.path, field_name)
        _require_filled_weights(self.path, field_id_)
        return align_node(tree, field_id_)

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

    @cached_property
    def array_centre(self) -> Optional[list[float]]:
        """
        Array reference position that OSKAR centres TEC screens on, as ITRF
        coordinates in metres.

        It is read from the non-standard ``OBSERVATION::ARRAY_CENTER``
        column written by OSKAR. None for an MSv2 without this column, and
        for a Processing Set, as MSv4 does not have it.
        """
        if self.input_type != "msv2":
            return None
        from ..visibility import read_array_centre

        return read_array_centre(self.path)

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
