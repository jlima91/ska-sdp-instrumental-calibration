import numpy as np
import pytest
import xarray as xr
from mock import MagicMock, patch

from ska_sdp_instrumental_calibration.data_managers.msv4 import (
    MSv4Node,
    ProcessingSet,
    field_name_without_xradio_suffix,
)
from ska_sdp_instrumental_calibration.data_managers.msv4.processing_set import (  # noqa: E501
    align_node,
    read_phased_array_xds,
)

MODULE = "ska_sdp_instrumental_calibration.data_managers.msv4.processing_set"


def _as_xarray_ms_node(ms_xdt: MSv4Node, field_name: str) -> xr.DataTree:
    """
    MSv4 node as read by xarray-ms: uint8 FLAG, SIGMA_SPECTRUM, field names
    without the xradio suffix, and its own phased_array_xds.
    """
    node = ms_xdt.tree.copy(deep=False)
    ds = ms_xdt.tree.to_dataset(inherit=False)
    node.ds = ds.assign(
        FLAG=ds.FLAG.astype(np.uint8),
        SIGMA_SPECTRUM=ds.WEIGHT,
    ).assign_coords(field_name=("time", [field_name] * ds.sizes["time"]))
    field_and_source = ms_xdt["field_and_source_base_xds"].to_dataset()
    node["field_and_source_base_xds"] = xr.DataTree(
        field_and_source.assign_coords(field_name=[field_name]).assign_attrs(
            type="field_and_source"
        )
    )
    node["phased_array_xds"] = xr.DataTree(
        xr.Dataset(attrs={"type": "phased_array", "from": "xarray-ms"})
    )
    return node


def test_should_align_xarray_ms_node_with_xradio(make_ms_xdt):
    # An MSv2 field name that itself ends like an xradio suffix
    node = _as_xarray_ms_node(make_ms_xdt(), "PKS_1934")
    phased_array = xr.Dataset(attrs={"type": "phased_array", "from": "inst"})

    aligned = align_node(node, 3, phased_array)

    assert aligned.ds.FLAG.dtype == bool
    np.testing.assert_array_equal(
        aligned.ds.FLAG.values, node.ds.FLAG.values.astype(bool)
    )
    assert "SIGMA_SPECTRUM" not in aligned.ds
    assert MSv4Node(aligned).field_name == "PKS_1934_3"
    assert (aligned.ds.field_name.values == "PKS_1934_3").all()
    assert field_name_without_xradio_suffix(MSv4Node(aligned).field_name) == (
        "PKS_1934"
    )
    # The phase centre is still found by field name
    assert (
        MSv4Node(aligned).phase_centre.separation(MSv4Node(node).phase_centre)
        == 0
    )
    assert aligned["phased_array_xds"].attrs["from"] == "inst"
    # The input node is unchanged
    assert node.ds.FLAG.dtype == np.uint8
    assert MSv4Node(node).field_name == "PKS_1934"
    assert node["phased_array_xds"].attrs["from"] == "xarray-ms"


def test_should_drop_xarray_ms_phased_array_without_inst_one(make_ms_xdt):
    node = _as_xarray_ms_node(make_ms_xdt(), "CAL")

    aligned = align_node(node, 0, None)

    assert "phased_array_xds" not in aligned.children


class _FakeTable:
    """casacore table context manager returning the given columns."""

    def __init__(self, columns: dict, nrows: int | None = None):
        self._columns = columns
        self._nrows = (
            nrows
            if nrows is not None
            else len(next(iter(columns.values()), []))
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def nrows(self):
        return self._nrows

    def getcol(self, name):
        return np.asarray(self._columns[name])


ANTENNA_TABLE_NAMES = ["S0", "S1", "S2"]
NELEMENTS = 4


def _antenna_xds(names):
    return xr.Dataset(
        coords={
            "antenna_name": names,
            "receptor_label": ["pol_0", "pol_1"],
            "polarization_type": (
                ("antenna_name", "receptor_label"),
                [["X", "Y"]] * len(names),
            ),
        }
    )


def _phased_array_columns(transposed: bool):
    """PHASED_ARRAY of ANTENNA_IDs 2, 0, 1, in (3, nelements) cells."""
    antenna_ids = np.array([2, 0, 1])
    offsets = np.arange(3 * 3 * NELEMENTS, dtype=float).reshape(
        3, 3, NELEMENTS
    )
    flags = np.zeros((3, 2, NELEMENTS), dtype=bool)
    flags[:, 1, -1] = True
    if transposed:
        offsets, flags = offsets.transpose(0, 2, 1), flags.transpose(0, 2, 1)
    return (
        antenna_ids,
        offsets,
        flags,
        {
            "ANTENNA_ID": antenna_ids,
            "COORDINATE_AXES": np.arange(27, dtype=float).reshape(3, 3, 3),
            "ELEMENT_OFFSET": offsets,
            "ELEMENT_FLAG": flags,
        },
    )


def _patch_tables(phased_array_columns, nrows=None):
    def open_table(path, ack=False):
        if path.endswith("/PHASED_ARRAY"):
            return _FakeTable(phased_array_columns, nrows)
        return _FakeTable({"NAME": ANTENNA_TABLE_NAMES})

    return patch(f"{MODULE}.table", side_effect=open_table)


@pytest.mark.parametrize("transposed", [False, True])
def test_should_read_phased_array_in_antenna_xds_order(transposed):
    antenna_ids, _, _, columns = _phased_array_columns(transposed)
    _, offsets, flags, _ = _phased_array_columns(False)

    with patch(f"{MODULE}.os.path.isdir", return_value=True), _patch_tables(
        columns
    ):
        phased_array = read_phased_array_xds(
            "/data/a.ms", _antenna_xds(["S1", "S2"])
        )

    # Rows of ANTENNA_ID 1 (S1) and 2 (S2)
    rows = [list(antenna_ids).index(1), list(antenna_ids).index(2)]
    assert list(phased_array.antenna_name.values) == ["S1", "S2"]
    np.testing.assert_array_equal(
        phased_array.PHASED_ARRAY_ELEMENT_OFFSET.values, offsets[rows]
    )
    np.testing.assert_array_equal(
        phased_array.PHASED_ARRAY_ELEMENT_FLAG.values, flags[rows]
    )
    np.testing.assert_array_equal(
        phased_array.PHASED_ARRAY_COORDINATE_AXES.values,
        columns["COORDINATE_AXES"][rows],
    )
    np.testing.assert_array_equal(
        phased_array.PHASED_ARRAY_ELEMENT_COUNT.values, [NELEMENTS] * 2
    )
    assert phased_array.PHASED_ARRAY_ELEMENT_OFFSET.dims == (
        "antenna_name",
        "cartesian_pos_label_local",
        "element_id",
    )
    assert phased_array.attrs == {"type": "phased_array"}


def test_should_raise_for_unsupported_phased_array_layout():
    *_, columns = _phased_array_columns(False)
    columns["ELEMENT_FLAG"] = np.zeros((3, 5, NELEMENTS), dtype=bool)

    with patch(f"{MODULE}.os.path.isdir", return_value=True), _patch_tables(
        columns
    ), pytest.raises(ValueError, match="Unsupported PHASED_ARRAY layout"):
        read_phased_array_xds("/data/a.ms", _antenna_xds(["S0"]))


def test_should_raise_for_antenna_missing_from_phased_array():
    *_, columns = _phased_array_columns(False)
    columns = {
        name: column[:2] for name, column in columns.items()
    }  # ANTENNA_IDs 2 and 0 only

    with patch(f"{MODULE}.os.path.isdir", return_value=True), _patch_tables(
        columns
    ), pytest.raises(ValueError, match=r"\['S1'\] are missing"):
        read_phased_array_xds("/data/a.ms", _antenna_xds(["S0", "S1"]))


def test_should_not_read_empty_phased_array():
    with patch(f"{MODULE}.os.path.isdir", return_value=True), _patch_tables(
        {}, nrows=0
    ):
        assert (
            read_phased_array_xds("/data/a.ms", _antenna_xds(["S0"])) is None
        )


def test_should_not_read_phased_array_without_table():
    table = MagicMock()
    with patch(f"{MODULE}.os.path.isdir", return_value=False), patch(
        f"{MODULE}.table", table
    ):
        assert (
            read_phased_array_xds("/data/a.ms", _antenna_xds(["S0"])) is None
        )
    table.assert_not_called()


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/data/obs1.ms", "obs1"),
        ("/data/obs1.ms/", "obs1"),
        ("/data/obs1.ps.zarr", "obs1"),
        ("/data/obs1.zarr", "obs1"),
        ("/data/obs1.ps", "obs1"),
        ("/data/obs1", "obs1"),
        ("/data/.ms", ".ms"),
    ],
)
def test_prefix_should_strip_known_suffixes(path, expected):
    assert ProcessingSet(path).prefix == expected


def test_should_not_open_anything_on_construction(tmp_path):
    # Neither an MSv2 nor a Processing Set: only fails when used
    ps = ProcessingSet(tmp_path.as_posix())

    with pytest.raises(ValueError, match="neither an MSv2"):
        _ = ps.input_type


def test_should_detect_msv2_by_its_table(tmp_path):
    (tmp_path / "table.dat").touch()

    assert ProcessingSet(tmp_path.as_posix()).input_type == "msv2"


def test_should_select_by_ids_in_msv2_only(tmp_path, monkeypatch):
    ps = ProcessingSet(tmp_path.as_posix())
    monkeypatch.setattr(
        ProcessingSet, "input_type", property(lambda self: "ps")
    )

    with pytest.raises(ValueError, match="only defined for MSv2"):
        ps.msv2_node_names(0, 0)
    with pytest.raises(ValueError, match="only defined for MSv2"):
        ps.msv2_selection_shape(0, 0)
