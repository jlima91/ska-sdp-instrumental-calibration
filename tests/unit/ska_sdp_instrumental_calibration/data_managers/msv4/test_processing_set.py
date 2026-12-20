import numpy as np
import pytest
import xarray as xr

from ska_sdp_instrumental_calibration.data_managers.msv4 import (
    MSv4Node,
    ProcessingSet,
    field_name_without_xradio_suffix,
)
from ska_sdp_instrumental_calibration.data_managers.msv4.processing_set import (  # noqa: E501
    align_node,
)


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
        xr.Dataset(
            coords={
                "antenna_name": ["S0"],
                "station_name": ("antenna_name", ["s"]),
            },
            attrs={"type": "phased_array", "from": "xarray-ms"},
        )
    )
    return node


def test_should_align_xarray_ms_node_with_xradio(make_ms_xdt):
    # An MSv2 field name that itself ends like an xradio suffix
    node = _as_xarray_ms_node(make_ms_xdt(), "PKS_1934")

    aligned = align_node(node, 3)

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
    # The phased array of xarray-ms, without coordinates xradio lacks
    assert aligned["phased_array_xds"].attrs["from"] == "xarray-ms"
    assert "station_name" not in aligned["phased_array_xds"].coords
    # The input node is unchanged
    assert node.ds.FLAG.dtype == np.uint8
    assert MSv4Node(node).field_name == "PKS_1934"
    assert "station_name" in node["phased_array_xds"].coords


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
