import numpy as np
import pandas as pd
import pytest
import xarray as xr
from mock import MagicMock, call, patch

from ska_sdp_instrumental_calibration.data_managers.msv4 import (
    MSReader,
    MSv4Node,
)

MODULE = "ska_sdp_instrumental_calibration.data_managers.msv4.reader"


def _ps(path, input_type="ps", prefix=None):
    """ProcessingSet mock."""
    ps = MagicMock(name=path, path=path, input_type=input_type)
    ps.prefix = prefix or path.rsplit("/", 1)[-1].split(".")[0]
    return ps


@pytest.fixture
def ps_class():
    with patch(f"{MODULE}.ProcessingSet") as mock:
        mock.side_effect = lambda path: _ps(
            path, "msv2" if path.endswith(".ms") else "ps"
        )
        yield mock


def _summary(rows):
    """xradio summary of nodes given as (name, field_names, spw, ntimes)."""
    return pd.DataFrame(
        [
            {
                "name": name,
                "field_name": fields,
                "spw_name": spw,
                "shape": (ntimes, 3, 6, 4),
            }
            for name, fields, spw, ntimes in rows
        ]
    )


def _with_time_and_field(ms_xdt, times, field_names):
    """Node of ``ms_xdt`` over other times and fields."""
    tree = ms_xdt.tree.copy(deep=False)
    tree.ds = (
        ms_xdt.to_dataset()
        .isel(time=np.arange(len(times)) % ms_xdt.ds.time.size)
        .assign_coords(time=times, field_name=("time", field_names))
    )
    return MSv4Node(tree)


# --- checks run on construction ---------------------------------------------


def test_should_raise_without_inputs(ps_class):
    with pytest.raises(ValueError, match="No input visibilities"):
        MSReader([])


def test_should_raise_for_mixed_inputs(ps_class):
    with pytest.raises(ValueError, match="mix MSv2"):
        MSReader(["/data/a.ms", "/data/b.ps.zarr"])


def test_should_raise_for_inputs_with_the_same_prefix(ps_class):
    with pytest.raises(ValueError, match=r"duplicates: \['obs'\]"):
        MSReader(["/night1/obs.ms", "/night2/obs.ms"])


def test_should_keep_inputs_in_order(ps_class):
    reader = MSReader(["/data/b.ms", "/data/a.ms"])

    assert [ps.path for ps in reader.inputs] == ["/data/b.ms", "/data/a.ms"]
    assert reader.input_type == "msv2"


# --- Processing Set inputs ---------------------------------------------------


def test_should_select_field_and_spw_partitions_of_a_processing_set(
    ps_class, make_ms_xdt
):
    reader = MSReader(
        ["/data/obs.ps.zarr"],
        field_name="field_0",
        spw_name="spw_1",
        scan_intents=["CALIBRATE_BANDPASS#ON_SOURCE"],
        data_group="model",
    )
    (ps,) = reader.inputs
    ps.summary.return_value = _summary(
        [
            ("n0", ["field_0"], "spw_1", 4),
            ("n1", ["G_1"], "spw_1", 4),
            ("n2", ["field_0"], "spw_2", 4),
        ]
    )
    ps.node.return_value = make_ms_xdt()

    reader.read(2)

    ps.summary.assert_called_with(["CALIBRATE_BANDPASS#ON_SOURCE"])
    ps.node.assert_called_once_with("n0", "model", {"frequency": 2})


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, r"2 fields \['F_0', 'G_1'\]. Set field_name"),
        ({"field_name": "X"}, "field_name 'X' not found"),
        ({"field_name": "F_0", "spw_name": "spw_9"}, "spw_name 'spw_9'"),
    ],
)
def test_should_raise_for_ambiguous_or_absent_selection(
    ps_class, kwargs, message
):
    reader = MSReader(["/data/obs.ps.zarr"], **kwargs)
    reader.inputs[0].summary.return_value = _summary(
        [("n0", ["F_0"], "spw_1", 4), ("n1", ["G_1"], "spw_1", 4)]
    )

    with pytest.raises(ValueError, match=message):
        reader.read(2)


def test_should_raise_when_no_partition_matches_scan_intents(ps_class):
    reader = MSReader(["/data/obs.ps.zarr"], scan_intents=["OTHER"])
    reader.inputs[0].summary.return_value = pd.DataFrame()

    with pytest.raises(ValueError, match="No MSv4 data"):
        reader.read(2)


def test_should_combine_partitions_along_time_keeping_the_field(
    ps_class, make_ms_xdt
):
    ms_xdt = make_ms_xdt()
    times = ms_xdt.ds.time.values
    later = times + 100.0
    reader = MSReader(["/data/obs.ps.zarr"], field_name="field_0")
    (ps,) = reader.inputs
    ps.summary.return_value = _summary(
        [
            ("late", ["field_0", "other_1"], "spw", 4),
            ("early", ["field_0"], "spw", 4),
        ]
    )
    nodes = {
        # The later partition holds two fields along time
        "late": _with_time_and_field(
            ms_xdt, later, ["field_0", "other_1"] * 2
        ),
        "early": ms_xdt,
    }
    ps.node.side_effect = lambda name, data_group, chunks: nodes[name]

    (combined,) = reader.read(2)

    assert isinstance(combined, MSv4Node)
    np.testing.assert_array_equal(
        combined.ds.time.values, np.concatenate([times, later[::2]])
    )
    assert set(combined.ds.field_name.values) == {"field_0"}
    assert set(combined.children) == set(ms_xdt.children)


def test_should_estimate_processing_set_shape_from_the_summary(ps_class):
    reader = MSReader(["/data/obs.ps.zarr"])
    (ps,) = reader.inputs
    ps.summary.return_value = _summary(
        [("n0", ["F_0"], "spw", 4), ("n1", ["F_0"], "spw", 6)]
    )

    assert reader.selection_shape(ps) == (10, 3, 6, 4)


# --- MSv2 inputs -------------------------------------------------------------


def test_should_select_msv2_partitions_by_field_and_ddi(ps_class, make_ms_xdt):
    reader = MSReader(
        ["/data/a.ms"],
        field_id=2,
        ddi_id=3,
        field_name="ignored",
        scan_intents=["CALIBRATE_BANDPASS#ON_SOURCE"],
    )
    (ps,) = reader.inputs
    ps.msv2_node_names.return_value = ["a_partition_000"]
    ps.node.return_value = make_ms_xdt()

    (node,) = reader.read(8)

    ps.msv2_node_names.assert_called_once_with(
        2, 3, ["CALIBRATE_BANDPASS#ON_SOURCE"]
    )
    ps.node.assert_called_once_with(
        "a_partition_000", "base", {"frequency": 8}
    )
    ps.summary.assert_not_called()
    assert node.tree is ps.node.return_value.tree


def test_should_raise_when_no_msv2_partition_matches(ps_class):
    reader = MSReader(["/data/a.ms"], field_id=1)
    reader.inputs[0].msv2_node_names.return_value = []

    with pytest.raises(ValueError, match="No data with FIELD_ID 1"):
        reader.read(8)


def test_should_choose_chunks_from_the_selection_shape(ps_class, make_ms_xdt):
    reader = MSReader(["/data/a.ms"], field_id=1, ddi_id=2)
    (ps,) = reader.inputs
    ps.msv2_selection_shape.return_value = (10, 21, 64, 4)
    ps.msv2_node_names.return_value = ["p"]
    ps.node.return_value = make_ms_xdt()
    estimate = MagicMock(return_value=16)

    reader.read(estimate)

    ps.msv2_selection_shape.assert_called_once_with(1, 2)
    estimate.assert_called_once_with((10, 21, 64, 4))
    assert ps.node.call_args == call("p", "base", {"frequency": 16})


# --- per-field compatibility -------------------------------------------------


@pytest.fixture
def two_msv2_inputs(ps_class, make_ms_xdt):
    reader = MSReader(["/data/a.ms", "/data/b.ms"])
    for ps in reader.inputs:
        ps.msv2_node_names.return_value = ["p"]
        ps.node.return_value = make_ms_xdt()
    return reader


def test_should_read_compatible_inputs_of_the_same_field(two_msv2_inputs):
    nodes = two_msv2_inputs.read(2)

    assert len(nodes) == 2


def _with_dataset(ms_xdt, ds):
    tree = ms_xdt.tree.copy(deep=False)
    tree.ds = ds
    return MSv4Node(tree)


@pytest.mark.parametrize(
    "change, what",
    [
        (
            lambda node: _with_dataset(
                node,
                node.to_dataset().assign_coords(
                    frequency=node.ds.frequency.values + 1
                ),
            ),
            "frequencies",
        ),
        (
            lambda node: _with_dataset(
                node,
                node.to_dataset().assign_coords(
                    polarization=["XX", "XY", "YX", "XX"]
                ),
            ),
            "polarizations",
        ),
    ],
)
def test_should_raise_for_incompatible_inputs_of_the_same_field(
    two_msv2_inputs, change, what
):
    second = two_msv2_inputs.inputs[1]
    second.node.return_value = change(second.node.return_value)

    with pytest.raises(ValueError, match=f"different {what}"):
        two_msv2_inputs.read(2)


def test_should_raise_for_inputs_of_the_same_field_with_other_antennas(
    two_msv2_inputs,
):
    second = two_msv2_inputs.inputs[1]
    node = second.node.return_value
    tree = node.tree.copy(deep=False)
    tree["antenna_xds"] = xr.DataTree(
        node["antenna_xds"].to_dataset().isel(antenna_name=[1, 0, 2])
    )
    second.node.return_value = MSv4Node(tree)

    with pytest.raises(ValueError, match="different antennas"):
        two_msv2_inputs.read(2)


def test_should_not_compare_inputs_of_other_fields(two_msv2_inputs):
    second = two_msv2_inputs.inputs[1]
    node = second.node.return_value
    second.node.return_value = _with_dataset(
        node,
        node.to_dataset().assign_coords(
            frequency=node.ds.frequency.values + 1,
            field_name=("time", ["other_1"] * node.ds.time.size),
        ),
    )

    assert len(two_msv2_inputs.read(2)) == 2
