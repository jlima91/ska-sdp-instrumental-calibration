import pytest
import xarray as xr

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.gain_fits import (
    export_gain_fits_to_zarr,
    get_gain_fits_paths,
    read_gain_fits,
)

ATTRS = {"soltype": "amp-phase", "normalize_gains": 1}


def test_should_write_fits_gains_and_attrs_to_zarr(gain_fits, gaintable):
    filename = "/qa/dir/derived/ms_a/gain_fit_flag.zarr"

    export_gain_fits_to_zarr(gain_fits, gaintable, filename, attrs=ATTRS)

    actual = xr.open_zarr(filename).compute()

    assert set(actual.data_vars) == {
        "amp_fit",
        "phase_fit",
        "CALPARAM_GAIN",
        "CALPARAM_WEIGHT",
    }
    assert actual.attrs == ATTRS
    for name, fit in gain_fits.items():
        xr.testing.assert_allclose(actual[name], fit.compute())
    xr.testing.assert_equal(actual.CALPARAM_GAIN, gaintable.CALPARAM_GAIN)
    xr.testing.assert_equal(actual.CALPARAM_WEIGHT, gaintable.CALPARAM_WEIGHT)


def test_should_overwrite_existing_store(gain_fits, gaintable):
    filename = "/qa/dir/derived/ms_a/gain_fit_flag.zarr"

    export_gain_fits_to_zarr(
        {"amp_fit": gain_fits["amp_fit"]}, gaintable, filename
    )
    export_gain_fits_to_zarr(
        {"phase_fit": gain_fits["phase_fit"]}, gaintable, filename
    )

    actual = xr.open_zarr(filename)

    assert set(actual.data_vars) == {
        "phase_fit",
        "CALPARAM_GAIN",
        "CALPARAM_WEIGHT",
    }
    assert actual.attrs == {}


def test_should_get_gain_fits_of_each_ms(build_field_metadata):
    field_metadata = build_field_metadata(
        gain_fits={
            "ms_a": "/qa/dir/derived/ms_a/gain_fit_flag.zarr",
            "ms_b": "/qa/dir/derived/ms_b/gain_fit_flag.zarr",
        }
    )

    assert get_gain_fits_paths(field_metadata) == [
        "/qa/dir/derived/ms_a/gain_fit_flag.zarr",
        "/qa/dir/derived/ms_b/gain_fit_flag.zarr",
    ]


def test_should_raise_if_no_gain_fits_are_recorded(build_field_metadata):
    field_metadata = build_field_metadata(gain_fits=None)

    with pytest.raises(RunMetadataError, match="No gain fits recorded"):
        get_gain_fits_paths(field_metadata)


def test_should_read_gain_fits_as_exported(gain_fits_paths):
    path = gain_fits_paths["ms_a"]

    actual = read_gain_fits([path])

    xr.testing.assert_equal(actual, xr.open_zarr(path).compute())
    assert actual.attrs == ATTRS


def test_should_join_gain_fits_of_all_ms_along_time(gain_fits_paths):
    actual = read_gain_fits([gain_fits_paths["ms_b"], gain_fits_paths["ms_a"]])

    assert actual.time.values.tolist() == [10.0, 20.0]
    assert actual.attrs == ATTRS


def test_should_raise_if_no_gain_fits_are_given():
    with pytest.raises(RunMetadataError, match="No gain fits recorded"):
        read_gain_fits([])


def test_should_raise_if_gain_fits_were_not_produced():
    with pytest.raises(
        RunMetadataError, match="Gain fits /qa/dir/missing.zarr were not"
    ):
        read_gain_fits(["/qa/dir/missing.zarr"])


def test_should_raise_if_gain_fits_are_corrupt(zarr_stores):
    zarr_stores["/qa/dir/corrupt.zarr"] = ValueError("not a Zarr store")

    with pytest.raises(
        RunMetadataError, match="Gain fits /qa/dir/corrupt.zarr cannot be read"
    ):
        read_gain_fits(["/qa/dir/corrupt.zarr"])


def test_should_raise_if_gain_fits_have_no_gains(gain_fits):
    path = "/qa/dir/fits_only.zarr"
    xr.Dataset({"amp_fit": gain_fits["amp_fit"]}).assign_attrs(ATTRS).to_zarr(
        path
    )

    with pytest.raises(
        RunMetadataError, match="CALPARAM_GAIN.*CALPARAM_WEIGHT"
    ):
        read_gain_fits([path])


def test_should_raise_if_gain_fits_have_no_fit_config(gain_fits, gaintable):
    path = "/qa/dir/no_attrs.zarr"
    export_gain_fits_to_zarr(
        {"amp_fit": gain_fits["amp_fit"]}, gaintable, path
    )

    with pytest.raises(RunMetadataError, match="soltype.*normalize_gains"):
        read_gain_fits([path])


def test_should_raise_if_gain_fits_have_different_stations(
    gain_fits, gaintable, gain_fits_paths
):
    other_stations = ["station_a", "station_c"]
    other_path = "/qa/dir/other.zarr"
    export_gain_fits_to_zarr(
        {
            name: fit.assign_coords(antenna_name=other_stations)
            for name, fit in gain_fits.items()
        },
        gaintable.assign_coords(antenna_name=other_stations),
        other_path,
        attrs=ATTRS,
    )

    with pytest.raises(RunMetadataError, match="do not have the same"):
        read_gain_fits([gain_fits_paths["ms_a"], other_path])
