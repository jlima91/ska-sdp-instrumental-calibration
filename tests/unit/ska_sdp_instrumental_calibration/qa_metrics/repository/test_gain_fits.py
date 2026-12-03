import dask.array as da
import numpy as np
import pytest
import xarray as xr

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.gain_fits import (
    export_gain_fits_to_zarr,
    get_gain_fits_paths,
    read_gain_fits,
)

DIMS = ["time", "antenna_name", "frequency", "polarization"]
ATTRS = {"soltype": "amp-phase", "normalize_gains": 1}


def _coords(time=0.0, station_names=("station_a", "station_b")):
    return {
        "time": [time],
        "antenna_name": list(station_names),
        "frequency": np.linspace(1e8, 2e8, 4),
        "polarization": ["XX", "XY", "YX", "YY"],
    }


def _shape(coords):
    return tuple(len(coords[dim]) for dim in DIMS)


def _make_fit(seed, coords):
    rng = np.random.default_rng(seed)
    return xr.DataArray(
        da.from_array(rng.random(_shape(coords)), chunks=1),
        dims=DIMS,
        coords=coords,
    )


def _make_gaintable(coords):
    shape = _shape(coords)
    weight = np.ones(shape)
    weight[0, 0, 0, :] = 0
    return xr.Dataset(
        {
            "CALPARAM_GAIN": (DIMS, np.full(shape, 2 + 1j)),
            "CALPARAM_WEIGHT": (DIMS, weight),
        },
        coords=coords,
    )


def _export(path, time=0.0, station_names=("station_a", "station_b")):
    coords = _coords(time, station_names)
    export_gain_fits_to_zarr(
        {"amp_fit": _make_fit(0, coords), "phase_fit": _make_fit(1, coords)},
        _make_gaintable(coords),
        str(path),
        attrs=ATTRS,
    )
    return str(path)


def test_should_write_fits_gains_and_attrs_to_zarr(tmp_path):
    coords = _coords()
    fits = {"amp_fit": _make_fit(0, coords), "phase_fit": _make_fit(1, coords)}
    gaintable = _make_gaintable(coords)
    filename = str(tmp_path / "gain_flag.fits.zarr")

    export_gain_fits_to_zarr(fits, gaintable, filename, attrs=ATTRS)

    actual = xr.open_zarr(filename).compute()

    assert set(actual.data_vars) == {
        "amp_fit",
        "phase_fit",
        "CALPARAM_GAIN",
        "CALPARAM_WEIGHT",
    }
    assert actual.attrs == ATTRS
    for name, fit in fits.items():
        xr.testing.assert_allclose(actual[name], fit.compute())
    xr.testing.assert_equal(actual.CALPARAM_GAIN, gaintable.CALPARAM_GAIN)
    xr.testing.assert_equal(actual.CALPARAM_WEIGHT, gaintable.CALPARAM_WEIGHT)


def test_should_overwrite_existing_store(tmp_path):
    coords = _coords()
    gaintable = _make_gaintable(coords)
    filename = str(tmp_path / "gain_flag.fits.zarr")

    export_gain_fits_to_zarr(
        {"amp_fit": _make_fit(0, coords)}, gaintable, filename
    )
    export_gain_fits_to_zarr(
        {"phase_fit": _make_fit(1, coords)}, gaintable, filename
    )

    actual = xr.open_zarr(filename)

    assert set(actual.data_vars) == {
        "phase_fit",
        "CALPARAM_GAIN",
        "CALPARAM_WEIGHT",
    }
    assert actual.attrs == {}


def test_should_get_gain_fits_of_each_ms():
    field_metadata = FieldMetadata(
        "field_a",
        "/qa/dir",
        sections={
            "flagging": {
                "gain_fits": {"ms_a": "/qa/a.zarr", "ms_b": "/qa/b.zarr"}
            }
        },
    )

    assert get_gain_fits_paths(field_metadata) == [
        "/qa/a.zarr",
        "/qa/b.zarr",
    ]


@pytest.mark.parametrize(
    "sections", [{}, {"flagging": {}}, {"flagging": {"gain_fits": {}}}]
)
def test_should_raise_if_no_gain_fits_are_recorded(sections):
    field_metadata = FieldMetadata("field_a", "/qa/dir", sections=sections)

    with pytest.raises(RunMetadataError, match="No gain fits recorded"):
        get_gain_fits_paths(field_metadata)


def test_should_read_gain_fits_as_exported(tmp_path):
    path = _export(tmp_path / "a.zarr")

    actual = read_gain_fits([path])

    xr.testing.assert_equal(actual, xr.open_zarr(path).compute())
    assert actual.attrs == ATTRS


def test_should_join_gain_fits_of_all_ms_along_time(tmp_path):
    paths = [
        _export(tmp_path / "b.zarr", time=20.0),
        _export(tmp_path / "a.zarr", time=10.0),
    ]

    actual = read_gain_fits(paths)

    assert actual.time.values.tolist() == [10.0, 20.0]
    assert actual.attrs == ATTRS


def test_should_raise_if_no_gain_fits_are_given():
    with pytest.raises(RunMetadataError, match="No gain fits recorded"):
        read_gain_fits([])


def test_should_raise_if_gain_fits_were_not_produced(tmp_path):
    missing = str(tmp_path / "missing.zarr")

    with pytest.raises(RunMetadataError, match="were not produced"):
        read_gain_fits([missing])


def test_should_raise_if_gain_fits_are_corrupt(tmp_path):
    corrupt = tmp_path / "corrupt.zarr"
    corrupt.write_text("not a Zarr store")

    with pytest.raises(RunMetadataError, match=str(corrupt)):
        read_gain_fits([str(corrupt)])


def test_should_raise_if_gain_fits_have_no_gains(tmp_path):
    coords = _coords()
    path = str(tmp_path / "fits_only.zarr")
    xr.Dataset({"amp_fit": _make_fit(0, coords)}).assign_attrs(ATTRS).to_zarr(
        path
    )

    with pytest.raises(
        RunMetadataError, match="CALPARAM_GAIN.*CALPARAM_WEIGHT"
    ):
        read_gain_fits([path])


def test_should_raise_if_gain_fits_have_no_fit_config(tmp_path):
    coords = _coords()
    path = str(tmp_path / "no_attrs.zarr")
    export_gain_fits_to_zarr(
        {"amp_fit": _make_fit(0, coords)}, _make_gaintable(coords), path
    )

    with pytest.raises(RunMetadataError, match="soltype.*normalize_gains"):
        read_gain_fits([path])


def test_should_raise_if_gain_fits_have_different_stations(tmp_path):
    paths = [
        _export(tmp_path / "a.zarr", time=10.0),
        _export(
            tmp_path / "b.zarr",
            time=20.0,
            station_names=("station_a", "station_c"),
        ),
    ]

    with pytest.raises(RunMetadataError, match="do not have the same"):
        read_gain_fits(paths)
