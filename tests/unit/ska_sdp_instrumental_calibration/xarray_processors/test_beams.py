import numpy as np
from mock import MagicMock, call, patch

from ska_sdp_instrumental_calibration.xarray_processors.beams import (
    _prediction_central_beams_ufunc,
    prediction_central_beams,
    with_chunks,
)


def _object_scalar(obj):
    wrapped = np.empty((), dtype=object)
    wrapped[()] = obj
    return wrapped


def test_should_predict_central_beams_for_numpy():
    beams_mock = MagicMock(name="beams")
    array_response_mock = MagicMock(name="array_response")

    beams_mock.array_response.return_value = array_response_mock
    beams_mock.get_beams_low.return_value = beams_mock
    transposed_mock = array_response_mock.transpose.return_value
    transposed_mock.shape = (3, 5, 2, 2)

    expected = _prediction_central_beams_ufunc(
        "frequency", _object_scalar(beams_mock), 0.23
    )

    beams_mock.get_beams_low.assert_called_once_with("frequency", 0.23)
    beams_mock.array_response.assert_called_once_with(
        direction=beams_mock.beam_direction
    )

    array_response_mock.transpose.assert_called_once_with(1, 0, 2, 3)
    transposed_mock.reshape.assert_called_once_with(3, 5, -1)
    reshaped_mock = transposed_mock.reshape.return_value
    reshaped_mock.astype.assert_called_once_with(np.complex128, copy=False)

    assert expected == reshaped_mock.astype.return_value


@patch(
    "ska_sdp_instrumental_calibration.xarray_processors"
    ".beams.as_dask_scalar",
    side_effect=lambda obj, name=None: ("wrapped", obj),
)
@patch("ska_sdp_instrumental_calibration.xarray_processors.beams.xr.concat")
@patch(
    "ska_sdp_instrumental_calibration.xarray_processors"
    ".beams.xr.apply_ufunc"
)
@patch(
    "ska_sdp_instrumental_calibration.xarray_processors" ".beams.xr.DataArray"
)
def test_should_predict_central_beams(
    data_array_mock, apply_ufunc_mock, concat_mock, as_dask_scalar_mock
):
    gaintable_mock = MagicMock(name="gaintable")
    gaintable_mock.time.data = [1, 2]
    beams_factory = MagicMock(name="beams_factory")
    frequency_mock = MagicMock(name="frequency")
    frequency_mock.pipe.return_value = frequency_mock

    transpose_mock = MagicMock(
        name="Transpose", side_effect=["TRANSPOSE_1", "TRANSPOSE_2"]
    )

    apply_ufunc_mock.return_value.transpose = transpose_mock
    response_mock = MagicMock(name="concatenated_response")
    concat_mock.return_value = response_mock
    response_mock.assign_coords.return_value = response_mock
    response_mock.assign_attrs.return_value = response_mock

    data_array_mock.return_value = frequency_mock

    expected = prediction_central_beams(gaintable_mock, beams_factory)

    data_array_mock.assert_called_once_with(
        gaintable_mock.frequency, name="frequency_xdr"
    )
    as_dask_scalar_mock.assert_called_once_with(
        beams_factory, name="beams_factory"
    )
    frequency_mock.pipe.assert_called_once_with(
        with_chunks, gaintable_mock.chunksizes
    )

    apply_ufunc_mock.assert_has_calls(
        [
            call(
                _prediction_central_beams_ufunc,
                frequency_mock,
                ("wrapped", beams_factory),
                input_core_dims=[[], []],
                output_core_dims=[("antenna_name", "polarization")],
                dask="parallelized",
                output_dtypes=[np.complex128],
                join="outer",
                dataset_join="outer",
                dask_gufunc_kwargs={
                    "output_sizes": {
                        "antenna_name": gaintable_mock.antenna_name.size,
                        "polarization": gaintable_mock.polarization.size,
                    }
                },
                kwargs={
                    "soln_time": 1,
                    "dtype": np.complex128,
                },
            ),
            call(
                _prediction_central_beams_ufunc,
                frequency_mock,
                ("wrapped", beams_factory),
                input_core_dims=[[], []],
                output_core_dims=[("antenna_name", "polarization")],
                dask="parallelized",
                output_dtypes=[np.complex128],
                join="outer",
                dataset_join="outer",
                dask_gufunc_kwargs={
                    "output_sizes": {
                        "antenna_name": gaintable_mock.antenna_name.size,
                        "polarization": gaintable_mock.polarization.size,
                    }
                },
                kwargs={
                    "soln_time": 2,
                    "dtype": np.complex128,
                },
            ),
        ]
    )

    concat_mock.assert_called_once_with(
        ["TRANSPOSE_1", "TRANSPOSE_2"], dim="time"
    )

    transpose_mock.assert_has_calls(
        [
            call("antenna_name", "frequency", "polarization"),
            call("antenna_name", "frequency", "polarization"),
        ]
    )

    response_mock.assign_attrs.assert_called_once_with(
        gaintable_mock.CALPARAM_GAIN.attrs
    )
    response_mock.assign_coords.assert_called_once_with(
        gaintable_mock.CALPARAM_GAIN.coords
    )
    gaintable_mock.assign.assert_called_once_with(
        {"CALPARAM_GAIN": response_mock}
    )
    assert expected == gaintable_mock.assign.return_value
