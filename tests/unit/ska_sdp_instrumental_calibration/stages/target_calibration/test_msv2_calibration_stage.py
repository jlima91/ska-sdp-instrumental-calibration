"""Tests of the frozen Visibility implementation used by target calibration."""

import numpy as np
import pytest
from mock import Mock, call, patch

from ska_sdp_instrumental_calibration.scheduler import UpstreamOutput
from ska_sdp_instrumental_calibration.stages.target_calibration import (
    msv2_calibration,
    predict_vis_stage,
)

predict_visibilities = msv2_calibration.predict_visibilities


def test_should_have_the_expected_default_configuration():
    expected_config = {
        "predict_vis": {
            "use_everybeam": True,
            "normalise_at_beam_centre": True,
            "eb_ms": None,
            "element_response_model": "oskar_dipole_cos",
            "gleamfile": None,
            "lsm_csv_path": None,
            "fov": 5.0,
            "flux_limit": 1.0,
            "alpha0": -0.78,
            "export_sky_model": True,
        }
    }

    assert predict_vis_stage.__stage__.config == expected_config


@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.Telescope"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.BeamsFactory"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.GlobalSkyModel"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.predict_vis"
)
def test_should_predict_visibilities(
    predict_vis_mock, global_sky_model_mock, beams_factory_mock, telescope_mock
):

    upstream_output = _get_prepopulated_upstream_output()
    input = ["path/to/input/ms"]
    predict_vis_mock.return_value = [1, 2, 3]

    params = {
        "use_everybeam": True,
        "normalise_at_beam_centre": False,
        "eb_ms": None,
        "gleamfile": "/path/to/gleam.dat",
        "lsm_csv_path": None,
        "element_response_model": "dipole_model",
        "fov": 10.0,
        "flux_limit": 1.0,
        "alpha0": -0.78,
        "export_sky_model": False,
    }

    result = predict_visibilities(
        upstream_output, input_ms=input, _qa_dir_="./output_dir", **params
    )

    global_sky_model_mock.assert_called_once_with(
        upstream_output.vis.phasecentre,
        10.0,
        1.0,
        -0.78,
        "/path/to/gleam.dat",
        None,
    )
    predict_vis_mock.assert_called_once_with(
        upstream_output.vis,
        global_sky_model_mock.return_value,
        upstream_output.gaintable.time.data,
        upstream_output.gaintable.soln_interval_slices,
        beams_factory_mock.return_value,
    )
    telescope_mock.assert_called_once_with(
        input[0],
        "dipole_model",
    )
    beams_factory_mock.assert_called_once_with(
        array_location=upstream_output.vis.configuration.location,
        direction=upstream_output.vis.phasecentre,
        telescope=telescope_mock.return_value,
    )

    assert result.modelvis == [1, 2, 3]


@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.Telescope"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.BeamsFactory"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.GlobalSkyModel"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.predict_vis"
)
def test_should_update_call_count(
    predict_vis_mock, global_sky_model_mock, beams_factory_mock, telescope_mock
):

    upstream_output = _get_prepopulated_upstream_output()
    input = "path/to/input/ms"
    predict_vis_mock.return_value = [1, 2, 3]

    params = {
        "use_everybeam": True,
        "normalise_at_beam_centre": False,
        "eb_ms": "test.ms",
        "gleamfile": None,
        "lsm_csv_path": "/path/to/lsm.csv",
        "element_response_model": "dipole_model",
        "fov": 10.0,
        "flux_limit": 1.0,
        "alpha0": -0.78,
        "export_sky_model": False,
        "_qa_dir_": "./output_dir",
    }

    upstream_output = predict_visibilities(
        upstream_output, input_ms=input, **params
    )

    upstream_output = predict_visibilities(
        upstream_output, input_ms=input, **params
    )

    assert upstream_output.get_call_count("predict_vis") == 2


@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.Telescope"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.BeamsFactory"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.GlobalSkyModel"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.prediction_central_beams"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.apply_gaintable_to_dataset"
)
def test_should_normalise_at_beam_centre(
    apply_gaintable_mock,
    prediction_beams_mock,
    predict_vis_mock,
    global_sky_model_mock,
    beams_factory_mock,
    telescope_mock,
):
    upstream_output = _get_prepopulated_upstream_output()
    vis = Mock(name="Visibilities")
    upstream_output["vis"] = vis
    input = "path/to/input/ms"

    model_vis = Mock(name="Model Visibilities")
    predict_vis_mock.return_value = model_vis
    mock_beams = Mock(name="Beams")
    mock_beams.persist.return_value = mock_beams
    prediction_beams_mock.return_value = mock_beams

    normalised_vis = Mock(name="Normalised Visibilities")
    normalised_modelvis = Mock(name="Normalised Model Visibilities")
    apply_gaintable_mock.side_effect = [normalised_vis, normalised_modelvis]

    params = {
        "use_everybeam": True,
        "normalise_at_beam_centre": True,
        "eb_ms": None,
        "gleamfile": "/path/to/gleam.dat",
        "lsm_csv_path": None,
        "element_response_model": "dipole_model",
        "fov": 10.0,
        "flux_limit": 1.0,
        "alpha0": -0.78,
        "export_sky_model": False,
        "_qa_dir_": "./output_dir",
    }

    result = predict_visibilities(
        upstream_output,
        input_ms=input,
        **params,
    )

    # Double precision, as before the migration
    prediction_beams_mock.assert_called_once_with(
        upstream_output.gaintable,
        beams_factory_mock.return_value,
        dtype=np.complex128,
    )

    apply_gaintable_mock.assert_has_calls(
        [
            call(vis, mock_beams, inverse=True),
            call(model_vis, mock_beams, inverse=True),
        ]
    )

    assert result.central_beams == mock_beams
    assert result.beams_factory == beams_factory_mock.return_value
    # The un-normalised data is kept, for the stages which solve on it
    assert result.vis == vis
    assert result.modelvis == model_vis
    assert result["beam_normalised_vis"] == normalised_vis
    assert result["beam_normalised_modelvis"] == normalised_modelvis


@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.Telescope"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.BeamsFactory"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.GlobalSkyModel"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.prediction_central_beams"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.apply_gaintable_to_dataset"
)
@pytest.mark.parametrize("normalise_at_beam_centre", ["vis", "modelvis"])
def test_should_normalise_only_selected_vis_at_beam_centre(
    apply_gaintable_mock,
    prediction_beams_mock,
    predict_vis_mock,
    global_sky_model_mock,
    beams_factory_mock,
    telescope_mock,
    normalise_at_beam_centre,
):
    upstream_output = _get_prepopulated_upstream_output()
    vis = Mock(name="Visibilities")
    upstream_output["vis"] = vis
    input = "path/to/input/ms"

    model_vis = Mock(name="Model Visibilities")
    predict_vis_mock.return_value = model_vis
    mock_beams = Mock(name="Beams")
    mock_beams.persist.return_value = mock_beams
    prediction_beams_mock.return_value = mock_beams

    normalised = Mock(name="Normalised")
    apply_gaintable_mock.return_value = normalised

    params = {
        "use_everybeam": True,
        "normalise_at_beam_centre": normalise_at_beam_centre,
        "eb_ms": None,
        "gleamfile": "/path/to/gleam.dat",
        "lsm_csv_path": None,
        "element_response_model": "dipole_model",
        "fov": 10.0,
        "flux_limit": 1.0,
        "alpha0": -0.78,
        "export_sky_model": False,
        "_qa_dir_": "./output_dir",
    }

    result = predict_visibilities(
        upstream_output,
        input_ms=input,
        **params,
    )

    selected = {"vis": vis, "modelvis": model_vis}[normalise_at_beam_centre]
    apply_gaintable_mock.assert_called_once_with(
        selected, mock_beams, inverse=True
    )
    assert result.vis == vis
    assert result.modelvis == model_vis
    assert {
        name: result[f"beam_normalised_{name}"] for name in ("vis", "modelvis")
    } == {"vis": None, "modelvis": None} | {
        normalise_at_beam_centre: normalised
    }


@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.GlobalSkyModel"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.predict_vis"
)
def test_should_perform_only_model_prediction_when_use_everybeam_is_false(
    predict_vis_mock,
    global_sky_model_mock,
):

    upstream_output = _get_prepopulated_upstream_output()
    input = "path/to/input/ms"
    predict_vis_mock.return_value = [1, 2, 3]

    params = {
        "use_everybeam": False,
        "normalise_at_beam_centre": False,
        "eb_ms": None,
        "gleamfile": "/path/to/gleam.dat",
        "lsm_csv_path": None,
        "element_response_model": "dipole_model",
        "fov": 10.0,
        "flux_limit": 1.0,
        "alpha0": -0.78,
        "export_sky_model": False,
        "_qa_dir_": "./output_dir",
    }

    result = predict_visibilities(upstream_output, input_ms=input, **params)
    global_sky_model_mock.assert_called_once_with(
        upstream_output.vis.phasecentre,
        10.0,
        1.0,
        -0.78,
        "/path/to/gleam.dat",
        None,
    )
    predict_vis_mock.assert_called_once_with(
        upstream_output.vis,
        global_sky_model_mock.return_value,
        upstream_output.gaintable.time.data,
        upstream_output.gaintable.soln_interval_slices,
        None,
    )

    assert result.modelvis == [1, 2, 3]


@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.GlobalSkyModel"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.predict_vis"
)
def test_should_export_sky_model_used_for_prediction_to_csv_file(
    predict_vis_mock,
    global_sky_model_mock,
):

    global_sky_model_mock.return_value = global_sky_model_mock
    upstream_output = UpstreamOutput()
    upstream_output["vis"] = Mock(name="Visibilities")
    upstream_output["gaintable"] = Mock(name="Gaintable")
    upstream_output["field_id"] = "field_a"

    input = "path/to/input/ms"
    predict_vis_mock.return_value = [1, 2, 3]

    params = {
        "use_everybeam": False,
        "normalise_at_beam_centre": False,
        "eb_ms": None,
        "gleamfile": "/path/to/gleam.dat",
        "lsm_csv_path": None,
        "element_response_model": "dipole_model",
        "fov": 10.0,
        "flux_limit": 1.0,
        "alpha0": -0.78,
        "export_sky_model": True,
    }

    predict_visibilities(
        upstream_output, **params, _qa_dir_="./output_dir", input_ms=input
    )

    global_sky_model_mock.export_sky_model_csv.assert_called_once_with(
        "./output_dir/sky/sky_model.csv"
    )

    global_sky_model_mock.reset_mock()
    upstream_output = _get_prepopulated_upstream_output()
    predict_visibilities(
        upstream_output, **params, _qa_dir_="./output_dir", input_ms=input
    )

    global_sky_model_mock.export_sky_model_csv.assert_called_once_with(
        "./output_dir/sky/ms_prefix/sky_model.csv"
    )


@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.Telescope"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.BeamsFactory"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.GlobalSkyModel"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.prediction_central_beams"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.apply_gaintable_to_dataset"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.target_calibration"
    ".msv2_calibration.ScienceDataModel"
)
def test_should_use_sdm_lsm_csv_file_when_sdm_path_is_provided(
    sdm_mock,
    apply_gaintable_mock,
    prediction_beams_mock,
    predict_vis_mock,
    global_sky_model_mock,
    beams_factory_mock,
    telescope_mock,
):

    global_sky_model_mock.return_value = global_sky_model_mock
    sdm_mock.return_value = sdm_mock
    sdm_mock.get_sky_model_path.return_value = (
        "/path/to/sdm/skymodel/field_a/sky_model1.csv"
    )

    upstream_output = _get_prepopulated_upstream_output()
    input_ms = "path/to/input/ms"
    predict_vis_mock.return_value = [1, 2, 3]

    params = {
        "use_everybeam": True,
        "normalise_at_beam_centre": False,
        "eb_ms": None,
        "lsm_csv_path": "/path/to/lsm.csv",
        "element_response_model": "dipole_model",
        "fov": 10.0,
        "flux_limit": 1.0,
        "alpha0": -0.78,
        "export_sky_model": True,
        "sdm_path": "path/to/sdm",
    }

    predict_visibilities(
        upstream_output,
        **params,
        _qa_dir_="./output_dir",
        input_ms=input_ms,
    )
    global_sky_model_mock.assert_called_once_with(
        upstream_output.vis.phasecentre,
        10.0,
        1.0,
        -0.78,
        None,
        "/path/to/sdm/skymodel/field_a/sky_model1.csv",
    )
    sdm_mock.assert_called_once_with(
        "path/to/sdm",
    )

    sdm_mock.get_sky_model_path.assert_called_once_with("field_a")


def _get_prepopulated_upstream_output():
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="Visibilities")
    upstream_output["gaintable"] = Mock(name="Gaintable")
    upstream_output["field_id"] = "field_a"
    return upstream_output
