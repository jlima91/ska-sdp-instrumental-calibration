import pytest
from mock import Mock, call, patch

from ska_sdp_instrumental_calibration.instrumental_calibration import (  # noqa: E501
    experimental,
    qa_metric,
)
from ska_sdp_instrumental_calibration.stages import (
    bandpass_calibration_stage,
    export_gaintable_stage,
    generate_channel_rm_stage,
    load_data_stage,
    predict_vis_stage,
)


@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "ska_sdp_instrumental_calibration"
)
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.read_yml")
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.write_yml")
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration.tempfile."
    "mkstemp"
)
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.Stages")
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration.copy.deepcopy"
)
def test_should_run_pipeline_with_custom_order_of_stages(
    deepcopy_mock,
    stages_mock,
    tempfile_mock,
    write_yml_mock,
    read_yml_mock,
    inst_pipeline_mock,
):

    cli_args = dict(config_path="path/to/config")

    mock_bandpass_1 = Mock(name="bandpass_mock_stage_1")
    mock_bandpass_2 = Mock(name="bandpass_mock_stage_2")
    mock_export_gaintable_1 = Mock(name="export_gaintable_mock_stage_1")
    mock_generate_rm_1 = Mock(name="mock_generate_rm_1")
    tempfile_mock.return_value = (1, "tmp/tempfile.yml")
    deepcopy_mock.side_effect = [
        mock_bandpass_1,
        mock_generate_rm_1,
        mock_bandpass_2,
        mock_export_gaintable_1,
    ]

    inst_pipeline_mock._stages = [
        load_data_stage.__stage__,
        predict_vis_stage.__stage__,
        bandpass_calibration_stage.__stage__,
        generate_channel_rm_stage.__stage__,
        export_gaintable_stage.__stage__,
    ]

    read_yml_mock.return_value = {
        "global_parameters": {
            "experimental": {
                "pipeline": [
                    {"load_data": {}},
                    {"generate_channel_rm": {}},
                    {"bandpass_calibration": {}},
                    {"bandpass_calibration": {}},
                    {"export_gain_table": {}},
                    {"generate_channel_rm": {}},
                    {"bandpass_calibration": {}},
                    {"export_gain_table": {}},
                ]
            }
        }
    }
    stages_mock.return_value = stages_mock

    experimental(**cli_args)

    deepcopy_mock.assert_has_calls(
        [
            call(bandpass_calibration_stage.__stage__),
            call(generate_channel_rm_stage.__stage__),
            call(bandpass_calibration_stage.__stage__),
            call(export_gaintable_stage.__stage__),
        ]
    )
    stages_mock.assert_called_once_with(
        load_data_stage.__stage__,
        generate_channel_rm_stage.__stage__,
        bandpass_calibration_stage.__stage__,
        mock_bandpass_1,
        export_gaintable_stage.__stage__,
        mock_generate_rm_1,
        mock_bandpass_2,
        mock_export_gaintable_1,
    )
    assert mock_bandpass_1.name == "bandpass_calibration_1"
    assert mock_bandpass_2.name == "bandpass_calibration_2"
    assert mock_generate_rm_1.name == "generate_channel_rm_1"
    assert mock_export_gaintable_1.name == "export_gain_table_1"
    inst_pipeline_mock.run.assert_called_once_with(
        config_path="tmp/tempfile.yml"
    )


@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "ska_sdp_instrumental_calibration"
)
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.read_yml")
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.write_yml")
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration.tempfile."
    "mkstemp"
)
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.Stages")
def test_should_use_initial_config_provided(
    stages_mock,
    tempfile_mock,
    write_yml_mock,
    read_yml_mock,
    inst_pipeline_mock,
):

    tempfile_mock.return_value = (1, "tmp/tempfile.yml")

    inst_pipeline_mock._stages = [
        load_data_stage.__stage__,
        predict_vis_stage.__stage__,
        bandpass_calibration_stage.__stage__,
        generate_channel_rm_stage.__stage__,
        export_gaintable_stage.__stage__,
    ]

    read_yml_mock.return_value = {
        "global_parameters": {
            "experimental": {
                "pipeline": [
                    {
                        "bandpass_calibration": {
                            "config_value": "updated_config"
                        }
                    },
                    {"bandpass_calibration": {}},
                ]
            }
        },
        "parameters": {
            "bandpass_calibration": {"config_value": "initial_config"}
        },
        "pipeline": {"export_gain_table": False},
    }
    stages_mock.return_value = stages_mock

    experimental(config_path="path/to/config")
    read_yml_mock.assert_called_once_with("path/to/config")
    inst_pipeline_mock.run.assert_called_once_with(
        config_path="tmp/tempfile.yml"
    )
    tempfile_mock.assert_called_once_with(text=True, suffix=".yml")
    write_yml_mock.assert_called_once_with(
        "tmp/tempfile.yml",
        {
            "global_parameters": {
                "experimental": {
                    "pipeline": [
                        {
                            "bandpass_calibration": {
                                "config_value": "updated_config"
                            }
                        },
                        {"bandpass_calibration": {}},
                    ]
                }
            },
            "parameters": {
                "bandpass_calibration": {"config_value": "updated_config"},
                "bandpass_calibration_1": {"config_value": "initial_config"},
            },
            "pipeline": {
                "bandpass_calibration": True,
                "bandpass_calibration_1": True,
            },
        },
    )


@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "ska_sdp_instrumental_calibration"
)
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.logger")
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.read_yml")
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.Stages")
def test_should_warn_user_if_no_stage_section_is_provided_in_experimental(
    stages_mock, read_yml_mock, logger_mock, inst_pipeline_mock
):

    stages_mock.return_value = stages_mock

    read_yml_mock.return_value = {
        "global_parameters": {"experimental": {"pipeline": []}}
    }

    experimental(config_path="/some/path")

    logger_mock.warning.assert_has_calls(
        [call("No stage reordering provided. Using the default stage order")]
    )

    inst_pipeline_mock.run.assert_called_once_with(config_path="/some/path")


@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "ska_sdp_instrumental_calibration"
)
@patch("ska_sdp_instrumental_calibration.instrumental_calibration.logger")
def test_should_warn_user_if_no_config_is_provided_in_experimental(
    logger_mock, inst_pipeline_mock
):

    experimental(config_path=None)

    logger_mock.warning.assert_has_calls(
        [call("No Config provided. Using the default stage order")]
    )

    inst_pipeline_mock.run.assert_called_once_with(config_path=None)


@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration." "get_qa_dir"
)
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "generate_qa_metric"
)
def test_should_generate_qa_metric_from_sub_command(
    generate_qa_metric_mock, get_qa_dir_mock, tmp_path
):
    get_qa_dir_mock.return_value = str(tmp_path)

    qa_metric(
        sdm_path="sdm_path",
        output_path="output_path",
        phase_fit_threshold=0.8,
        gain_fit_threshold=0.7,
    )
    get_qa_dir_mock.assert_called_once_with("output_path", "sdm_path")

    # Reports go to a folder of their own in the QA directory
    assert (tmp_path / "qa-reports").is_dir()
    generate_qa_metric_mock.assert_called_once_with(
        str(tmp_path),
        tmp_path / "qa-reports",
        phase_fit_threshold=0.8,
        gain_fit_threshold=0.7,
        fail_on_error=False,
    )


@patch("ska_sdp_instrumental_calibration.instrumental_calibration.logger")
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration." "get_qa_dir"
)
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "generate_qa_metric"
)
def test_should_log_error_and_skip_qa_metric_if_qa_dir_is_not_found(
    generate_qa_metric_mock, get_qa_dir_mock, logger_mock
):
    error = FileNotFoundError("QA directory not found")
    get_qa_dir_mock.side_effect = error

    # qa_metric handles the error itself instead of raising it
    qa_metric(
        sdm_path="sdm_path",
        output_path="output_path",
        phase_fit_threshold=0.75,
        gain_fit_threshold=0.75,
    )

    logger_mock.error.assert_called_once_with("%s", error)
    generate_qa_metric_mock.assert_not_called()


@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration." "get_qa_dir"
)
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "generate_qa_metric"
)
def test_should_pass_fail_on_error_to_qa_metric(
    generate_qa_metric_mock, get_qa_dir_mock, tmp_path
):
    get_qa_dir_mock.return_value = str(tmp_path)

    qa_metric(
        sdm_path="sdm_path",
        output_path="output_path",
        phase_fit_threshold=0.8,
        gain_fit_threshold=0.7,
        fail_on_error=True,
    )

    assert generate_qa_metric_mock.call_args.kwargs["fail_on_error"] is True


@patch("ska_sdp_instrumental_calibration.instrumental_calibration.logger")
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration." "get_qa_dir"
)
@patch(
    "ska_sdp_instrumental_calibration.instrumental_calibration."
    "generate_qa_metric"
)
def test_should_raise_if_qa_dir_is_not_found_and_fail_on_error(
    generate_qa_metric_mock, get_qa_dir_mock, logger_mock
):
    error = FileNotFoundError("QA directory not found")
    get_qa_dir_mock.side_effect = error

    with pytest.raises(FileNotFoundError, match="QA directory not found"):
        qa_metric(
            sdm_path="sdm_path",
            output_path="output_path",
            phase_fit_threshold=0.75,
            gain_fit_threshold=0.75,
            fail_on_error=True,
        )

    logger_mock.error.assert_called_once_with("%s", error)
    generate_qa_metric_mock.assert_not_called()
