import numpy as np
import pytest
import xarray as xr
from mock import MagicMock, Mock, call, patch

from ska_sdp_instrumental_calibration.scheduler import UpstreamOutput
from ska_sdp_instrumental_calibration.stages.channel_rotation_measures import (
    PlotRMConfig,
    RunSolverConfig,
    generate_channel_rm_stage,
)


@pytest.fixture
def run_solver_config():
    return RunSolverConfig(
        solver="jones_substitution",
        niter=1,
        refant=2,
        phase_only=False,
        tol=1e-6,
        crosspol=False,
    )


@pytest.fixture(autouse=True)
def carry_over_flags_mock():
    # The stage's gaintables are mocks here, so pass the solution through.
    # carry_over_flags itself is tested in test_gaintable.py.
    with patch(
        "ska_sdp_instrumental_calibration.stages."
        "channel_rotation_measures.carry_over_flags",
        side_effect=lambda gaintable, reference: gaintable,
    ) as mock:
        yield mock


@pytest.fixture
def plot_rm_config():
    return PlotRMConfig(
        plot_rm=False,
        station=1,
    )


def test_should_have_the_expected_default_configuration():
    expected_config = {
        "generate_channel_rm": {
            "oversample": 5,
            "peak_threshold": 0.5,
            "refine_fit": True,
            "max_rm": 50.0,
            "visibility_key": "vis",
            "plot_rm_config": {"plot_rm": False, "station": None},
            "plot_table": False,
            "run_solver_config": {
                "solver": "jones_substitution",
                "refant": 0,
                "niter": 50,
                "phase_only": False,
                "tol": 0.001,
                "crosspol": False,
            },
            "external_tec_fits": None,
        },
    }

    assert generate_channel_rm_stage.__stage__.config == expected_config


def test_generate_channel_rm_stage_is_optional():
    assert not generate_channel_rm_stage.__stage__.is_enabled


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".delayed",
    side_effect=lambda x: x,
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.apply_gaintable_to_dataset"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
@pytest.mark.parametrize(
    "central_beams, normalised_modelvis",
    [
        (None, None),
        (None, "absent"),
        (Mock(name="beams"), None),
        (Mock(name="beams"), "absent"),
    ],
)
def test_should_gen_channel_rm_using_predict_model_vis_when_beam_is_none(
    solver_factory_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    apply_gaintable_mock,
    model_rotations_mock,
    run_solver_mock,
    parse_ref_ant_mock,
    delayed_mock,
    central_beams,
    normalised_modelvis,
    run_solver_config,
    plot_rm_config,
    carry_over_flags_mock,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["corrected_vis"] = Mock(name="corrected_vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")

    upstream_output["lsm"] = Mock(name="lsm")

    upstream_output["central_beams"] = central_beams
    if normalised_modelvis != "absent":
        upstream_output["beam_normalised_modelvis"] = normalised_modelvis

    new_model_vis_mock = Mock(name="new model vis")
    initial_table_mock = MagicMock(name="initial gaintable")
    solved_gaintable_mock = Mock(name="run solver gaintable")

    rm_est_mock = Mock(name="rm est")
    rm_est_mock.isel.return_value = rm_est_mock
    rotations_mock = {"rm_est": rm_est_mock}
    model_rotations_mock.return_value = rotations_mock
    parse_ref_ant_mock.side_effect = [3, 3]

    upstream_output["gaintable"] = initial_table_mock
    reset_gaintable_mock.return_value = initial_table_mock
    predict_vis_mock.return_value = new_model_vis_mock
    solver_factory_mock.get_solver.return_value = "jones_substitution"
    run_solver_mock.return_value = solved_gaintable_mock

    result = generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="corrected_vis",
        plot_rm_config=plot_rm_config,
        plot_table=False,
        export_qa_data=False,
        run_solver_config=run_solver_config,
        _qa_dir_="/output/path",
    )

    parse_ref_ant_mock.assert_has_calls(
        [
            call(
                2,
                initial_table_mock.antenna_name,
            ),
            call(
                1,
                initial_table_mock.antenna_name,
            ),
        ]
    )

    model_rotations_mock.assert_called_once_with(
        initial_table_mock,
        peak_threshold=0.5,
        refine_fit=False,
        refant=run_solver_config.refant,
        oversample=9,
        max_rm=50.0,
    )

    predict_vis_mock.assert_called_once_with(
        upstream_output["corrected_vis"],
        upstream_output["lsm"],
        initial_table_mock.time.data,
        initial_table_mock.soln_interval_slices,
        upstream_output["beams_factory"],
        station_rm=rm_est_mock.data,
    )

    solver_factory_mock.get_solver.assert_called_once_with(
        solver="jones_substitution",
        niter=1,
        refant=3,
        phase_only=False,
        tol=1e-06,
        crosspol=False,
    )

    run_solver_mock.assert_called_once_with(
        ms_xdt=upstream_output["corrected_vis"],
        modelvis=new_model_vis_mock,
        gaintable=reset_gaintable_mock.return_value,
        solver="jones_substitution",
    )

    # Upstream flags of the input table are restored on the new solution
    carry_over_flags_mock.assert_called_once_with(
        solved_gaintable_mock, initial_table_mock
    )

    apply_gaintable_mock.assert_not_called()
    assert result["modelvis"] == new_model_vis_mock
    assert result["gaintable"] == solved_gaintable_mock
    if normalised_modelvis == "absent":
        assert "beam_normalised_modelvis" not in result
    else:
        assert result["beam_normalised_modelvis"] is None


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".delayed",
    side_effect=lambda x: x,
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.apply_gaintable_to_dataset"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
def test_should_update_beam_normalised_model_vis_when_beam_is_not_none(
    solver_factory_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    apply_gaintable_mock,
    model_rotations_mock,
    run_solver_mock,
    parse_ref_ant_mock,
    delayed_mock,
    run_solver_config,
    plot_rm_config,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["corrected_vis"] = Mock(name="corrected_vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")
    upstream_output["lsm"] = Mock(name="lsm")

    upstream_output["central_beams"] = Mock(name="beams")
    upstream_output["beam_normalised_modelvis"] = Mock(
        name="old beam normalised model vis"
    )

    initial_table_mock = Mock(name="initial gaintable")
    initial_table_mock.gain.shape = (1, 1)
    reset_gaintable_mock.return_value = initial_table_mock
    upstream_output["gaintable"] = initial_table_mock

    new_model_vis_mock = Mock(name="new model vis")
    beam_model_vis = Mock(name="beam applied model vis")

    solver_factory_mock.get_solver.return_value = "jones_substitution"
    predict_vis_mock.return_value = new_model_vis_mock

    rm_est_mock = Mock(name="rm est")
    rm_est_mock.isel.return_value = rm_est_mock
    rotations_mock = {"rm_est": rm_est_mock}
    model_rotations_mock.return_value = rotations_mock
    parse_ref_ant_mock.side_effect = [3, 3]

    apply_gaintable_mock.return_value = beam_model_vis

    solved_gaintable_mock = Mock(name="run solver gaintable")
    run_solver_mock.return_value = solved_gaintable_mock

    result = generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="corrected_vis",
        plot_rm_config=plot_rm_config,
        plot_table=False,
        export_qa_data=False,
        run_solver_config=run_solver_config,
        _qa_dir_="/output/path",
    )

    model_rotations_mock.assert_called_once_with(
        initial_table_mock,
        peak_threshold=0.5,
        refine_fit=False,
        refant=run_solver_config.refant,
        oversample=9,
        max_rm=50.0,
    )

    apply_gaintable_mock.assert_called_once_with(
        new_model_vis_mock, upstream_output["central_beams"], inverse=True
    )

    predict_vis_mock.assert_called_once_with(
        upstream_output["corrected_vis"],
        upstream_output["lsm"],
        initial_table_mock.time.data,
        initial_table_mock.soln_interval_slices,
        upstream_output["beams_factory"],
        station_rm=rm_est_mock.data,
    )

    solver_factory_mock.get_solver.assert_called_once_with(
        solver="jones_substitution",
        niter=1,
        refant=3,
        phase_only=False,
        tol=1e-06,
        crosspol=False,
    )

    run_solver_mock.assert_called_once_with(
        ms_xdt=upstream_output["corrected_vis"],
        modelvis=new_model_vis_mock,
        gaintable=reset_gaintable_mock.return_value,
        solver="jones_substitution",
    )

    assert result["modelvis"] == new_model_vis_mock
    assert result["beam_normalised_modelvis"] == beam_model_vis
    assert result["gaintable"] == solved_gaintable_mock


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".delayed",
    side_effect=lambda x: x,
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".get_plots_path"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".plot_rm_station"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".plot_bandpass_stages"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".PlotGaintableFrequency"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".export_gaintable_to_h5parm"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.apply_gaintable_to_dataset"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.get_plot_params_for_station"
)
def test_should_plot_with_proper_suffix(
    get_plot_params_for_station_mock,
    solver_factory_mock,
    apply_gaintable_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    model_rotations_mock,
    run_solver_mock,
    export_h5parm_mock,
    plot_gaintable_freq_mock,
    plot_bandpass_stages_mock,
    plot_rm_station_mock,
    get_plots_path_mock,
    parse_ref_ant_mock,
    delayed_mock,
    run_solver_config,
    plot_rm_config,
):
    get_plots_path_mock.side_effect = [
        "/output/path/plots/channel_rm",
        "/output/path/plots/channel_rm",
        "/output/path/plots/channel_rm_1",
        "/output/path/plots/channel_rm_1",
    ]

    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["corrected_vis"] = Mock(name="corrected_vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")
    upstream_output["lsm"] = Mock(name="lsm")
    upstream_output["refant"] = 2
    upstream_output["central_beams"] = Mock(name="beams")

    initial_table_mock = Mock(name="initial gaintable")
    initial_table_mock.gain.shape = (1, 1)
    upstream_output["gaintable"] = initial_table_mock

    plot_gaintable_freq_mock.return_value = plot_gaintable_freq_mock
    plot_gaintable_freq_mock.plot.return_value = ["GAIN_PLOT", "LEAKAGE_PLOT"]
    parse_ref_ant_mock.side_effect = [2, 2, 2, 2]

    solver_factory_mock.get_solver.return_value = (
        "test_should_apply_beam_to_model_vis_when_beam_is_not_none"
    )
    rm_est_mock = Mock(name="rm est")
    rm_est_mock.isel.return_value = rm_est_mock
    rotations_mock = {"rm_est": rm_est_mock}
    model_rotations_mock.return_value = rotations_mock
    get_plot_params_for_station_mock.return_value = {"rm_vals": "rm_vals"}

    solved_gaintable_mock = Mock(name="run solver gaintable")
    run_solver_mock.return_value = solved_gaintable_mock

    plot_rm_config.plot_rm = True
    plot_rm_config.station = 2

    generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="corrected_vis",
        plot_rm_config=plot_rm_config,
        plot_table=True,
        run_solver_config=run_solver_config,
        export_qa_data=False,
        _qa_dir_="/output/path",
    )

    upstream_output["gaintable"] = initial_table_mock
    generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="corrected_vis",
        plot_rm_config=plot_rm_config,
        plot_table=True,
        run_solver_config=run_solver_config,
        export_qa_data=False,
        _qa_dir_="/output/path",
    )

    model_rotations_mock.assert_has_calls(
        [
            call(
                initial_table_mock,
                peak_threshold=0.5,
                refine_fit=False,
                refant=2,
                oversample=9,
                max_rm=50.0,
            ),
            call(
                initial_table_mock,
                peak_threshold=0.5,
                refine_fit=False,
                refant=2,
                oversample=9,
                max_rm=50.0,
            ),
        ]
    )

    get_plots_path_mock.assert_has_calls(
        [
            call("/output/path", "ms_prefix/channel_rm"),
            call("/output/path", "ms_prefix/channel_rm"),
            call("/output/path", "ms_prefix/channel_rm_1"),
        ]
    )

    plot_bandpass_stages_mock.assert_has_calls(
        [
            call(
                solved_gaintable_mock,
                initial_table_mock,
                rm_est_mock.data,
                2,
                plot_path_prefix="/output/path/plots/channel_rm",
            ),
            call(
                solved_gaintable_mock,
                initial_table_mock,
                rm_est_mock.data,
                2,
                plot_path_prefix="/output/path/plots/channel_rm_1",
            ),
        ]
    )
    plot_rm_station_mock.assert_has_calls(
        [
            call(
                initial_table_mock,
                rm_vals="rm_vals",
                plot_path_prefix="/output/path/plots/channel_rm",
            ),
            call(
                initial_table_mock,
                rm_vals="rm_vals",
                plot_path_prefix="/output/path/plots/channel_rm_1",
            ),
        ]
    )

    plot_gaintable_freq_mock.assert_has_calls(
        [
            call(
                path_prefix="/output/path/plots/channel_rm",
                refant=2,
            ),
            call.plot(
                solved_gaintable_mock,
                figure_title="Channel Rotation Measure",
                drop_cross_pols=True,
            ),
            call(
                path_prefix="/output/path/plots/channel_rm_1",
                refant=2,
            ),
            call.plot(
                solved_gaintable_mock,
                figure_title="Channel Rotation Measure",
                drop_cross_pols=True,
            ),
        ]
    )


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".delayed",
    side_effect=lambda x: x,
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".get_gaintables_path"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".export_gaintable_to_h5parm"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.apply_gaintable_to_dataset"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
def test_should_export_gaintable_with_proper_suffix(
    solver_factory_mock,
    apply_gaintable_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    model_rotations_mock,
    run_solver_mock,
    export_gaintable_mock,
    get_gaintables_path_mock,
    parse_ref_ant_mock,
    delayed_mock,
    run_solver_config,
    plot_rm_config,
):
    get_gaintables_path_mock.side_effect = [
        "/output/path/gaintables/channel_rm.gaintable.h5parm",
        "/output/path/gaintables/channel_rm_1.gaintable.h5parm",
    ]
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["corrected_vis"] = Mock(name="corrected_vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")
    upstream_output["lsm"] = Mock(name="lsm")

    upstream_output["central_beams"] = Mock(name="beams")

    initial_table_mock = Mock(name="initial gaintable")
    upstream_output["gaintable"] = initial_table_mock

    initial_table_mock = Mock(name="initial gaintable")
    upstream_output["gaintable"] = initial_table_mock

    rm_est_mock = Mock(name="rm est")
    rm_est_mock.isel.return_value = rm_est_mock
    rotations_mock = {"rm_est": rm_est_mock}
    model_rotations_mock.return_value = rotations_mock
    solver_factory_mock.get_solver.return_value = "jones_substitution"
    parse_ref_ant_mock.side_effect = [2, 2, 2, 2]

    solved_gaintable_mock = Mock(name="run solver gaintable")
    run_solver_mock.return_value = solved_gaintable_mock

    generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="corrected_vis",
        plot_rm_config=plot_rm_config,
        plot_table=False,
        run_solver_config=run_solver_config,
        export_qa_data=True,
        _qa_dir_="/output/path",
    )

    upstream_output["gaintable"] = initial_table_mock
    generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="corrected_vis",
        plot_rm_config=plot_rm_config,
        plot_table=False,
        run_solver_config=run_solver_config,
        export_qa_data=True,
        _qa_dir_="/output/path",
    )

    get_gaintables_path_mock.assert_has_calls(
        [
            call("/output/path", "ms_prefix/channel_rm.gaintable.h5parm"),
            call("/output/path", "ms_prefix/channel_rm_1.gaintable.h5parm"),
        ]
    )

    export_gaintable_mock.assert_has_calls(
        [
            call(
                solved_gaintable_mock,
                "/output/path/gaintables/channel_rm.gaintable.h5parm",
            ),
            call(
                solved_gaintable_mock,
                "/output/path/gaintables/channel_rm_1.gaintable.h5parm",
            ),
        ]
    )

    delayed_mock.assert_has_calls(
        [call(export_gaintable_mock), call(export_gaintable_mock)]
    )


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".delayed",
    side_effect=lambda x: x,
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.apply_gaintable_to_dataset"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
def test_should_not_use_corrected_vis_in_run_solver_when_config_is_false(
    solver_factory_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    apply_gaintable_mock,
    model_rotations_mock,
    run_solver_mock,
    parse_ref_ant_mock,
    delayed_mock,
    run_solver_config,
    plot_rm_config,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["corrected_vis"] = Mock(name="corrected_vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")
    upstream_output["lsm"] = Mock(name="lsm")

    upstream_output["central_beams"] = None

    new_model_vis_mock = Mock(name="new model vis")
    initial_table_mock = MagicMock(name="initial gaintable")
    solved_gaintable_mock = Mock(name="run solver gaintable")

    rm_est_mock = Mock(name="rm est")
    rm_est_mock.isel.return_value = rm_est_mock
    rotations_mock = {"rm_est": rm_est_mock}
    model_rotations_mock.return_value = rotations_mock
    parse_ref_ant_mock.side_effect = [2, 2]

    solver_factory_mock.get_solver.return_value = "jones_substitution"
    upstream_output["gaintable"] = initial_table_mock
    predict_vis_mock.return_value = new_model_vis_mock
    run_solver_mock.return_value = solved_gaintable_mock

    result = generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="vis",
        plot_rm_config=plot_rm_config,
        plot_table=False,
        export_qa_data=False,
        run_solver_config=run_solver_config,
        _qa_dir_="/output/path",
    )

    model_rotations_mock.assert_called_once_with(
        initial_table_mock,
        peak_threshold=0.5,
        refine_fit=False,
        refant=run_solver_config.refant,
        oversample=9,
        max_rm=50.0,
    )

    predict_vis_mock.assert_called_once_with(
        upstream_output["vis"],
        upstream_output["lsm"],
        initial_table_mock.time.data,
        initial_table_mock.soln_interval_slices,
        upstream_output["beams_factory"],
        station_rm=rm_est_mock.data,
    )

    run_solver_mock.assert_called_once_with(
        ms_xdt=upstream_output["vis"],
        modelvis=new_model_vis_mock,
        gaintable=reset_gaintable_mock.return_value,
        solver="jones_substitution",
    )

    assert result["modelvis"] == new_model_vis_mock
    assert result["gaintable"] == solved_gaintable_mock


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.get_plots_path"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.plot_rm_station"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.plot_bandpass_stages"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.ObservationGeometry"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.rm_from_external_tec"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
def test_should_use_external_tec_rm_when_fits_is_given(
    solver_factory_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    model_rotations_mock,
    rm_from_external_tec_mock,
    geometry_mock,
    run_solver_mock,
    plot_bandpass_stages_mock,
    plot_rm_station_mock,
    get_plots_path_mock,
    parse_ref_ant_mock,
    run_solver_config,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")
    upstream_output["lsm"] = Mock(name="lsm")

    initial_table_mock = MagicMock(name="initial gaintable")
    initial_table_mock.time.data = np.array([10.0, 20.0])
    upstream_output["gaintable"] = initial_table_mock

    upstream_output["array_centre"] = [1.0, 2.0, 3.0]

    external_rm = np.array([[0.1, 0.4, 0.3]])
    rm_from_external_tec_mock.return_value = xr.DataArray(
        external_rm,
        dims=("time", "id"),
        coords={"time": [10.0], "id": [0, 1, 2]},
    )
    parse_ref_ant_mock.side_effect = [1, 0]
    get_plots_path_mock.return_value = "/output/path/plots"

    generate_channel_rm_stage(
        upstream_output,
        oversample=9,
        peak_threshold=0.5,
        refine_fit=False,
        visibility_key="vis",
        plot_rm_config=PlotRMConfig(plot_rm=True, station=0),
        plot_table=False,
        export_qa_data=False,
        run_solver_config=run_solver_config,
        external_tec_fits="screen.fits",
        _qa_dir_="/output/path",
    )

    model_rotations_mock.assert_not_called()
    rm_from_external_tec_mock.assert_called_once()
    args = rm_from_external_tec_mock.call_args.args
    geometry_mock.from_msv4.assert_called_once_with(
        upstream_output["vis"], [1.0, 2.0, 3.0]
    )
    assert args[0] is geometry_mock.from_msv4.return_value
    assert args[1] == "screen.fits"
    np.testing.assert_allclose(args[2], [10.0])

    # The model gets the absolute RMs of the first solution interval.
    station_rm = predict_vis_mock.call_args.kwargs["station_rm"]
    assert isinstance(station_rm, xr.DataArray)
    assert station_rm.dims == ("id",)
    np.testing.assert_allclose(station_rm, external_rm[0])
    # Plots compare against refant-relative gains (refant 1 here).
    np.testing.assert_allclose(
        plot_bandpass_stages_mock.call_args.args[2], [-0.3, 0.0, -0.1]
    )
    plot_rm_station_mock.assert_not_called()


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.get_plots_path"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.get_plot_params_for_station"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.plot_rm_station"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.plot_bandpass_stages"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
def test_should_plot_rm_station_with_parsed_refant_index(
    solver_factory_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    model_rotations_mock,
    run_solver_mock,
    plot_bandpass_stages_mock,
    plot_rm_station_mock,
    get_plot_params_for_station_mock,
    get_plots_path_mock,
    parse_antenna_mock,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")
    upstream_output["lsm"] = Mock(name="lsm")
    upstream_output["gaintable"] = MagicMock(name="initial gaintable")

    rotations_mock = MagicMock(name="rotations")
    model_rotations_mock.return_value = rotations_mock
    get_plot_params_for_station_mock.return_value = {}
    # The reference antenna and plot station are given by name.
    parse_antenna_mock.side_effect = [5, 1]

    generate_channel_rm_stage(
        upstream_output,
        plot_rm_config=PlotRMConfig(plot_rm=True, station="station_b"),
        plot_table=False,
        export_qa_data=False,
        run_solver_config=RunSolverConfig(refant="station_a"),
        _qa_dir_="/output/path",
    )

    # Indices, not names, must reach the plot parameter lookup.
    get_plot_params_for_station_mock.assert_called_once_with(
        rotations_mock, 1, 5
    )


@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.get_plots_path"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.get_plot_params_for_station"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.plot_rm_station"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.plot_bandpass_stages"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.model_rotations"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.predict_vis"
)
@patch(
    "ska_sdp_instrumental_calibration.stages."
    "channel_rotation_measures.reset_gaintable"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.channel_rotation_measures.Solver"
)
def test_should_plot_station_with_largest_rm_when_station_not_given(
    solver_factory_mock,
    reset_gaintable_mock,
    predict_vis_mock,
    model_rotations_mock,
    run_solver_mock,
    plot_bandpass_stages_mock,
    plot_rm_station_mock,
    get_plot_params_for_station_mock,
    get_plots_path_mock,
    parse_antenna_mock,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beams_factory"] = Mock(name="beams_factory")
    upstream_output["lsm"] = Mock(name="lsm")
    upstream_output["gaintable"] = MagicMock(name="initial gaintable")

    rotations_mock = MagicMock(name="rotations")
    model_rotations_mock.return_value = rotations_mock
    get_plot_params_for_station_mock.return_value = {}
    parse_antenna_mock.return_value = 3

    generate_channel_rm_stage(
        upstream_output,
        plot_rm_config=PlotRMConfig(plot_rm=True),
        plot_table=False,
        export_qa_data=False,
        run_solver_config=RunSolverConfig(refant=3),
        _qa_dir_="/output/path",
    )

    # Only the reference antenna is parsed; the station stays None so the
    # largest-RM station is chosen.
    parse_antenna_mock.assert_called_once()
    get_plot_params_for_station_mock.assert_called_once_with(
        rotations_mock, None, 3
    )
