from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.repository.manifest_schema import (  # noqa: E501
    ManifestSchema,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.run_manifest import (  # noqa: E501
    RunManifest,
)
from ska_sdp_instrumental_calibration.scheduler import UpstreamOutput
from ska_sdp_instrumental_calibration.stages import (
    bandpass_initialisation_stage,
)


def test_should_have_the_expected_default_configuration():
    expected_config = {
        "bandpass_initialisation": {
            "refant": 0,
            "niter": 200,
            "tol": 1.0e-06,
        }
    }

    assert bandpass_initialisation_stage.__stage__.config == expected_config


def test_bandpass_initialisation_stage_is_required():
    assert bandpass_initialisation_stage.__stage__.is_enabled


@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation.Solver"
)
def test_should_initialize_gains_for_bandpass(
    solver_factory_mock, run_solver_mock, parse_ref_ant_mock
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    initial_gaintable = Mock(name="initial_gaintable")
    upstream_output["gaintable"] = initial_gaintable
    parse_ref_ant_mock.return_value = 0
    tol = 1e-06
    refant = 0
    niter = 200
    solver_factory_mock.get_solver.return_value = "SOLVER"

    gaintable_mock = Mock(name="gaintable")
    run_solver_mock.return_value = gaintable_mock

    actual = bandpass_initialisation_stage(
        upstream_output,
        _qa_dir_="/output/path",
        refant=refant,
        niter=niter,
        tol=tol,
        export_qa_data=False,
    )

    parse_ref_ant_mock.assert_called_once_with(
        0,
        initial_gaintable.antenna_name,
    )

    solver_factory_mock.get_solver.assert_called_once_with(
        refant=refant,
        niter=niter,
        tol=tol,
    )
    run_solver_mock.assert_called_once_with(
        ms_xdt=upstream_output.vis,
        modelvis=upstream_output.modelvis,
        gaintable=initial_gaintable,
        solver="SOLVER",
    )

    assert actual.gaintable == gaintable_mock


@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation.Solver"
)
def test_should_initialize_gains_using_beam_normalised_vis(
    solver_factory_mock, run_solver_mock, parse_ref_ant_mock
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    upstream_output["beam_normalised_vis"] = Mock(name="normalised vis")
    upstream_output["beam_normalised_modelvis"] = Mock(
        name="normalised modelvis"
    )
    initial_gaintable = Mock(name="initial_gaintable")
    upstream_output["gaintable"] = initial_gaintable
    solver_factory_mock.get_solver.return_value = "SOLVER"

    bandpass_initialisation_stage(
        upstream_output,
        _qa_dir_="/output/path",
        export_qa_data=False,
    )

    run_solver_mock.assert_called_once_with(
        ms_xdt=upstream_output["beam_normalised_vis"],
        modelvis=upstream_output["beam_normalised_modelvis"],
        gaintable=initial_gaintable,
        solver="SOLVER",
    )


@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".run_solver"
)
def test_should_not_initialize_gains_if_delay_calibration_is_done(
    run_solver_mock,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    initial_gaintable = Mock(name="initial_gaintable")
    upstream_output["gaintable"] = initial_gaintable
    tol = 1e-06
    refant = 0
    niter = 200

    upstream_output["bandpass_initialized_in_delay"] = True

    actual = bandpass_initialisation_stage(
        upstream_output,
        _qa_dir_="/output/path",
        refant=refant,
        niter=niter,
        tol=tol,
        export_qa_data=False,
    )

    run_solver_mock.assert_not_called()

    assert actual.gaintable == initial_gaintable


@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation.delayed",
    side_effect=lambda x: x,
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".parse_antenna"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".run_solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation.Solver"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".export_gaintable_to_h5parm"
)
@patch(
    "ska_sdp_instrumental_calibration.stages.bandpass_initialisation"
    ".get_gaintables_path"
)
def test_should_export_gaintable(
    get_gaintables_path_mock,
    export_gaintable_mock,
    solver_factory_mock,
    run_solver_mock,
    parse_ref_ant_mock,
    delayed_mock,
):
    upstream_output = UpstreamOutput()
    upstream_output["ms_prefix"] = "ms_prefix"
    upstream_output["field_id"] = "field-a"
    upstream_output["run_metadata"] = RunManifest("/output/path")
    upstream_output["vis"] = Mock(name="vis")
    upstream_output["modelvis"] = Mock(name="modelvis")
    initial_gaintable = Mock(name="initial_gaintable")
    upstream_output["gaintable"] = initial_gaintable
    parse_ref_ant_mock.return_value = 0
    tol = 1e-06
    refant = 0
    niter = 200
    solver_factory_mock.get_solver.return_value = "SOLVER"

    gaintable_mock = Mock(name="gaintable")
    run_solver_mock.return_value = gaintable_mock
    get_gaintables_path_mock.return_value = (
        "/output/path/gaintables/bandpass_initialisation.gaintable.h5parm"
    )

    actual = bandpass_initialisation_stage(
        upstream_output,
        _qa_dir_="/output/path",
        refant=refant,
        niter=niter,
        tol=tol,
        export_qa_data=True,
    )

    get_gaintables_path_mock.assert_called_once_with(
        "/output/path", "ms_prefix/bandpass_initialisation.gaintable.h5parm"
    )

    export_gaintable_mock.assert_called_once_with(
        gaintable_mock,
        "/output/path/gaintables/bandpass_initialisation.gaintable.h5parm",
    )

    delayed_mock.assert_called_once_with(export_gaintable_mock)

    # The initial gaintable is recorded per MS prefix
    field_metadata = upstream_output.run_metadata.field_metadata["field-a"]
    assert field_metadata.get_data_for(
        ManifestSchema.BANDPASS.INIT_GAINTABLE
    ) == {
        "ms_prefix": (
            "/output/path/gaintables/bandpass_initialisation.gaintable.h5parm"
        )
    }

    assert actual.gaintable == gaintable_mock
