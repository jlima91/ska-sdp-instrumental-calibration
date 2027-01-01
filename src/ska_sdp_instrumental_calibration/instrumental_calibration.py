import argparse
import copy
import logging
import tempfile
from pathlib import Path

from pydantic import Field
from ska_sdp_piper.piper import CLIArgument, Pipeline, PiperBaseModel
from ska_sdp_piper.piper.constants import RUN_CLI_ARGS
from ska_sdp_piper.piper.log import PiperLogging
from ska_sdp_piper.piper.stage import Stages
from ska_sdp_piper.piper.utils.io_utils import read_yml, write_yml

from . import __version__
from .data_managers.sdm import get_qa_dir, prepare_qa_path
from .qa_metrics import generate_qa_metric
from .scheduler import InstrumentalDaskRunner
from .stages import (
    bandpass_calibration_stage,
    bandpass_initialisation_stage,
    delay_calibration_stage,
    export_gaintable_stage,
    export_visibilities_stage,
    flag_gain_stage,
    generate_channel_rm_stage,
    load_data_stage,
    predict_vis_stage,
    smooth_gain_solution_stage,
)


class ExperimentalConfig(PiperBaseModel):
    pipeline: list = Field(default_factory=list)


class GlobalConfig(PiperBaseModel):
    experimental: ExperimentalConfig = Field(
        default_factory=ExperimentalConfig
    )


logger = logging.getLogger()

input_cli_arg = CLIArgument(
    "input_ms",
    nargs="+",
    type=str,
    help="Input visibility path(s)",
)


sdm_cli_arg = CLIArgument(
    "--sdm-path",
    dest="sdm_path",
    type=str,
    default=None,
    help="""Directory path to store the Science Data Models""",
)

export_qa_data_cli_arg = CLIArgument(
    "--export-intermediate-data",
    dest="export_qa_data",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="""Flag to export intermediate data products - required for
pipeline diagnostics, from the active stages.""",
)

fail_on_error_cli_arg = CLIArgument(
    "--fail-on-error",
    dest="fail_on_error",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="""Exit with a non-zero status if the run is not found,
a report or its plots cannot be created, or a station fails
a threshold. By default, these are only logged.""",
)

qa_output_cli_arg = CLIArgument(
    "--output",
    dest="output_path",
    type=str,
    default="./output",
    help="""Output directory of the INST run.
Ignored if --sdm-path is given.""",
)

qa_sdm_cli_arg = CLIArgument(
    "--sdm-path",
    dest="sdm_path",
    type=str,
    default=None,
    help="""Science Data Model (SDM) of the INST run.
The report is created for its latest INST run.
Takes priority over --output.""",
)

phase_fit_threshold_cli_arg = CLIArgument(
    "--acceptable-phase-fit-threshold",
    dest="phase_fit_threshold",
    type=float,
    default=0.75,
    help="""Phase fit quality below which a station fails.""",
)
gain_fit_threshold_cli_arg = CLIArgument(
    "--acceptable-gain-fit-threshold",
    dest="gain_fit_threshold",
    type=float,
    default=0.75,
    help="""Gain amplitude fit quality below which a station fails.""",
)

"""
This is the entrypoint for instrumental calibration pipeline.
"""
ska_sdp_instrumental_calibration = (
    Pipeline(
        "ska_sdp_instrumental_calibration",
        load_data_stage,
        predict_vis_stage,
        delay_calibration_stage,
        bandpass_initialisation_stage,
        bandpass_calibration_stage,
        flag_gain_stage,
        generate_channel_rm_stage,
        smooth_gain_solution_stage,
        export_visibilities_stage,
        export_gaintable_stage,
        global_config_model=GlobalConfig,
        version=__version__,
    )
    .with_qa_path_resolver(prepare_qa_path)
    .overide_run(
        input_cli_arg,
        sdm_cli_arg,
        export_qa_data_cli_arg,
        runner=InstrumentalDaskRunner,
    )
)


@ska_sdp_instrumental_calibration.sub_command(
    "experimental",
    *RUN_CLI_ARGS,
    input_cli_arg,
    sdm_cli_arg,
    export_qa_data_cli_arg,
    *InstrumentalDaskRunner.cli_args,
    help="Allows reordering of stages via additional config section",
)
def experimental(**cli_args):
    """
    Reorder stages of INST pipeline. Use the config section
    global_parameters.experimental.pipeline to provide the order of
    callibration stages. Load data, predict and export stages are not
    reorder-able.

    Parameters
    ----------
    cli_args: varargs
        CLI arguments
    """

    stage_mapping = {
        stage.name: stage for stage in ska_sdp_instrumental_calibration._stages
    }

    logger.warning("=========== INST Experimental ============")

    if cli_args["config_path"]:
        config = read_yml(cli_args["config_path"])

        reconfigured_stages = []
        duplicate_counter = {}
        stage_order = (
            config.get("global_parameters", {})
            .get("experimental", {})
            .get("pipeline", [])
        )
        parameters = config.get("parameters", {})
        new_parameters = {}
        pipeline_state = {}
        for stage_dict in stage_order:
            stage_name, stage_config = list(stage_dict.items())[0]

            stage = stage_mapping[stage_name]

            if stage in reconfigured_stages:
                stage = copy.deepcopy(stage)
                duplicate_counter[stage_name] = (
                    duplicate_counter.get(stage_name, 0) + 1
                )
                new_stage_name = (
                    f"{stage_name}_{duplicate_counter[stage_name]}"
                )
                stage.name = new_stage_name

            if stage_config:
                new_parameters[stage.name] = stage_config
            elif stage_config := parameters.get(stage_name):
                new_parameters[stage.name] = copy.deepcopy(stage_config)

            pipeline_state[stage.name] = True
            reconfigured_stages.append(stage)

        if reconfigured_stages:
            stages = Stages(*reconfigured_stages)
            ska_sdp_instrumental_calibration._stages = stages

            config["parameters"] = new_parameters
            config["pipeline"] = pipeline_state
            _, temp_config = tempfile.mkstemp(text=True, suffix=".yml")
            write_yml(temp_config, config)
            cli_args["config_path"] = temp_config
            logger.info("Created temprory experimental config %s", temp_config)
        else:
            logger.warning(
                "No stage reordering provided. Using the default stage order"
            )
    else:
        logger.warning("No Config provided. Using the default stage order")
    logger.warning("==========================================")
    ska_sdp_instrumental_calibration.run(**cli_args)


@ska_sdp_instrumental_calibration.sub_command(
    "qa-metric",
    qa_output_cli_arg,
    qa_sdm_cli_arg,
    phase_fit_threshold_cli_arg,
    gain_fit_threshold_cli_arg,
    fail_on_error_cli_arg,
    help="Generate the QA metric HTML report of INST run",
)
def qa_metric(
    sdm_path,
    output_path,
    phase_fit_threshold,
    gain_fit_threshold,
    fail_on_error=False,
):
    """
    Write the bandpass QA metric HTML reports of an INST run.

    The QA directory of the run is the logs directory of the latest INST
    run in the SDM if an SDM path is provided, else the output directory.
    The reports are built from the run metadata the run recorded there
    (``run_metadata.json``, written with ``--export-intermediate-data``),
    one per measurement set of each field, as
    ``<qa-dir>/qa-reports/<ms-prefix>/index.html``, see
    :func:`.qa_metrics.generate_qa_metric`.

    Parameters
    ----------
    sdm_path: str
        Science Data Model directory of the INST run.
    output_path: str
        Output directory of the INST run. Ignored if sdm_path is also
        provided.
    phase_fit_threshold: float
        Phase fit quality below which a station fails the bandpass fit.
    gain_fit_threshold: float
        Gain amplitude fit quality below which a station fails the
        bandpass fit.
    fail_on_error: bool
        Raise, for a non-zero exit status, if the QA directory is not
        found or a report fails, instead of only logging the error.

    Raises
    ------
    FileNotFoundError
        With fail_on_error, if the SDM path, its latest INST run or the
        output directory is not found.
    QAValidationError
        With fail_on_error, if a section of a report cannot be built, a
        station fails the fit thresholds, a report cannot be written or
        the plots cannot be drawn.
    """
    PiperLogging.configure()

    try:
        qa_dir = get_qa_dir(output_path, sdm_path)
        report_folder = Path(f"{qa_dir}/qa-reports")
        report_folder.mkdir(parents=True, exist_ok=True)
    except FileNotFoundError as error:
        logger.error("%s", error)
        if fail_on_error:
            raise
        return

    generate_qa_metric(
        qa_dir,
        report_folder,
        phase_fit_threshold=phase_fit_threshold,
        gain_fit_threshold=gain_fit_threshold,
        fail_on_error=fail_on_error,
    )
