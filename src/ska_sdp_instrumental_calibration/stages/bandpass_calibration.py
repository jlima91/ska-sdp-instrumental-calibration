import logging
from typing import Annotated, Literal

from pydantic import Field
from ska_sdp_piper.piper import CLIArgument, ConfigurableStage

from ..data_managers.data_export import export_gaintable_to_h5parm
from ..numpy_processors.solvers import Solver
from ..plot import PlotGaintableFrequency
from ..qa_metrics.repository.manifest_schema import ManifestSchema
from ..scheduler import delayed
from ..xarray_processors._utils import parse_antenna
from ..xarray_processors.solver import run_solver
from ..xarray_processors.vis_filter import VisibilityFilter
from ._common import RUN_SOLVER_DOCSTRING
from ._utils import get_gaintables_path, get_plots_path
from .configuration_models import (
    PlotConfig,
    RunSolverConfig,
    VisibilityFilterConfig,
)

logger = logging.getLogger()


@ConfigurableStage(name="bandpass_calibration")
def bandpass_calibration_stage(
    _upstream_output_,
    _qa_dir_,
    export_qa_data: Annotated[bool, CLIArgument],
    run_solver_config: Annotated[
        RunSolverConfig,
        Field(
            description="Run Solver parameters",
            default_factory=RunSolverConfig,
        ),
    ],
    visibility_filters: Annotated[
        VisibilityFilterConfig,
        Field(
            description="""Visibility Filters which are used to flag the
            visibility data before calibration. These flags are not carry
            forwarded to the next stages.""",
            default_factory=VisibilityFilterConfig,
        ),
    ],
    plot_config: Annotated[
        PlotConfig,
        Field(description="Plot parameters", default_factory=PlotConfig),
    ],
    visibility_key: Annotated[
        Literal["vis", "corrected_vis"],
        Field(description="Visibility data to be used for calibration."),
    ] = "vis",
):
    """
    Performs Bandpass Calibration

    Parameters
    ----------
        _upstream_output_: dict
            Output from the upstream stage
        _qa_dir_ : str
            Directory path where the diagnostic QA outputs will be written.
        run_solver_config: RunSolverConfig
            {run_solver_docstring}
        visibility_filters: VisibilityFilterConfig
            CASA style Visibility filters
        plot_config: PlotConfig
            Configuration required for plotting.
            eg: {{plot_table: False, fixed_axis: False}}
        visibility_key: str
            Visibility data to be used for calibration.
        export_qa_data: bool
            Export intermediate gain solutions.

    Returns
    -------
        dict
            Updated upstream_output with gaintable
    """

    # [TODO] if predict_vis stage is not run, obtain modelvis from data.
    modelvis = _upstream_output_.modelvis
    initialtable = _upstream_output_.gaintable
    prefix = _upstream_output_.ms_prefix

    ms_xdt = _upstream_output_[visibility_key]
    logger.info(f"Using {visibility_key} for calibration.")

    refant = run_solver_config.refant
    run_solver_config.refant = parse_antenna(refant, initialtable.antenna_name)

    solver = Solver.get_solver(**run_solver_config.model_dump())

    logger.info("Bandpass Calibration will be done with solver: %s", solver)

    call_counter_suffix = ""
    if call_count := _upstream_output_.get_call_count("bandpass"):
        call_counter_suffix = f"_{call_count}"

    filtered_vis = VisibilityFilter.filter(
        visibility_filters.model_dump(), ms_xdt
    )

    gaintable = run_solver(
        ms_xdt=filtered_vis,
        modelvis=modelvis,
        gaintable=initialtable,
        solver=solver,
    )

    if plot_config.plot_table:
        path_prefix = get_plots_path(
            _qa_dir_, f"{prefix}/bandpass{call_counter_suffix}"
        )

        freq_plotter = PlotGaintableFrequency(
            path_prefix=path_prefix,
            refant=run_solver_config.refant,
        )

        freq_plotter.plot(
            gaintable,
            figure_title="Bandpass",
            fixed_axis=plot_config.fixed_axis,
            plot_all_stations=True,
        )

    if export_qa_data:
        gaintable_file_path = get_gaintables_path(
            _qa_dir_,
            f"{prefix}/bandpass{call_counter_suffix}.gaintable.h5parm",
        )

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.BANDPASS.GAINTABLE,
            gaintable_file_path,
            prefix=prefix,
        )

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.BANDPASS.REFANT,
            int(run_solver_config.refant),
        )

        delayed(export_gaintable_to_h5parm)(gaintable, gaintable_file_path)

    _upstream_output_["gaintable"] = gaintable
    _upstream_output_.increment_call_count("bandpass")
    _upstream_output_.add_calibration_table("gaintable")
    _upstream_output_["refant"] = refant

    return _upstream_output_


bandpass_calibration_stage.__doc__ = bandpass_calibration_stage.__doc__.format(
    run_solver_docstring=RUN_SOLVER_DOCSTRING
)
