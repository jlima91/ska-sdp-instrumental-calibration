import logging
from typing import Annotated

from pydantic import Field
from ska_sdp_piper.piper import CLIArgument, ConfigurableStage

from ska_sdp_instrumental_calibration.xarray_processors.apply import (
    apply_gaintable_to_dataset,
)

from ..data_managers.data_export import (
    export_clock_to_h5parm,
    export_gaintable_to_h5parm,
)
from ..data_managers.gaintable import reset_gaintable
from ..numpy_processors.solvers import Solver
from ..plot import PlotGaintableFrequency, plot_station_delays
from ..qa_metrics.repository.manifest_schema import ManifestSchema
from ..scheduler import delayed
from ..xarray_processors import parse_antenna
from ..xarray_processors.delay import (
    apply_delay_to_gaintable,
    calculate_delays_from_gain,
    create_delaytable_from_vis,
)
from ..xarray_processors.solver import run_solver
from ._utils import (
    get_gaintables_path,
    get_plots_path,
    get_value_or_fallback,
    has_value,
)
from .configuration_models import PlotConfig

logger = logging.getLogger()


@ConfigurableStage(name="delay_calibration")
def delay_calibration_stage(
    _upstream_output_,
    _qa_dir_,
    export_qa_data: Annotated[bool, CLIArgument],
    plot_config: Annotated[
        PlotConfig,
        Field(description="Plot parameters", default_factory=PlotConfig),
    ],
    oversample: Annotated[
        int,
        Field(description="Oversample rate"),
    ] = 1,
    extract_delays_from_vis: Annotated[
        bool, Field(description="Use K-type solver for delay calibration")
    ] = False,
    refant: Annotated[int | str, Field(description="Reference antenna")] = 0,
    niter: Annotated[
        int, Field(description="Number of solver iterations.")
    ] = 200,
    tol: Annotated[
        float,
        Field(
            description="""Iteration stops when the fractional change
                in the gain solution is below this tolerance."""
        ),
    ] = 1e-06,
):
    """
    Extract delays from bandpass solutions for plotting

    Parameters
    __________
         _upstream_output_: dict
            Output from the upstream stage
        _qa_dir_ : str
            Directory path where the diagnostic QA outputs will be written.
        plot_config: PlotConfig
            Configuration required for plotting.
            eg: {plot_table: False, fixed_axis: False}
        oversample: int
            Oversample rate
        extract_delays_from_vis: bool
            Use K-type solver for delay calibration
        refant: int | str
            Reference antenna for delay calibration, as an index in, or a
            name of, the antennas of the MSv4 ``antenna_xds``
        niter: int
            Number of solver iterations.
        tol: float
            Iteration stops when the fractional change in the gain solution is
            below this tolerance.
        export_qa_data: bool
            Export intermediate gain solutions
    Returns
    -------
        dict
            Updated upstream_output with gaintable
    """

    ms_xdt = _upstream_output_.vis
    prefix = _upstream_output_.ms_prefix
    solve_vis = get_value_or_fallback(
        _upstream_output_, "beam_normalised_vis", "vis"
    )
    solve_modelvis = get_value_or_fallback(
        _upstream_output_, "beam_normalised_modelvis", "modelvis"
    )
    gaintable = _upstream_output_.gaintable

    call_counter_suffix = ""
    if call_count := _upstream_output_.get_call_count("delay"):
        call_counter_suffix = f"_{call_count}"

    refant = parse_antenna(refant, gaintable.antenna_name)

    if extract_delays_from_vis:
        delaytable = create_delaytable_from_vis(
            solve_vis, gaintable, refant, oversample
        )

    else:
        delay_solver = Solver.get_solver(refant=refant, niter=niter, tol=tol)
        logger.info(
            "Delay Calibration will be done with solver: %s", delay_solver
        )

        gaintable = run_solver(
            ms_xdt=solve_vis,
            modelvis=solve_modelvis,
            gaintable=gaintable,
            solver=delay_solver,
        )

        _upstream_output_["bandpass_initialized_in_delay"] = True

        delaytable = calculate_delays_from_gain(gaintable, oversample)

        gaintable_without_delay = apply_delay_to_gaintable(
            gaintable, delaytable, inverse=True
        )

        _upstream_output_["gaintable"] = gaintable_without_delay

    initialtable = reset_gaintable(gaintable)
    delay_corrections = apply_delay_to_gaintable(initialtable, delaytable)
    # Keep the beam normalised visibilities, if used, delay corrected too
    if has_value(_upstream_output_, "beam_normalised_vis"):
        _upstream_output_["beam_normalised_vis"] = apply_gaintable_to_dataset(
            solve_vis, delay_corrections, inverse=True
        )
    ms_xdt = apply_gaintable_to_dataset(
        ms_xdt, delay_corrections, inverse=True
    )
    if plot_config.plot_table:
        path_prefix = get_plots_path(
            _qa_dir_, f"{prefix}/delay{call_counter_suffix}"
        )

        freq_plotter = PlotGaintableFrequency(
            path_prefix=path_prefix,
            refant=refant,
        )

        freq_plotter.plot(
            delay_corrections,
            figure_title="Delay",
            fixed_axis=plot_config.fixed_axis,
        )

        plot_station_delays(
            delaytable,
            ms_xdt["antenna_xds"].ds.ANTENNA_POSITION.data,
            path_prefix,
        )

    if export_qa_data:
        gaintable_file_path = get_gaintables_path(
            _qa_dir_,
            f"{prefix}/delay{call_counter_suffix}.gaintable.h5parm",
        )

        delaytable_file_path = get_gaintables_path(
            _qa_dir_, f"{prefix}/delay{call_counter_suffix}.clock.h5parm"
        )

        delayed(export_gaintable_to_h5parm)(
            delay_corrections, gaintable_file_path, exclude_cross_pols=True
        )

        delayed(export_clock_to_h5parm)(delaytable, delaytable_file_path)

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.DELAY.GAINTABLE,
            gaintable_file_path,
            prefix=prefix,
        )

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.DELAY.DELAYTABLE,
            delaytable_file_path,
            prefix=prefix,
        )

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.DELAY.REFANT,
            int(refant),
        )

    _upstream_output_["vis"] = ms_xdt
    _upstream_output_["delay"] = delay_corrections
    _upstream_output_["refant"] = refant
    _upstream_output_.add_calibration_table("delay")

    _upstream_output_.increment_call_count("delay")

    return _upstream_output_
