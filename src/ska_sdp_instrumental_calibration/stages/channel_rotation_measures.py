import logging
from typing import Annotated, Literal, Optional

from pydantic import Field
from ska_sdp_piper.piper import CLIArgument, ConfigurableStage

from ..data_managers.data_export import export_gaintable_to_h5parm
from ..data_managers.gaintable import carry_over_flags, reset_gaintable
from ..numpy_processors.solvers import Solver
from ..plot import (
    PlotGaintableFrequency,
    plot_bandpass_stages,
    plot_rm_station,
)
from ..scheduler import delayed
from ..xarray_processors import parse_antenna
from ..xarray_processors.apply import apply_gaintable_to_dataset
from ..xarray_processors.ionosphere_solvers import ObservationGeometry
from ..xarray_processors.predict import predict_vis
from ..xarray_processors.rotation_measures import (
    get_plot_params_for_station,
    model_rotations,
    rm_from_external_tec,
)
from ..xarray_processors.solver import run_solver
from ._common import RUN_SOLVER_DOCSTRING
from ._utils import get_gaintables_path, get_plots_path, has_value
from .configuration_models import PlotRMConfig, RunSolverConfig

logger = logging.getLogger()


@ConfigurableStage(name="generate_channel_rm", optional=True)
def generate_channel_rm_stage(
    _upstream_output_,
    _qa_dir_,
    export_qa_data: Annotated[bool, CLIArgument],
    run_solver_config: Annotated[
        RunSolverConfig,
        Field(
            description="""Run solver parameters""",
            default_factory=RunSolverConfig,
        ),
    ],
    plot_rm_config: Annotated[
        PlotRMConfig,
        Field(
            description="""Plot parameters for rotational measures""",
            default_factory=PlotRMConfig,
        ),
    ],
    oversample: Annotated[
        int,
        Field(
            description="""Oversampling value used in the RM calculation.
            This determines the resolution of the phasor. Setting this value
            too high may result in high memory usage. Ignored when
            external_tec_fits is set.""",
        ),
    ] = 5,
    peak_threshold: Annotated[
        float,
        Field(
            description="""Height of peak in the RM spectrum required
            for a rotation detection. Ignored when external_tec_fits is
            set.""",
        ),
    ] = 0.5,
    refine_fit: Annotated[
        bool,
        Field(
            description="""Whether to refine RM spectrum peak locations
            with a nonlinear optimisation of station RM values. Ignored when
            external_tec_fits is set.""",
        ),
    ] = True,
    max_rm: Annotated[
        Optional[float],
        Field(
            description="""Upper limit on the absolute rotation measure
            searched, in rad/m^2. Ionospheric rotation measures are a few
            rad/m^2 at most. If None, the limit follows from the channel
            spacing, which gives very large search grids for narrow
            channels. Ignored when external_tec_fits is set.""",
        ),
    ] = 50.0,
    visibility_key: Annotated[
        Literal["vis", "corrected_vis"],
        Field(
            description="""Visibility data to be used for calibration.""",
        ),
    ] = "vis",
    plot_table: Annotated[
        bool,
        Field(
            description="""Plot the generated gain table""",
        ),
    ] = False,
    external_tec_fits: Annotated[
        Optional[str],
        Field(
            description="""Path to an external FITS file containing an
            OSKAR TEC screen. If provided, station rotation measures are
            computed from the screen and the IGRF geomagnetic field instead
            of being estimated from the gains. The sign assumes a beam
            model is used in prediction. If None, the rotation measures
            are estimated from the gains.""",
        ),
    ] = None,
):
    """
    Estimate a Rotation Measure value for each station, re-predict
    model visibilities based on RM values, and run gaintable solver using
    input calibrator visibility and re-predicted model visibilities.

    Parameters
    ----------
        _upstream_output_: dict
            Output from the upstream stage
        _qa_dir_ : str
            Directory path where the diagnostic QA outputs will be written.
        run_solver_config: RunSolverConfig
            {run_solver_docstring}
        plot_rm_config: PlotRMConfig
            Configs required for RM plots. If no station is given, the
            station with the largest absolute RM is plotted.
        oversample: int
            Oversampling value used in the rotation
            calculatiosn. Note that setting this value to some higher
            integer may result in high memory usage.
        peak_threshold: float
            Height of peak in the RM spectrum required
            for a rotation detection.
        refine_fit: bool
            Whether or not to refine the RM spectrum peak
            locations with a nonlinear optimisation
            of the station RM values.
        max_rm: float, optional
            Upper limit on the absolute rotation measure searched, in
            rad/m^2. If None, the limit follows from the channel spacing.
        visibility_key: str
            Visibility data to be used for calibration.
        plot_table: bool
            Plot the gaintable.
        export_qa_data: bool
            Export intermediate gain solutions
        external_tec_fits: str, optional
            Path to an external OSKAR TEC-screen FITS file. If provided,
            station rotation measures are computed from the screen and the
            IGRF-14 geomagnetic field, as OSKAR simulates them, and
            oversample, peak_threshold and refine_fit are ignored. The RM
            plot is skipped in this mode. The RM sign assumes a beam model
            is used in prediction (see rm_from_external_tec).

    Returns
    -------
        dict
            Updated upstream_output with gaintable
    """

    ms_xdt = _upstream_output_[visibility_key]
    prefix = _upstream_output_.ms_prefix
    logger.info(f"Using {visibility_key} for calibration.")

    modelvis = _upstream_output_.modelvis
    initialtable = _upstream_output_.gaintable
    beam_factory = _upstream_output_.beams_factory

    refant = run_solver_config.refant
    run_solver_config.refant = parse_antenna(refant, initialtable.antenna_name)
    station = plot_rm_config.station
    if station is not None:
        plot_rm_config.station = parse_antenna(
            station, initialtable.antenna_name
        )

    call_counter_suffix = ""
    if call_count := _upstream_output_.get_call_count("channel_rm"):
        call_counter_suffix = f"_{call_count}"

    rotations = None
    if external_tec_fits:
        logger.info(
            f"Computing station RMs from external TEC screen "
            f"{external_tec_fits}."
        )
        # One RM per station, from the first solution interval, as for the
        # estimated RMs below. These are absolute, not refant-relative.
        station_rm_est = rm_from_external_tec(
            ObservationGeometry.from_msv4(
                ms_xdt, _upstream_output_["array_centre"]
            ),
            external_tec_fits,
            initialtable.time.data[:1],
        ).isel(time=0, drop=True)
        # The gain-based plots compare against gains relative to refant.
        plot_station_rm = (
            station_rm_est - station_rm_est.isel(id=run_solver_config.refant)
        ).values
    else:
        rotations = model_rotations(
            initialtable,
            peak_threshold=peak_threshold,
            refine_fit=refine_fit,
            refant=run_solver_config.refant,
            oversample=oversample,
            max_rm=max_rm,
        )
        # predict_vis and plot_bandpass_stages expect station_rm (rm_est) as
        # a dask array with only single dimension (antenna,)
        # So selecting only the first solution interval
        station_rm_est = rotations["rm_est"].isel(time=0).data
        plot_station_rm = station_rm_est

    modelvis = predict_vis(
        ms_xdt,
        _upstream_output_["lsm"],
        initialtable.time.data,
        initialtable.soln_interval_slices,
        beam_factory,
        station_rm=station_rm_est,
    )

    # Calibration here uses the un-normalised vis. Keep the beam normalised
    # model in sync for any later initial solve. Only update it when the
    # predict stage produced one, i.e. normalise_at_beam_centre is True
    # or "modelvis".
    if has_value(_upstream_output_, "central_beams") and has_value(
        _upstream_output_, "beam_normalised_modelvis"
    ):
        _upstream_output_["beam_normalised_modelvis"] = (
            apply_gaintable_to_dataset(
                modelvis, _upstream_output_["central_beams"], inverse=True
            )
        )

    solver = Solver.get_solver(**run_solver_config.model_dump())
    empty_table = reset_gaintable(initialtable)

    gaintable = run_solver(
        ms_xdt=ms_xdt,
        modelvis=modelvis,
        gaintable=empty_table,
        solver=solver,
    )
    # The solve starts from a reset table, so restore upstream flags
    # (bandpass solver, flag_gain) that it would otherwise drop.
    gaintable = carry_over_flags(gaintable, initialtable)

    if plot_rm_config.plot_rm:
        path_prefix = get_plots_path(
            _qa_dir_, f"{prefix}/channel_rm{call_counter_suffix}"
        )

        plot_bandpass_stages(
            gaintable,
            initialtable,
            plot_station_rm,
            run_solver_config.refant,
            plot_path_prefix=path_prefix,
        )
        if rotations is None:
            logger.info(
                "Skipping the RM spectrum plot: RMs came from the external "
                "TEC screen."
            )
        else:
            plot_rm_station(
                initialtable,
                **get_plot_params_for_station(
                    rotations,
                    plot_rm_config.station,
                    run_solver_config.refant,
                ),
                plot_path_prefix=path_prefix,
            )

    if plot_table:
        path_prefix = get_plots_path(
            _qa_dir_, f"{prefix}/channel_rm{call_counter_suffix}"
        )

        freq_plotter = PlotGaintableFrequency(
            path_prefix=path_prefix,
            refant=run_solver_config.refant,
        )

        freq_plotter.plot(
            gaintable,
            figure_title="Channel Rotation Measure",
            drop_cross_pols=True,
        )

    if export_qa_data:
        gaintable_file_path = get_gaintables_path(
            _qa_dir_,
            f"{prefix}/channel_rm{call_counter_suffix}.gaintable.h5parm",
        )

        delayed(export_gaintable_to_h5parm)(gaintable, gaintable_file_path)

    _upstream_output_["modelvis"] = modelvis
    _upstream_output_["gaintable"] = gaintable
    _upstream_output_.increment_call_count("channel_rm")

    return _upstream_output_


generate_channel_rm_stage.__doc__ = generate_channel_rm_stage.__doc__.format(
    run_solver_docstring=RUN_SOLVER_DOCSTRING
)
