import logging
from typing import Annotated

from pydantic import Field
from ska_sdp_piper.piper import CLIArgument, ConfigurableStage

from ..data_managers.data_export import export_gaintable_to_h5parm
from ..numpy_processors.solvers import Solver
from ..qa_metrics.repository.manifest_schema import ManifestSchema
from ..scheduler import delayed
from ..xarray_processors import parse_antenna
from ..xarray_processors.solver import run_solver
from ._utils import get_gaintables_path, get_value_or_fallback

logger = logging.getLogger()


@ConfigurableStage(name="bandpass_initialisation")
def bandpass_initialisation_stage(
    _upstream_output_,
    _qa_dir_,
    export_qa_data: Annotated[bool, CLIArgument],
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
    Initialises the gains for bandpass calibration

    Parameters
    ----------
        _upstream_output_: dict
            Output from the upstream stage
        _qa_dir_: str
            Directory path where the diagnostic QA outputs will be written.
        refant: (int,str)
            Reference antenna
        niter: int
            Number of solver iterations
        tol: float
            Tolerance value for gain solution
        export_qa_data: bool
            Export the initial gain solutions, and record them in the run
            metadata: the QA report counts the gains flagged before
            calibration from them.

    Returns
    -------
        dict
            Updated upstream_output with gaintable
    """

    ms_xdt = get_value_or_fallback(
        _upstream_output_, "beam_normalised_vis", "vis"
    )
    modelvis = get_value_or_fallback(
        _upstream_output_, "beam_normalised_modelvis", "modelvis"
    )
    initialtable = _upstream_output_.gaintable
    prefix = _upstream_output_.ms_prefix

    if "bandpass_initialized_in_delay" in _upstream_output_:
        logger.info(
            "Skipping Bandpass Initialisation as it has already been done as"
            "part of delay calibration."
        )
    else:
        refant = parse_antenna(refant, initialtable.antenna_name)
        solver = Solver.get_solver(refant=refant, niter=niter, tol=tol)

        logger.info(
            "Bandpass Initialisation will be done with solver: %s", solver
        )

        gaintable = run_solver(
            ms_xdt=ms_xdt,
            modelvis=modelvis,
            gaintable=initialtable,
            solver=solver,
        )

        _upstream_output_["gaintable"] = gaintable
        _upstream_output_["refant"] = refant

    if export_qa_data:
        gaintable_file_path = get_gaintables_path(
            _qa_dir_, f"{prefix}/bandpass_initialisation.gaintable.h5parm"
        )

        _upstream_output_.run_metadata.add_for_field(
            _upstream_output_.field_id,
            ManifestSchema.BANDPASS.INIT_GAINTABLE,
            gaintable_file_path,
            prefix=prefix,
        )

        delayed(export_gaintable_to_h5parm)(
            _upstream_output_["gaintable"], gaintable_file_path
        )

    return _upstream_output_
