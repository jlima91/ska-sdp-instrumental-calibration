import logging
from typing import Annotated, Literal, Optional, Union

from pydantic import Field
from ska_sdp_datamodels.science_data_model.science_data_model import (
    ScienceDataModel,
)
from ska_sdp_piper.piper import CLIArgument, ConfigurableStage

from ..data_managers.beams import BeamsFactory
from ..data_managers.sky_model import GlobalSkyModel
from ..data_managers.telescope import Telescope
from ..numpy_processors.predictors import Predictor
from ..xarray_processors.apply import apply_gaintable_to_dataset
from ..xarray_processors.beams import prediction_central_beams
from ..xarray_processors.predict import predict_vis

logger = logging.getLogger()


def predict_visibilities(
    _upstream_output_,
    _qa_dir_,
    input_ms: Annotated[list[str], CLIArgument],
    sdm_path: Annotated[Optional[str], CLIArgument] = None,
    use_everybeam: Annotated[
        bool,
        Field(description="Whether to use everybeam model."),
    ] = True,
    normalise_at_beam_centre: Annotated[
        Union[bool, Literal["vis", "modelvis"]],
        Field(
            description="""Multiply by the inverse of the beam response
            in the beam pointing direction. If true, normalise both vis
            and model vis. If "vis" or "modelvis", normalise only that
            one. If false, normalise neither. Requires use_everybeam.
            Which stages solve on the normalised data is described in
            https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/pipeline_flow.html
            """,
        ),
    ] = True,
    element_response_model: Annotated[
        str,
        Field(
            description="""Type of element response model.
            Required if use_everybeam is True.
            Refer documentation for more details:
            https://everybeam.readthedocs.io/en/latest/tree/python/utils.html
            """
        ),
    ] = "oskar_dipole_cos",
    eb_ms: Annotated[
        Optional[str],
        Field(
            description="""If everybeam is being used but input ms does
            not have all of the metadata required by everybeam, this parameter
            is used to specify a separate dataset to use when setting up
            the beam models."""
        ),
    ] = None,
    gleamfile: Annotated[
        Optional[str],
        Field(
            description="""Specifies the location of gleam catalogue
            file gleamegc.dat"""
        ),
    ] = None,
    lsm_csv_path: Annotated[
        Optional[str],
        Field(
            description="""Specifies the location of CSV file containing the
            sky model. The CSV file should be in SKA LSM CSV format, with a
            CATALOGUE_METADATA_* header."""
        ),
    ] = None,
    export_sky_model: Annotated[
        bool,
        Field(
            description="""Specifies whether to export the sky model
            to a CSV file."""
        ),
    ] = True,
    fov: Annotated[
        float,
        Field(
            description="""Specifies the width of the cone used when
            searching for components, in units of degrees."""
        ),
    ] = 5.0,
    flux_limit: Annotated[
        float,
        Field(
            description="""Specifies the flux density limit used when
            searching for components, in units of Jy."""
        ),
    ] = 1.0,
    alpha0: Annotated[
        float,
        Field(
            description="""Nominal alpha value to use when fitted data
            are unspecified."""
        ),
    ] = -0.78,
    predictor: Annotated[
        Literal["python", "dp3"],
        Field(
            description="""Backend used to predict the model visibilities.
            "python" uses the INST DFT, "dp3" an in-memory DP3 predict step
            (requires the optional dp3 package)."""
        ),
    ] = "python",
):
    """
    Predict model visibilities using a local sky model.

    Parameters
    ----------
    _upstream_output_: dict
        Output from the upstream stage.
    _qa_dir_ : str
        Directory path where the diagnostic QA outputs will be written.
    input_ms: CLIArgument
        Input measurementset.
    use_everybeam: bool
        Whether to use everybeam model. It uses everybeam by default.
    normalise_at_beam_centre: bool | str
        Multiply by the inverse of the beam response in the beam pointing
        direction. If true, normalise both vis and model vis. If "vis" or
        "modelvis", normalise only that one. If false, normalise neither.
        Requires use_everybeam. Which stages solve on the normalised data
        is described in the pipeline flow documentation:
        https://developer.skao.int/projects/ska-sdp-instrumental-calibration/en/latest/pipeline_flow.html
    element_response_model: str
        type of element response model given to Everybeam.
        Defaulted oskar_dipole_cos.
        Refer documentation for more detials.
        https://everybeam.readthedocs.io/en/latest/tree/python/utils.html
    eb_ms: str
        If everybeam is being used but input ms does
        not have all of the metadata required by everybeam, this parameter
        is used to specify a separate dataset to use when setting up
        the beam models.
    gleamfile: str
        Path to the GLEAM catalog file.
    lsm_csv_path: str
        Specifies the location of CSV file containing the
        sky model. The CSV file should be in SKA LSM CSV format, with a
        CATALOGUE_METADATA_* header.
    export_sky_model: bool
        Specifies whether to export the sky model to a CSV file.
    fov: float
        Field of view diameter in degrees for source selection
        (default: 10.0).
    flux_limit: float
        Minimum flux density in Jy for source selection
        (default: 1.0).
    alpha0: float
        Nominal alpha value to use when fitted
        data are unspecified. Default is -0.78.
    predictor: str
        Backend used to predict the model visibilities, "python" or "dp3".
        Default is "python".

    Returns
    -------
    dict
        Updated upstream_output containing with modelvis.
    """
    vis = _upstream_output_.vis
    gaintable = _upstream_output_.gaintable

    if sdm_path is not None:
        sdm = ScienceDataModel(sdm_path)
        gleamfile = None
        lsm_csv_path = str(sdm.get_sky_model_path(_upstream_output_.field_id))

    _upstream_output_["lsm"] = GlobalSkyModel(
        vis.phasecentre,
        fov,
        flux_limit,
        alpha0,
        gleamfile,
        lsm_csv_path,
    )

    if export_sky_model:
        ms_prefix = getattr(_upstream_output_, "ms_prefix", "")
        ms_prefix = ms_prefix and f"{ms_prefix}/"
        sky_model_csv_path = f"{_qa_dir_}/sky/{ms_prefix}sky_model.csv"
        logger.info(f"Exporting sky model to CSV file at {sky_model_csv_path}")
        _upstream_output_["lsm"].export_sky_model_csv(sky_model_csv_path)

    beams_factory = None

    # Process beam related parameters

    if use_everybeam:
        logger.info("Using EveryBeam model in predict")
        eb_ms = input_ms[0] if eb_ms is None else eb_ms

        beams_factory = BeamsFactory(
            array_location=vis.configuration.location,
            direction=vis.phasecentre,
            telescope=Telescope(eb_ms, element_response_model),
        )

    modelvis = predict_vis(
        vis,
        _upstream_output_["lsm"],
        gaintable.time.data,
        gaintable.soln_interval_slices,
        beams_factory,
        predictor=Predictor.get_predictor(
            predictor,
            configuration=vis.configuration,
            integration_time=float(vis.integration_time.data[0]),
        ),
    )

    central_beams = None
    normalised_vis = None
    normalised_modelvis = None
    if normalise_at_beam_centre and use_everybeam:
        central_beams = prediction_central_beams(
            gaintable,
            beams_factory,
        )
        # True normalises both; a string selects only one of them
        if normalise_at_beam_centre in (True, "vis"):
            normalised_vis = apply_gaintable_to_dataset(
                vis, central_beams, inverse=True
            )
        if normalise_at_beam_centre in (True, "modelvis"):
            normalised_modelvis = apply_gaintable_to_dataset(
                modelvis, central_beams, inverse=True
            )

    _upstream_output_["central_beams"] = central_beams
    _upstream_output_["beam_normalised_vis"] = normalised_vis
    _upstream_output_["beam_normalised_modelvis"] = normalised_modelvis

    _upstream_output_["modelvis"] = modelvis
    _upstream_output_["beams_factory"] = beams_factory
    _upstream_output_.increment_call_count("predict_vis")

    return _upstream_output_


predict_vis_stage = ConfigurableStage(name="predict_vis")(predict_visibilities)
