"""
Frozen Visibility (MSv2 datamodel) implementation of the predict_vis stage
and of run_solver, used only by the target calibration pipeline.

The instrumental calibration pipeline works on MSv4 datasets, and its
stages and xarray processors only support MSv4. Until the target
calibration pipeline is migrated, this module keeps the pre-migration
Visibility implementation unchanged, so that target results are not
affected. It shares the per-chunk numpy kernels, beams, telescope and sky
model with the MSv4 implementation, which all work in seconds since the MJD
epoch.

Delete this module once the target calibration pipeline is migrated to
MSv4.
"""

import logging
from typing import Annotated, Literal, Optional, Union

import dask.array as da
import numpy as np
import xarray as xr
from astropy.coordinates import SkyCoord
from pydantic import Field
from ska_sdp_datamodels.science_data_model.science_data_model import (
    ScienceDataModel,
)
from ska_sdp_datamodels.visibility import Visibility
from ska_sdp_func_python.calibration import apply_antenna_gains_to_visibility
from ska_sdp_piper.piper import CLIArgument

from ...data_managers.beams import BeamsFactory
from ...data_managers.schema.calibration_set import GainCalibrationSetXds
from ...data_managers.schema.polarization import pol_to_jones
from ...data_managers.sky_model import GlobalSkyModel, LocalSkyModel
from ...data_managers.telescope import Telescope
from ...numpy_processors.solvers import Solver
from ...xarray_processors._utils import (
    as_dask_scalar,
    unwrap_dask_scalar,
    with_chunks,
)
from ...xarray_processors.beams import prediction_central_beams
from ...xarray_processors.solver import (
    _run_solver_ufunc,
    _run_solver_ufunc_with_broadcast_frequency,
)

logger = logging.getLogger(__name__)


# Bridges between the Visibility layout (time, frequency, baseline,
# polarization) and the numpy kernels, frozen with this module
def _predict_vis_ufunc(
    uvw: np.ndarray,
    local_sky_model: np.ndarray | LocalSkyModel,
    frequency: np.ndarray,
    beams_factory: np.ndarray | BeamsFactory | None,
    station_rm: np.ndarray | None,
    polarisation: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
    phasecentre: SkyCoord,
    output_dtype: type = np.complex64,
) -> np.ndarray:
    """
    A helper function which bridges the gap between
    LocalSkyModel.create_vis and predict_vis_new functions

    :param uvw: (time, frequency, baseline_id, uvw_label)
    :param local_sky_model: LocalSkyModel, or 0-d object array wrapping it
    :param frequency: (frequency,)
    :param beams_factory: BeamsFactory or None, or 0-d object array
        wrapping it
    :param station_rm: (nant,) or None
    :param polarisation: (polarisation,)
    :param antenna1: (nant,)
    :param antenna2: (nant,)
    :param phasecentre
    :param output_dtype

    returns: (time, frequency, baseline_id, polarization)
    """
    # Need to remove extra frequency dimension from uvw
    uvw_shape = uvw.shape
    uvw = uvw.reshape(uvw_shape[0], *uvw_shape[2:])

    local_sky_model = unwrap_dask_scalar(local_sky_model)
    beams_factory = unwrap_dask_scalar(beams_factory)

    return local_sky_model.create_vis(
        uvw,
        frequency,
        polarisation,
        phasecentre,
        antenna1,
        antenna2,
        beams_factory,
        station_rm,
        output_dtype,
    ).transpose(
        0,
        2,
        1,
        3,  # time, frequency, baseline_id, polarization
    )


def _apply_gaintable_to_dataset_ufunc(
    vis: np.ndarray,
    gains: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
    inverse: np.ndarray = False,
):
    """
    A bridge function between apply_gaintable_to_dataset and
    apply_antenna_gains_to_visibility

    Parameters
    ----------
    vis: (time, frequency, baseline_id, polarization)
    gains: (antennas, npol) or (frequency, antennas, npol)
    antenna1: (baseline_id)
        Indices of the antenna1 in all baseline pairs
    antenna2: (baseline_id)
        Indices of the antenna2 in all baseline pairs
    inverse: bool
        Whether to inverse the gains before applying

    Returns
    -------
    np.ndarray of shape (time, frequency, baseline_id, polarization)
    """
    gains = pol_to_jones(gains)

    # Add frequency dimension at the start in case its dropped before
    if len(gains.shape) == 3:
        gains = gains[np.newaxis, ...]

    # Add time axis as it is dropped in apply_ufunc
    gains = gains[np.newaxis, ...]

    return apply_antenna_gains_to_visibility(
        vis.transpose(0, 2, 1, 3),
        gains.transpose(0, 2, 1, 3, 4),
        antenna1,
        antenna2,
        inverse,
    ).transpose(0, 2, 1, 3)


def predict_vis(
    vis: Visibility,
    gsm: GlobalSkyModel,
    soln_time: np.ndarray,
    soln_interval_slices: list[slice],
    beams_factory: Optional[BeamsFactory] = None,
    station_rm: Optional[xr.DataArray] = None,
) -> Visibility:
    """
    Predict visibilities from a Global Sky Model (Distributed).

    This function computes expected visibilities by evaluating the radio
    interferometry measurement equation. It uses a Global Sky Model (GSM) to
    generate local sky models for specific time steps and applies primary
    beam effects if a beam factory is provided.

    The prediction is distributed and chunked:

    1.  **Time:** Iterates over solution intervals defined by `soln_time` and
        `soln_interval_slices`.
    2.  **Frequency:** Handled via Dask chunking on the input visibility
        object.

    Parameters
    ----------
    vis
        The template visibility dataset. Its structure (time, frequency,
        baselines, UVW coordinates) determines the grid for the prediction.
    gsm
        The sky model source. The method `get_local_sky_model` is called for
        each solution time to retrieve sources above the horizon.
    soln_time
        Array of timestamps (float, seconds) representing the center of each
        solution interval.
    soln_interval_slices
        A list of slice objects. Each slice corresponds to a timestamp in
        `soln_time` and selects the range of time indices in `vis` that fall
        within that interval.
    beams_factory
        Factory to generate antenna primary beams. If None, the sky model is
        assumed to be multiplied by unity (no beam attenuation).
    station_rm
        Station-based Rotation Measures (RM) for ionospheric Faraday rotation
        simulation. If provided, it is passed to the prediction kernel.

    Returns
    -------
        A new Visibility object containing the predicted data in the `vis`
        variable. Metadata and coordinates are preserved from the input `vis`.

    Raises
    ------
    AssertionError
        If the number of solution times does not match the number of interval
        slices.
    """
    assert len(soln_interval_slices) == len(soln_time), (
        "lengths of soln_interval_slices and soln_time do not match"
    )

    common_input_args = []
    common_input_core_dims = []

    input_kwargs = dict(
        polarisation=vis.polarisation,
        antenna1=vis.antenna1,
        antenna2=vis.antenna2,
        phasecentre=vis.phasecentre,
        output_dtype=vis.vis.dtype,
    )

    # Process frequency
    # Convert frequency to a chunked dask array
    frequency_xdr = xr.DataArray(vis.frequency, name="frequency_xdr").pipe(
        with_chunks, vis.chunksizes
    )
    common_input_args.append(frequency_xdr)
    common_input_core_dims.append([])

    # Process beams_factory
    # Wrap it as a single graph key, so that it is tokenized and
    # transferred once, instead of being embedded in every task.
    # Always passed positionally (even if None) to keep argument order.
    common_input_args.append(
        as_dask_scalar(beams_factory, name="beams_factory")
    )
    common_input_core_dims.append([])

    # Process station_rm
    if station_rm is not None:
        # Ensure that it is not chunked across any dim
        # It can still be a dask array

        if isinstance(station_rm, da.Array):
            # "id" is a coordinate from Configuration dataset
            station_rm = xr.DataArray(
                station_rm, coords={"id": np.arange(len(station_rm))}
            )
        station_rm = station_rm.chunk(-1)
        common_input_args.append(station_rm)
        common_input_core_dims.append(list(station_rm.dims))

    else:
        input_kwargs["station_rm"] = None

    # Call predict ufunc, once per solution interval
    predicted_across_soln_time = []
    for idx, slc in enumerate(soln_interval_slices):
        local_sky_model = gsm.get_local_sky_model(
            soln_time[idx], vis.configuration.location
        )

        predicted_per_soln_time: xr.DataArray = xr.apply_ufunc(
            _predict_vis_ufunc,
            vis.uvw.isel(time=slc),
            as_dask_scalar(local_sky_model, name="local_sky_model"),
            *common_input_args,
            input_core_dims=[
                ["baselineid", "spatial"],
                [],
                *common_input_core_dims,
            ],
            output_core_dims=[
                ["baselineid", "polarisation"],
            ],
            dask="parallelized",
            output_dtypes=[vis.vis.dtype],
            dask_gufunc_kwargs=dict(
                output_sizes={
                    "baselineid": vis.baselineid.size,
                    "polarisation": vis.polarisation.size,
                }
            ),
            kwargs=input_kwargs,
        )
        predicted_per_soln_time = predicted_per_soln_time.transpose(
            "time", "baselineid", "frequency", "polarisation"
        )
        predicted_across_soln_time.append(predicted_per_soln_time)

    predicted: xr.DataArray = xr.concat(predicted_across_soln_time, dim="time")

    predicted = predicted.assign_attrs(vis.vis.attrs)

    return vis.assign({"vis": predicted})


def apply_gaintable_to_dataset(
    vis: Visibility,
    gaintable: GainCalibrationSetXds,
    inverse=False,
) -> Visibility:
    """
    Apply calibration gains from a GainCalibrationSetXds to a Visibility
    dataset.

    This function modifies visibility data by applying antenna-based Jones
    matrices. It supports both calibration (removing instrumental effects by
    applying inverse gains) and corruption (simulating instrumental effects
    by applying forward gains).

    The function handles different Jones matrix types:

    - Type 'B' (Bandpass): Gains match the visibility frequency resolution.
    - Type 'T' or 'G': Frequency-independent gains are broadcast across all
      visibility channels.

    Operations are performed per solution interval. The function iterates over
    time slices defined in the gaintable, applying the corresponding gain
    solution to the matching block of visibilities using
    :py:func:`xarray.apply_ufunc` for parallel processing.

    Parameters
    ----------
    vis : Visibility
        The input visibility dataset containing observed data.
    gaintable : GainCalibrationSetXds
        The calibration solutions (Jones matrices) to apply. Must contain
        valid `soln_interval_slices` mapping gain times to visibility times.
    inverse : bool, optional
        If True, apply the inverse of the gains (calibrate).
        If False, apply the gains directly (corrupt/simulate).
        Default is False.

    Returns
    -------
    Visibility
        A new Visibility object containing the modified visibility data
        ('vis' variable updated) with attributes preserved.

    Raises
    ------
    AssertionError
        If Jones type is not 'B' and the gaintable has more than one
        frequency channel.
    """
    gains = gaintable.CALPARAM_GAIN
    if gaintable.jones_type == "B":
        # solution frequency same as vis frequency
        # chunking just to be sure that they match
        gains = gains.chunk({"frequency": vis.chunksizes["frequency"]})
    else:  # jones_type == T or G
        assert gains.frequency.size == 1, "Gaintable frequency "
        "must either match to visibility frequency, or must be of size 1"
        # Remove frequency dimension for apply_ufunc to work properly
        gains = gains.isel(frequency=0, drop=True)

    soln_interval_slices = gaintable.soln_interval_slices

    applied: xr.DataArray = xr.concat(
        [
            xr.apply_ufunc(
                _apply_gaintable_to_dataset_ufunc,
                vis.vis.isel(time=slc),
                gains.isel(time=idx, drop=True),
                input_core_dims=[
                    ["baselineid", "polarisation"],
                    ["antenna_name", "polarization"],
                ],
                output_core_dims=[
                    ["baselineid", "polarisation"],
                ],
                dask="parallelized",
                output_dtypes=[vis.vis.dtype],
                dask_gufunc_kwargs=dict(
                    output_sizes={
                        "baselineid": vis.baselineid.size,
                        "polarisation": vis.polarisation.size,
                    }
                ),
                kwargs={
                    "antenna1": vis.antenna1,
                    "antenna2": vis.antenna2,
                    "inverse": inverse,
                },
            ).transpose("time", "baselineid", "frequency", "polarisation")
            for idx, slc in enumerate(soln_interval_slices)
        ],
        dim="time",
    )

    applied = applied.assign_attrs(vis.vis.attrs)
    return vis.assign({"vis": applied})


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
    )

    central_beams = None
    normalised_vis = None
    normalised_modelvis = None
    if normalise_at_beam_centre and use_everybeam:
        # Double precision, as before the migration, to keep target results
        central_beams = prediction_central_beams(
            gaintable,
            beams_factory,
            dtype=np.complex128,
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


def run_solver(
    vis: Visibility,
    modelvis: Visibility,
    gaintable: GainCalibrationSetXds,
    solver: Solver,
) -> GainCalibrationSetXds:
    """
    A function used for distributing the ``solver.solve()`` function
    call across solution intervals of gaintable, and across the chunks
    of visibility.

    Parameters
    ----------
    vis
        Visibility dataset containing observed data. If its backed by a dask
        array, then it can be chunked in time and frequency axis.
    modelvis
        Visibility dataset containing model data, having similar shape,
        dtype and chunksizes as ``vis``
    gaintable
        GainCalibrationSetXds containing initial solutions.
    solver
        An instance of solver, whose ``.solve()``
        method will be called, wrapped in :py:func:`xarray.apply_ufunc`
        for distributions across dask chunks

    Returns
    -------
        A new gaintable
    """

    vis_chunks_per_solution = {"time": -1}
    gaintable = gaintable.rename(time="solution_time")
    soln_interval_slices = gaintable.soln_interval_slices
    output_dtypes = [
        gaintable.CALPARAM_GAIN.dtype,
        gaintable.CALPARAM_WEIGHT.dtype,
        gaintable.CALPARAM_RESIDUAL.dtype,
    ]

    if gaintable.jones_type == "B":
        assert gaintable.frequency.size == vis.frequency.size, (
            "For gaintable of type B, gaintable frequency size "
            "must match visibility frequency size"
        )
        # Chunk the gaintable such that it matches
        # visibility chunks across frequency dimension
        if vis_freq_chunks := vis.chunksizes.get("frequency", None):
            gaintable = gaintable.chunk(frequency=vis_freq_chunks)

        solver_ufunc = _run_solver_ufunc_with_broadcast_frequency
        vis_core_dims = ["time", "baselineid", "polarisation"]
        gain_core_dims = [
            "solution_time",
            "antenna_name",
            "polarization",
        ]
        residual_core_dims = [
            "solution_time",
            "polarization",
        ]
    else:  # jones_type == T or G
        assert gaintable.frequency.size == 1, (
            "For gaintable of type T or G, "
            "gaintable frequency must be of size 1"
        )
        gaintable = gaintable.rename(frequency="solution_frequency")
        # Need to pass full frequency to process single solution
        vis_chunks_per_solution["frequency"] = -1
        solver_ufunc = _run_solver_ufunc
        vis_core_dims = ["time", "baselineid", "frequency", "polarisation"]
        gain_core_dims = [
            "solution_time",
            "antenna_name",
            "solution_frequency",
            "polarization",
        ]
        residual_core_dims = [
            "solution_time",
            "solution_frequency",
            "polarization",
        ]

    gaintable_across_solutions = []
    for idx, slc in enumerate(soln_interval_slices):
        vis_per_solution = vis.isel(time=slc).chunk(vis_chunks_per_solution)
        modelvis_per_solution = modelvis.isel(time=slc).chunk(
            vis_chunks_per_solution
        )
        template_gaintable = gaintable.isel(
            solution_time=[idx]
        )  # Select index but keep dimension
        gain, weight, residual = xr.apply_ufunc(
            solver_ufunc,
            vis_per_solution.vis,
            vis_per_solution.flags,
            vis_per_solution.weight,
            modelvis_per_solution.vis,
            modelvis_per_solution.flags,
            template_gaintable.CALPARAM_GAIN,
            template_gaintable.CALPARAM_WEIGHT,
            template_gaintable.CALPARAM_RESIDUAL,
            input_core_dims=[
                vis_core_dims,
                vis_core_dims,
                vis_core_dims,
                vis_core_dims,
                vis_core_dims,
                gain_core_dims,
                gain_core_dims,
                residual_core_dims,
            ],
            output_core_dims=[
                gain_core_dims,
                gain_core_dims,
                residual_core_dims,
            ],
            dask="parallelized",
            output_dtypes=output_dtypes,
            kwargs={
                "antenna1": vis.antenna1.data,
                "antenna2": vis.antenna2.data,
                "solver": solver,
            },
        )
        gaintable_per_solution = template_gaintable.assign(
            CALPARAM_GAIN=gain.transpose(
                *template_gaintable.CALPARAM_GAIN.dims
            ),
            CALPARAM_WEIGHT=weight.transpose(
                *template_gaintable.CALPARAM_WEIGHT.dims
            ),
            CALPARAM_RESIDUAL=residual.transpose(
                *template_gaintable.CALPARAM_RESIDUAL.dims
            ),
        )
        gaintable_across_solutions.append(gaintable_per_solution)

    combined_gaintable: GainCalibrationSetXds = xr.concat(
        gaintable_across_solutions, dim="solution_time"
    )

    combined_gaintable = combined_gaintable.rename(solution_time="time")

    if "solution_frequency" in combined_gaintable.dims:
        combined_gaintable = combined_gaintable.rename(
            solution_frequency="frequency"
        )

    return combined_gaintable
