import logging
import math
import os
from typing import Annotated, Literal, Optional, Union

from pydantic import Field
from ska_sdp_piper.piper import CLIArgument, ConfigurableStage

from ..data_managers.chunking import (
    estimate_channels_per_chunk,
    get_cluster_spec,
)
from ..data_managers.gaintable import create_gaintable_from_msv4
from ..data_managers.msv4 import (
    DataGroup,
    MSReader,
    field_name_without_xradio_suffix,
)
from ..qa_metrics.repository.manifest_schema import ManifestSchema
from ..qa_metrics.repository.run_manifest import RunManifest
from ..scheduler import UpstreamOutput
from ..tagger import Tags

logger = logging.getLogger(__name__)


@ConfigurableStage(name="load_data")
@Tags.BROADCASTER
def load_data_stage(
    _upstream_output_,
    _qa_dir_,
    input_ms: Annotated[list[str], CLIArgument],
    export_qa_data: Annotated[bool, CLIArgument],
    field_id: Annotated[
        int,
        Field(
            description="""MSv2 inputs only: FIELD_ID to calibrate. Ignored
            for Processing Set inputs, which use field_name."""
        ),
    ] = 0,
    ddi_id: Annotated[
        int,
        Field(
            description="""MSv2 inputs only: DATA_DESC_ID to calibrate.
            Ignored for Processing Set inputs, which use spw_name."""
        ),
    ] = 0,
    field_name: Annotated[
        Optional[str],
        Field(
            description="""Processing Set inputs only: name of the field to
            calibrate. If None, each input must hold exactly one field.
            Ignored for MSv2 inputs, which use field_id."""
        ),
    ] = None,
    spw_name: Annotated[
        Optional[str],
        Field(
            description="""Processing Set inputs only: name of the spectral
            window to calibrate. If None, each input must hold exactly one
            spectral window. Ignored for MSv2 inputs, which use ddi_id."""
        ),
    ] = None,
    scan_intents: Annotated[
        Optional[list[str]],
        Field(
            description="""If set, only use data with one of these scan
            intents, e.g. ["CALIBRATE_BANDPASS#ON_SOURCE"]."""
        ),
    ] = None,
    data_group: Annotated[
        DataGroup,
        Field(
            description="""MSv4 data group to calibrate. MSv2 columns DATA,
            CORRECTED_DATA and MODEL_DATA convert to the data groups
            "base", "corrected" and "model"."""
        ),
    ] = "base",
    nchannels_per_chunk: Annotated[
        Union[int, Literal["auto"]],
        Field(
            description="""Number of frequency channels per chunk, used
            across the pipeline and when reading MSv2 inputs. If "auto",
            it is estimated from the visibility size and the threads and
            memory of the dask cluster."""
        ),
    ] = "auto",
) -> list[UpstreamOutput]:
    """
    Load visibilities as MSv4 datasets, one per input.

    The inputs are either MSv2 measurement sets or xradio
    Processing Sets, both read lazily in place. Each MSv2 is read as MSv4
    with xarray-ms, selecting a FIELD_ID and DATA_DESC_ID, with the chunks
    used across the pipeline. Processing Sets are read with xradio,
    selecting a field and spectral window by name.

    Each input yields one UpstreamOutput, holding a single field, spectral
    window and data group.

    Parameters
    ----------
    _upstream_output_: dict
        Output from the upstream stage
    _qa_dir_: str
        Directory path where the diagnostic QA outputs will be written.
    input_ms: CLIArgument
        Input MSv2 measurement sets or Processing Sets.
    export_qa_data: bool
        Record the run metadata of each input, shared by all of them, for
        the QA report. If False, no run metadata is created.
    field_id: int
        MSv2 inputs only: FIELD_ID to calibrate.
    ddi_id: int
        MSv2 inputs only: DATA_DESC_ID to calibrate.
    field_name: str, optional
        Processing Set inputs only: field to calibrate.
    spw_name: str, optional
        Processing Set inputs only: spectral window to calibrate.
    scan_intents: list of str, optional
        Only use data with one of these scan intents.
    data_group: str
        MSv4 data group to calibrate.
    nchannels_per_chunk: int | "auto"
        Number of frequency channels per chunk, used across the pipeline.

    Returns
    -------
    list of UpstreamOutput
        One per input, with the MSv4 node under ``vis``.

    Raises
    ------
    ValueError
        If the inputs mix MSv2 and Processing Sets, if two inputs share
        an output prefix, or if inputs of the same field have different
        antennas, polarizations or frequencies (see
        :class:`~..data_managers.msv4.MSReader`).
    """
    reader = MSReader(
        [os.path.realpath(path) for path in input_ms],
        field_id=field_id,
        ddi_id=ddi_id,
        field_name=field_name,
        spw_name=spw_name,
        scan_intents=scan_intents,
        data_group=data_group,
    )
    nodes = reader.read(
        _estimate_nchannels_per_chunk
        if nchannels_per_chunk == "auto"
        else nchannels_per_chunk
    )

    run_metadata = RunManifest(_qa_dir_) if export_qa_data else None
    upstream_outputs = []
    for ps, ms_xdt in zip(reader.inputs, nodes, strict=True):
        upstream_output = UpstreamOutput()
        upstream_output["ms_prefix"] = ps.prefix
        upstream_output["vis"] = ms_xdt
        upstream_output["gaintable"] = create_gaintable_from_msv4(
            ms_xdt, "full", "B"
        )
        upstream_output["central_beams"] = None
        upstream_output["beams_factory"] = None
        upstream_output["field_id"] = field_name_without_xradio_suffix(
            ms_xdt.field_name
        )
        upstream_output["calibration_purpose"] = "bandpass"
        upstream_output["input_ms"] = ps.path
        # Array reference of OSKAR TEC screens, None if not recorded
        upstream_output["array_centre"] = ps.array_centre
        if run_metadata is not None:
            _record_run_metadata(run_metadata, upstream_output)
        upstream_outputs.append(upstream_output)

    return upstream_outputs


def _record_run_metadata(
    run_metadata: RunManifest, upstream_output: UpstreamOutput
) -> None:
    """
    Record the metadata of an input in the run metadata: its path,
    stations, phase centre, timestamps and integration time.

    The run metadata is added to ``upstream_output``, for the next stages
    to record to.

    Parameters
    ----------
    run_metadata
        Run metadata, shared by all inputs of the run.
    upstream_output
        Loaded input, with its path, field ID, prefix and MSv4 node.
    """
    ms_xdt = upstream_output.vis
    field_id = upstream_output.field_id
    prefix = upstream_output.ms_prefix
    labels = ManifestSchema.METADATA_SUMMARY

    run_metadata.add_for_field(
        field_id, labels.MS, upstream_output.input_ms, prefix=prefix
    )
    run_metadata.add_for_field(
        field_id,
        labels.STATION_CONFIGURATION,
        {
            name: {"name": station, "position": position}
            for name, station, position in zip(
                ms_xdt.antenna_names.tolist(),
                ms_xdt.station_names.tolist(),
                ms_xdt.antenna_positions.tolist(),
                strict=True,
            )
        },
    )
    phase_centre = ms_xdt.phase_centre
    run_metadata.add_for_field(
        field_id,
        labels.PHASE_CENTRE,
        {
            "ra": float(phase_centre.ra.deg),
            "dec": float(phase_centre.dec.deg),
        },
    )
    # The QA report expects MJD seconds, not the Unix seconds of MSv4
    run_metadata.add_for_field(
        field_id,
        labels.TIMESTAMPS,
        ms_xdt.time_mjd_seconds.tolist(),
        prefix=prefix,
    )
    run_metadata.add_for_field(
        field_id,
        labels.INTEGRATION_TIME,
        ms_xdt.integration_time,
        prefix=prefix,
    )
    upstream_output["run_metadata"] = run_metadata


def _estimate_nchannels_per_chunk(vis_shape: tuple[int, ...]) -> int:
    """
    Estimate frequency channels per chunk for visibilities of shape
    (time, baseline, frequency, polarization) on the current dask cluster.
    """
    ntimes, nbaselines, nchannels, npols = vis_shape
    cluster_spec = get_cluster_spec()

    nchannels_per_chunk = estimate_channels_per_chunk(
        nchannels, ntimes * nbaselines * npols, cluster_spec
    )
    logger.info(
        "Auto chunking: %d channels per chunk (%d chunks) for %d channels "
        "on %d threads with %.2f MiB memory per thread",
        nchannels_per_chunk,
        math.ceil(nchannels / nchannels_per_chunk),
        nchannels,
        cluster_spec.total_threads,
        cluster_spec.memory_per_thread_bytes / 2**20,
    )

    return nchannels_per_chunk
