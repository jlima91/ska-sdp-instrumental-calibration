"""
Metadata of a field recorded by load_data: its stations, their positions,
its measurement sets, their timestamps and integration times, its number
of channels and its phase centre, looked up in its run metadata.
"""

from ..domain.metadata import FileInformation, StationConfiguration
from .field_metadata import FieldMetadata
from .manifest_schema import ManifestSchema, PhaseCentre


def get_station_configuration(
    field_metadata: FieldMetadata,
) -> StationConfiguration | None:
    """
    Get the stations of a field from its run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its stations as recorded by
        load_data: MS station ID keyed by MS station name, in
        configuration order.

    Returns
    -------
    StationConfiguration or None
        Stations of the field, or None if not recorded.
    """
    stations = field_metadata.get_data_for(
        ManifestSchema.METADATA_SUMMARY.STATION_CONFIGURATION
    )
    if not stations:
        return None
    stations = {key: value["name"] for key, value in stations.items()}
    return StationConfiguration(stations)


def get_ms_prefixes(
    field_metadata: FieldMetadata,
) -> list[str]:
    """
    Get the MS prefixes of a field from its run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its measurement sets.

    Returns
    -------
    list[str]
        MS prefixes of the field. Empty if no measurement set is
        recorded.
    """
    input_ms = field_metadata.get_data_for(ManifestSchema.METADATA_SUMMARY.MS)
    if not input_ms:
        return []
    return list(input_ms.keys())


def get_station_xyz(
    field_metadata: FieldMetadata,
) -> dict[str, list[float]]:
    """
    Get the station positions of a field from its run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its station positions as recorded
        by load_data.

    Returns
    -------
    dict[str, list[float]] or None
        ECEF xyz position, in metres, keyed by MS station name, or None if
        not recorded.
    """
    positions = field_metadata.get_data_for(
        ManifestSchema.METADATA_SUMMARY.STATION_CONFIGURATION
    )
    if not positions:
        return None
    stations = {key: value["position"] for key, value in positions.items()}
    return stations


def get_file_information(
    field_metadata: FieldMetadata,
) -> FileInformation | None:
    """
    Get the files of a field from its run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its measurement sets.

    Returns
    -------
    FileInformation or None
        Measurement sets of the field and QA directory of the run, or None
        if no measurement set is recorded.
    """
    input_ms = field_metadata.get_data_for(ManifestSchema.METADATA_SUMMARY.MS)

    if not input_ms:
        return None
    return FileInformation(
        input_ms=list(input_ms.values()), output_path=field_metadata.qa_dir
    )


def get_timestamps(
    field_metadata: FieldMetadata,
) -> list[list[float]] | None:
    """
    Get the timestamps of the measurement sets of a field from its run
    metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the timestamps of each of its
        measurement sets as recorded by load_data.

    Returns
    -------
    list[list[float]] or None
        Timestamps of each measurement set of the field, in MJD seconds,
        in any order, or None if not recorded.
    """
    timestamps = field_metadata.get_data_for(
        ManifestSchema.METADATA_SUMMARY.TIMESTAMPS
    )
    if not timestamps:
        return None
    return list(timestamps.values())


def get_integration_times(field_metadata: FieldMetadata) -> list[float] | None:
    """
    Get the integration time of each measurement set of a field from its
    run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the integration time of each of its
        measurement sets as recorded by load_data.

    Returns
    -------
    list[float] or None
        Integration time of each measurement set of the field, in seconds,
        or None if not recorded.
    """
    integration_times = field_metadata.get_data_for(
        ManifestSchema.METADATA_SUMMARY.INTEGRATION_TIME
    )
    if not integration_times:
        return None
    return list(integration_times.values())


def get_channels(field_metadata: FieldMetadata) -> int | None:
    """
    Get the number of frequency channels of a field from its run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with, optionally, its number of
        channels as recorded by load_data.

    Returns
    -------
    int or None
        Number of channels, or None if not recorded: the report shows it
        as unknown rather than failing the section.
    """
    return field_metadata.get_data_for(
        ManifestSchema.METADATA_SUMMARY.CHANNELS
    )


def get_phase_centre(field_metadata: FieldMetadata) -> PhaseCentre | None:
    """
    Get the phase centre of a field from its run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its phase centre as recorded by
        load_data.

    Returns
    -------
    PhaseCentre or None
        Right ascension ``ra`` and declination ``dec``, in degrees, or
        None if not recorded.
    """
    return field_metadata.get_data_for(
        ManifestSchema.METADATA_SUMMARY.PHASE_CENTRE
    )
