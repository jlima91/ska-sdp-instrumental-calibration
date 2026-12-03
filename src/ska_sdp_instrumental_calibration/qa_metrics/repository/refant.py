"""
Reference antenna of a calibration stage, looked up in the run metadata of
a field, e.g. ``ManifestSchema.DELAY.REFANT``.
"""

from .field_metadata import FieldMetadata
from .manifest_schema import ManifestSchema


def get_delay_refant(
    field_metadata: FieldMetadata,
) -> int:
    """
    Get the reference antenna of a calibration stage from the run metadata
    of a field.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field.
    refant : QASectionLabel
        Reference antenna label of the stage, e.g.
        ``ManifestSchema.DELAY.REFANT``.

    Returns
    -------
    int
        Index of the reference station.

    Raises
    ------
    RunMetadataError
        If the reference antenna is not recorded for the field.
    """
    return field_metadata.get_data_for(ManifestSchema.DELAY.REFANT)


def get_bandpass_refant(
    field_metadata: FieldMetadata,
) -> int:
    """
    Get the reference antenna of a calibration stage from the run metadata
    of a field.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field.
    refant : QASectionLabel
        Reference antenna label of the stage, e.g.
        ``ManifestSchema.DELAY.REFANT``.

    Returns
    -------
    int
        Index of the reference station.

    Raises
    ------
    RunMetadataError
        If the reference antenna is not recorded for the field.
    """
    return field_metadata.get_data_for(ManifestSchema.BANDPASS.REFANT)
