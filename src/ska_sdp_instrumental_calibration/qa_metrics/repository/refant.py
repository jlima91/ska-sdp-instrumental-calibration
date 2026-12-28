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
    Get the reference antenna of the delay stage from the run metadata of
    a field, ``ManifestSchema.DELAY.REFANT``.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field.

    Returns
    -------
    int or None
        Index of the reference station, or None if not recorded.
    """
    return field_metadata.get_data_for(ManifestSchema.DELAY.REFANT)


def get_bandpass_refant(
    field_metadata: FieldMetadata,
) -> int:
    """
    Get the reference antenna of the bandpass stage from the run metadata
    of a field, ``ManifestSchema.BANDPASS.REFANT``.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field.

    Returns
    -------
    int or None
        Index of the reference station, or None if not recorded.
    """
    return field_metadata.get_data_for(ManifestSchema.BANDPASS.REFANT)
