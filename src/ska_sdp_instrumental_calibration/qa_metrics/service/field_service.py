"""
Run metadata of each measurement set of each field, so each is reported
on its own.
"""

from ska_sdp_instrumental_calibration.qa_metrics.repository.metadata import (
    get_ms_prefixes,
)

from ..repository.field_metadata import FieldMetadata


def get_fields_per_ms(run_metadata) -> dict[str, FieldMetadata]:
    """
    Get the field metadata per MS prefix from the run metadata.

    Parameters
    ----------
    run_metadata : RunManifest
        Run metadata of the INST run.

    Returns
    -------
    dict[str, FieldMetadata]
        Field metadata of a single MS, see
        :meth:`..repository.field_metadata.FieldMetadata.select_ms_prefix`,
        keyed by MS prefix.
    """

    return {
        ms_prefix: field_metadata.select_ms_prefix(ms_prefix)
        for field_metadata in run_metadata
        for ms_prefix in get_ms_prefixes(field_metadata)
    }
