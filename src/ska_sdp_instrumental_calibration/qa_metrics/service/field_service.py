from ska_sdp_instrumental_calibration.qa_metrics.repository.metadata import (
    get_ms_prefixes,
)

from ..repository.field_metadata import FieldMetadata


def get_fields_per_ms(run_metadata) -> list[FieldMetadata]:
    """
    Get the field metadata per MS prefix from the run metadata.

    Parameters
    ----------
    run_metadata
        Run metadata of the INST run.

    Returns
    -------
    list[FieldMetadata]
        List of FieldMetadata instances, each corresponding to a single MS.
    """

    return {
        ms_prefix: field_metadata.select_ms_prefix(ms_prefix)
        for field_metadata in run_metadata
        for ms_prefix in get_ms_prefixes(field_metadata)
    }
