"""
Log file of an INST run, written by piper to the QA directory of the run:
its path, looked up in the run metadata of a field, and its reader, which
reads it back for the QA report as its lines.
"""

from ..exceptions import RunMetadataError
from .field_metadata import FieldMetadata
from .manifest_schema import ManifestSchema


def get_inst_logs_path(field_metadata: FieldMetadata) -> str:
    """
    Get the log file of the run from the run metadata of a field.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field.

    Returns
    -------
    str
        Path of the log file of the run.

    Raises
    ------
    RunMetadataError
        If no log file is recorded for the field.
    """
    log_file = field_metadata.get_data_for(ManifestSchema.INST_LOGS.LOG_FILE)
    if not log_file:
        raise RunMetadataError(
            f"No log file recorded for field {field_metadata.field_name}"
        )
    return log_file


def read_inst_logs(log_file: str) -> list[str]:
    """
    Read the log file of the run.

    Parameters
    ----------
    log_file : str
        Path of the log file of the run.

    Returns
    -------
    list[str]
        Lines of the log file, without their line endings.

    Raises
    ------
    RunMetadataError
        If the log file is missing or cannot be read.
    """
    try:
        with open(log_file, "r", encoding="utf-8") as file:
            return file.read().splitlines()
    except FileNotFoundError as error:
        raise RunMetadataError(f"Log file {log_file} was not found") from error
    except (OSError, ValueError) as error:
        raise RunMetadataError(
            f"Log file {log_file} cannot be read: {error}"
        ) from error
