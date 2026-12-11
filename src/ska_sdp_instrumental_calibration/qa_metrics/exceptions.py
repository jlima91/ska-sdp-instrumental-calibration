"""
Exceptions of the QA metrics package.
"""

__all__ = ["RunMetadataError", "QAReportException"]


class RunMetadataError(Exception):
    """
    Run metadata of an INST run cannot be written or loaded: missing,
    malformed or incomplete.
    """


class QAReportException(Exception):
    """
    A section of the QA metric report cannot be built. Shown in the report
    in place of the section, by ``sections/error_template.html``.

    Parameters
    ----------
    message : str
        What could not be built.
    cause : BaseException, optional
        Error it was caused by, shown as "Caused by" in the report.
    """

    def __init__(self, message: str, cause: BaseException | None = None):
        super().__init__(message)
        # Same chaining as "raise ... from cause", for an error that is
        # shown in the report instead of being raised
        self.__cause__ = cause


class QAValidationError(QAReportException):
    """
    A field fails QA: a section of its report has an exit status, e.g. a
    station below a bandpass fit quality threshold. Raised by
    :func:`.controller.report.generate_qa_metric` once every report is
    written, with the exit statuses of all failing fields.
    """
