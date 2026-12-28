"""
QA metrics of an INST run: the QA metric HTML report of each measurement
set of each field, generated from the run metadata by
:func:`generate_qa_metric`.
"""

from .controller.report import generate_qa_metric

__all__ = [
    "generate_qa_metric",
]
