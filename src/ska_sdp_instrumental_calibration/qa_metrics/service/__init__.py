"""
Services of the QA report: the computation of the metrics of its sections
from products read by :mod:`..repository`, and the export of the QA
products derived during a run. Files are read and written only through
:mod:`..repository`.

``field_service``
    Splits the run metadata into the metadata of each measurement set of
    each field, reported on its own.
``metadata_summary``
    Computes the observation parameters of a field from the timestamps
    of its measurement sets, and gets the metadata its sections need.
``uv_coverage``
    Computes the UV coverage of a field.
``flagging_statistics``
    Computes the flagging statistics of a field by comparing the flags of
    its initial bandpass gaintables with those of its gain flagging
    gaintables.
``bandpass_fit``
    Computes the phase and gain amplitude fit quality of each station of
    a field from its bandpass gaintables.
``cable_delays``
    Computes the cable delays of a field from its delay tables.
``plots``
    Draws the plots of each measurement set of a section to
    the plots directory of their report, logging the plots that cannot be
    drawn.
``metadata_plots``, ``flagging_plots``, ``bandpass_plots``, ``delay_plots``
    Draw the plots of each section of a field.
``plotting``
    The INST plot code the plot services draw with.
"""
