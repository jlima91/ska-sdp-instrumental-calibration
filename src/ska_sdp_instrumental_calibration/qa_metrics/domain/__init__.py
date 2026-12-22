"""
Domain objects of the QA report: the metadata and metrics of a field,
computed from its products.

They are plain data, built from arrays, counts and xarray tables already
read by :mod:`..service`, so they read no files and raise no run metadata
errors. The sections of the report are built from them.

``metadata``
    Metadata of a field: its files, observation parameters, stations and
    UV coverage.
``flagging_statistics``
    Flagging statistics of a field, before and after calibration.
``bandpass_fit``
    Fit metrics of the bandpass gains of a field, per station.
``cable_delays``
    X and Y cable delays of a field, per station.
``plots``
    A plot of the report and where it is saved, rather than a metric: shared
    by the view, which shows it, and the service, which draws it.
"""
