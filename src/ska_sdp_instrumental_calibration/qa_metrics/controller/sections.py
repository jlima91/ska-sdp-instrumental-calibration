"""
Controller of a field's QA report sections: the builders of the report,
registered on a :class:`.section_registry.SectionRegistry`.

``section_registry``, the module's SectionRegistry, is the entry point:
``section_registry.build(SectionType, field_metadata)`` runs the builder of
that type and shows a run metadata error as an error section, so a
missing or unreadable product leaves an error in its section instead of
failing the report.

Each builder looks up the paths of the products it needs in the run
metadata and reads them with :mod:`..repository` (e.g.
:mod:`..repository.delaytable`), computes the metrics with
:mod:`..service` (e.g. :mod:`..service.cable_delays`), and returns its
section from :mod:`..view`. To add a section, put the lookup and reader
of a new product in a module of :mod:`..repository`, its metrics in a
module of :mod:`..service`, then write a ``<name>_section`` builder here
and decorate it with ``@section_registry(<SectionType>)``.

The builders are public, though only called through
``section_registry.build``: the decorator registers them, so nothing calls
them by name, and private ones would look unused. Call them through
``section_registry.build``, which shows their run metadata errors as error
sections.
"""

import os
from functools import partial

from ..domain.plots import Plot
from ..repository.delaytable import get_delaytable_paths, read_delaytable
from ..repository.field_metadata import FieldMetadata
from ..repository.gaintable import (
    get_bandpass_gaintable_paths,
    get_flagging_gaintable_paths,
    get_initial_bandpass_gaintable_paths,
    read_gaintable,
)
from ..repository.inst_logs import get_inst_logs_path, read_inst_logs
from ..service.bandpass_fit import bandpass_fit_quality, check_for_threshold
from ..service.bandpass_plots import (
    bandpass_all_stations_plot,
    bandpass_gain_amp_plot,
    bandpass_gain_phase_plot,
    bandpass_leakage_amp_plot,
    bandpass_leakage_phase_plot,
)
from ..service.cable_delays import get_cable_delays
from ..service.delay_plots import (
    delay_gain_amp_plot,
    delay_gain_phase_plot,
    delay_leakage_amp_plot,
    delay_leakage_phase_plot,
    station_delays_plot,
)
from ..service.flagging_plots import curve_fit_plot, gain_flagging_plot
from ..service.flagging_statistics import get_flagged_from_gaintable
from ..service.metadata_plots import get_metadata_plots
from ..service.metadata_summary import (
    get_channels,
    get_file_information,
    get_integration_time,
    get_observation_parameters,
    get_station_configuration,
    get_timestamps,
)
from ..service.plots import get_plot_dir
from ..view.sections import (
    BandpassFitSection,
    CableDelaysSection,
    FlaggingStatisticsSection,
    InstLogsSection,
    MetadataSection,
    PlotsSection,
)
from ..view.tables import (
    CABLE_DELAYS_COLUMNS,
    FLAGGING_STATISTICS_COLUMNS,
    build_station_rows,
    get_bandpass_fit_metrics_columns,
)
from .section_registry import SectionRegistry

section_registry = SectionRegistry()


@section_registry(FlaggingStatisticsSection)
def flagging_statistics_section(
    field_metadata: FieldMetadata, *, report_folder: str, **kwargs
) -> FlaggingStatisticsSection:
    """
    Build the flagging statistics section of a field.

    One row per station with the percentage of its gain solutions that
    cannot be solved before calibration, from the initial bandpass
    gaintables of its measurement sets, and that are flagged after gain
    flagging, from their gain flagging gaintables, and the totals over all
    stations. The stations are those recorded in the run metadata.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its stations, the initial bandpass
        and gain flagging gaintables of its measurement sets, and what the
        gain flagging plots need.
    report_folder : str
        Report folder of the measurement set, the gain flagging plots are
        saved in.
    **kwargs
        Other keyword arguments of the report, ignored.

    Returns
    -------
    FlaggingStatisticsSection
        Flagging statistics of the field, with its gain flagging plots.

    Raises
    ------
    RunMetadataError
        If the stations are not recorded, or the initial bandpass or the
        gain flagging gaintables are not recorded, were not produced or
        cannot be read.
    """
    initial_gaintable = read_gaintable(
        get_initial_bandpass_gaintable_paths(field_metadata)
    )
    flagging_gaintable = read_gaintable(
        get_flagging_gaintable_paths(field_metadata)
    )
    station_configuration = get_station_configuration(field_metadata)

    flagging_statistics = get_flagged_from_gaintable(
        initial_gaintable, flagging_gaintable
    )
    plots_dir = os.path.relpath(
        get_plot_dir(report_folder, field_metadata), report_folder
    )

    return FlaggingStatisticsSection(
        columns=FLAGGING_STATISTICS_COLUMNS,
        rows=build_station_rows(
            station_configuration,
            flagging_statistics,
        ),
        totals=flagging_statistics.totals,
        plots=PlotsSection(
            "Gain Flagging Plots",
            [
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "gain_flagging.png"),
                    partial(gain_flagging_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "curve_fit_gain.png"),
                    partial(curve_fit_plot, field_metadata),
                ),
            ],
        ),
    )


@section_registry(MetadataSection)
def metadata_section(
    field_metadata: FieldMetadata, *, report_folder: str, **kwargs
) -> MetadataSection:
    """
    Build the metadata summary section of a field.

    The observation spans the timestamps of all measurement sets. The
    files, timestamps, integration time, channels and stations are read
    from the run metadata of the field.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its measurement sets, their
        timestamps and integration time, its stations, optionally its
        channels.
    report_folder : str
        Report folder of the measurement set; the metadata plots are
        saved in its plots directory.
    **kwargs
        Other keyword arguments of the report, ignored.

    Returns
    -------
    MetadataSection
        File information, observation parameters and stations of the
        field, with its UV coverage plot.

    Raises
    ------
    RunMetadataError
        If the measurement sets, timestamps, integration time or stations
        are not recorded.
    """

    return MetadataSection(
        file_information=get_file_information(field_metadata),
        observation_parameters=get_observation_parameters(
            get_timestamps(field_metadata),
            get_integration_time(field_metadata),
            get_channels(field_metadata),
        ),
        station_configuration=get_station_configuration(field_metadata),
        uv_coverage_plots=[
            os.path.relpath(plot, report_folder)
            for plot in get_metadata_plots(field_metadata, report_folder)
        ],
    )


@section_registry(CableDelaysSection)
def cable_delays_section(
    field_metadata: FieldMetadata, *, report_folder: str, **kwargs
) -> CableDelaysSection:
    """
    Build the cable delays section of a field.

    One row per station with its median X and Y delay, in nanoseconds,
    over the delay tables of its measurement sets, concatenated along
    time. The stations are those recorded in the run metadata; a station
    missing from the delay tables gets a row with only its ID.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its stations and the delay table
        of each of its measurement sets, and what the delay plots need.
    report_folder : str
        Report folder of the measurement set, the delay plots are saved
        in.
    **kwargs
        Other keyword arguments of the report, ignored.

    Returns
    -------
    CableDelaysSection
        Cable delays of the field, with its delay plots.

    Raises
    ------
    RunMetadataError
        If no delay table is recorded, one was not produced or cannot be
        read, the delay tables do not have the same stations, or the
        stations are not recorded.
    """
    delaytable = read_delaytable(get_delaytable_paths(field_metadata))
    cable_delays = get_cable_delays(delaytable)
    plots_dir = os.path.relpath(
        get_plot_dir(report_folder, field_metadata), report_folder
    )

    return CableDelaysSection(
        columns=CABLE_DELAYS_COLUMNS,
        rows=build_station_rows(
            get_station_configuration(field_metadata),
            cable_delays,
        ),
        plots=PlotsSection(
            "Delay Plots",
            [
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "delay_station_delay.png"),
                    partial(station_delays_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "delay-gain-phase-freq.png"),
                    partial(delay_gain_phase_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "delay-gain-amp-freq.png"),
                    partial(delay_gain_amp_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "delay-leakage-phase-freq.png"),
                    partial(delay_leakage_phase_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "delay-leakage-amp-freq.png"),
                    partial(delay_leakage_amp_plot, field_metadata),
                ),
            ],
        ),
    )


@section_registry(BandpassFitSection)
def bandpass_fit_section(
    field_metadata: FieldMetadata,
    *,
    phase_fit_threshold,
    gain_fit_threshold,
    report_folder: str,
    **kwargs,
) -> BandpassFitSection:
    """
    Build the bandpass fit section of a field.

    One row per station with the phase and gain amplitude fit quality in
    X and Y polarisation, over the bandpass gaintables of its measurement
    sets, concatenated along time. The stations are those recorded in the
    run metadata; a station missing from the gaintables gets a row with
    only its ID. See :func:`..service.bandpass_fit.bandpass_fit_quality`.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with its stations and the bandpass
        gaintable of each of its measurement sets.
    phase_fit_threshold : float
        Phase fit quality below which a station fails QA.
    gain_fit_threshold : float
        Gain amplitude fit quality below which a station fails QA.
    report_folder : str
        Report folder of the measurement set, the bandpass plots are saved
        in.
    **kwargs
        Other keyword arguments of the report, ignored.

    Returns
    -------
    BandpassFitSection
        Bandpass fit metrics of the field, with its bandpass plots, and
        an exit status if a station fails a threshold.

    Raises
    ------
    RunMetadataError
        If no bandpass gaintable is recorded, one was not produced or
        cannot be read, the gaintables do not have the same stations and
        channels, or the stations are not recorded.
    """
    gaintable = read_gaintable(get_bandpass_gaintable_paths(field_metadata))
    bandpass_fit = bandpass_fit_quality(gaintable)
    plots_dir = os.path.relpath(
        get_plot_dir(report_folder, field_metadata), report_folder
    )
    exit_status = None
    try:
        check_for_threshold(
            bandpass_fit, phase_fit_threshold, gain_fit_threshold
        )
    except ValueError as e:
        exit_status = str(e)

    return BandpassFitSection(
        columns=get_bandpass_fit_metrics_columns(
            phase_fit_threshold, gain_fit_threshold
        ),
        rows=build_station_rows(
            get_station_configuration(field_metadata),
            bandpass_fit,
        ),
        plots=PlotsSection(
            "Bandpass Plots",
            [
                Plot(
                    report_folder,
                    os.path.join(
                        plots_dir, "bandpass-all_station_amp_vs_freq.png"
                    ),
                    partial(bandpass_all_stations_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "bandpass-gain-phase-freq.png"),
                    partial(bandpass_gain_phase_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "bandpass-gain-amp-freq.png"),
                    partial(bandpass_gain_amp_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "bandpass-leakage-phase-freq.png"),
                    partial(bandpass_leakage_phase_plot, field_metadata),
                ),
                Plot(
                    report_folder,
                    os.path.join(plots_dir, "bandpass-leakage-amp-freq.png"),
                    partial(bandpass_leakage_amp_plot, field_metadata),
                ),
            ],
        ),
        exit_status=exit_status,
    )


@section_registry(InstLogsSection)
def inst_logs_section(
    field_metadata: FieldMetadata, **kwargs
) -> InstLogsSection:
    """
    Build the INST logs section of a field: the log file of the run, the
    same for every field.

    Parameters
    ----------
    field_metadata : FieldMetadata
        Run metadata of the field, with the log file of the run.
    **kwargs
        Keyword arguments of the report, ignored.

    Returns
    -------
    InstLogsSection
        Lines of the log file of the run.

    Raises
    ------
    RunMetadataError
        If the log file is not recorded, or is missing or cannot be read.
    """
    return InstLogsSection(read_inst_logs(get_inst_logs_path(field_metadata)))
