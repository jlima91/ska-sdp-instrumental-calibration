import numpy as np
import pytest
from mock import call, patch

from ska_sdp_instrumental_calibration.qa_metrics.controller.sections import (
    section_registry,
)
from ska_sdp_instrumental_calibration.qa_metrics.domain.bandpass_fit import (
    BandpassFitMetrics,
)
from ska_sdp_instrumental_calibration.qa_metrics.domain.metadata import (
    FileInformation,
    ObservationParameters,
    StationConfiguration,
)
from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.gaintable import (
    read_gaintable,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.bandpass_plots import (  # noqa: E501
    bandpass_all_stations_plot,
    bandpass_gain_amp_plot,
    bandpass_gain_phase_plot,
    bandpass_leakage_amp_plot,
    bandpass_leakage_phase_plot,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.delay_plots import (
    delay_gain_amp_plot,
    delay_gain_phase_plot,
    delay_leakage_amp_plot,
    delay_leakage_phase_plot,
    station_delays_plot,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.flagging_plots import (  # noqa: E501
    curve_fit_plot,
    gain_flagging_plot,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.sections import (
    BandpassFitSection,
    CableDelaysSection,
    ErrorSection,
    FlaggingStatisticsSection,
    InstLogsSection,
    MetadataSection,
)
from ska_sdp_instrumental_calibration.qa_metrics.view.tables import (
    CABLE_DELAYS_COLUMNS,
    FLAGGING_STATISTICS_COLUMNS,
    get_bandpass_fit_metrics_columns,
)

THRESHOLDS = {"phase_fit_threshold": 0.75, "gain_fit_threshold": 0.75}
REPORT_FOLDER = "/qa/report/ms_a"
BUILD_KWARGS = {"report_folder": REPORT_FOLDER, **THRESHOLDS}
CONTROLLER = "ska_sdp_instrumental_calibration.qa_metrics.controller.sections"
READ_GAINTABLE = (
    "ska_sdp_instrumental_calibration.qa_metrics.controller.sections"
    ".read_gaintable"
)
BANDPASS_FIT_QUALITY = (
    "ska_sdp_instrumental_calibration.qa_metrics.controller.sections"
    ".bandpass_fit_quality"
)
INITIAL_GAINTABLE = "/qa/dir/ms_a-bandpass_initialisation.h5parm"
LOG_FILE = "/qa/dir/ska_sdp_instrumental_calibration.log"
FLAGGING_GAINTABLE = "/qa/dir/ms_a-flag_gain.h5parm"
STATION_NAMES = {"station_a": "0", "station_b": "1"}
GAIN_FLAGGING_PLOTS = [
    ("plots/field_a/gain_flagging.png", gain_flagging_plot),
    ("plots/field_a/curve_fit_gain.png", curve_fit_plot),
]
DELAY_PLOTS = [
    ("plots/field_a/delay_station_delay.png", station_delays_plot),
    ("plots/field_a/delay-gain-phase-freq.png", delay_gain_phase_plot),
    ("plots/field_a/delay-gain-amp-freq.png", delay_gain_amp_plot),
    ("plots/field_a/delay-leakage-phase-freq.png", delay_leakage_phase_plot),
    ("plots/field_a/delay-leakage-amp-freq.png", delay_leakage_amp_plot),
]
BANDPASS_PLOTS = [
    (
        "plots/field_a/bandpass-all_station_amp_vs_freq.png",
        bandpass_all_stations_plot,
    ),
    ("plots/field_a/bandpass-gain-phase-freq.png", bandpass_gain_phase_plot),
    ("plots/field_a/bandpass-gain-amp-freq.png", bandpass_gain_amp_plot),
    (
        "plots/field_a/bandpass-leakage-phase-freq.png",
        bandpass_leakage_phase_plot,
    ),
    ("plots/field_a/bandpass-leakage-amp-freq.png", bandpass_leakage_amp_plot),
]


def _assert_plots(plots_section, title, expected, field_metadata):
    """
    Assert the plots of a section: ``(src, plotter)`` of each, drawn for
    the field. A drawing is a partial, equal only to itself, so its
    function and bound field are compared rather than the plot.
    """
    assert plots_section.title == title
    assert [
        (plot.report_folder, plot.src, plot.draw.func, plot.draw.args)
        for plot in plots_section.plots
    ] == [
        (REPORT_FOLDER, src, plotter, (field_metadata,))
        for src, plotter in expected
    ]


@pytest.fixture(autouse=True)
def metadata_plots():
    with patch(f"{CONTROLLER}.get_metadata_plots") as metadata:
        metadata.return_value = ["/qa/report/ms_a/plots/uv_coverage.png"]
        yield metadata


@patch(READ_GAINTABLE)
def test_should_get_metadata_section_of_a_field(
    read_gaintable_mock, field_metadata
):
    assert section_registry.build(
        MetadataSection, field_metadata, **BUILD_KWARGS
    ) == MetadataSection(
        file_information=FileInformation(
            input_ms=["/data/a.ms"], output_path="/qa/dir"
        ),
        observation_parameters=ObservationParameters(
            start_time=5.0,
            observation_length=30.0,
            integration_time=10.0,
            channels=64,
        ),
        # Stations as recorded by load_data
        station_configuration=StationConfiguration(STATION_NAMES),
        uv_coverage_plots=["plots/uv_coverage.png"],
    )
    # Stations are recorded by load_data: no gaintable is read
    read_gaintable_mock.assert_not_called()


def test_should_join_observation_parameters_of_all_ms_along_time(
    build_field_metadata,
):
    # MSs are not recorded in time order
    field_metadata = build_field_metadata(
        ms={"b": "/data/b.ms", "a": "/data/a.ms"},
        timestamps={"b": [40.0, 50.0], "a": [10.0, 20.0, 30.0]},
    )

    qa_metadata = section_registry.build(
        MetadataSection, field_metadata, **BUILD_KWARGS
    )

    assert qa_metadata.observation_parameters == ObservationParameters(
        start_time=5.0,
        observation_length=50.0,
        integration_time=10.0,
        channels=64,
    )
    assert qa_metadata.file_information.input_ms == [
        "/data/b.ms",
        "/data/a.ms",
    ]


def test_should_leave_channels_unset_if_not_recorded(build_field_metadata):
    # Missing channels must not stop the report; it shows them as unknown
    field_metadata = build_field_metadata(channels=None)

    qa_metadata = section_registry.build(
        MetadataSection, field_metadata, **BUILD_KWARGS
    )

    assert qa_metadata.observation_parameters.channels is None


def _assert_metadata_error_section(section, cause_match):
    """
    The section is the error section of the metadata summary of field_a,
    caused by a RunMetadataError matching cause_match
    """
    assert isinstance(section, ErrorSection)
    assert section.title == MetadataSection.title
    assert "field_a" in str(section.error)
    assert isinstance(section.error.__cause__, RunMetadataError)
    assert cause_match in str(section.error.__cause__)


@pytest.mark.parametrize(
    "not_recorded, cause",
    [
        # Each case misses exactly one of the required labels; channels
        # is optional, so it is recorded in every case
        ({"ms": None}, "QA metadata missing for field field_a"),
        ({"timestamps": None}, "No timestamps recorded for field field_a"),
        (
            {"integration_time": None},
            "No integration time recorded for field field_a",
        ),
        ({"stations": None}, "No stations recorded for field field_a"),
        (
            {
                "ms": None,
                "timestamps": None,
                "integration_time": None,
                "stations": None,
                "channels": None,
            },
            "QA metadata missing for field field_a",
        ),
    ],
)
@patch(READ_GAINTABLE)
def test_should_get_error_section_if_qa_metadata_is_missing(
    read_gaintable_mock, build_field_metadata, not_recorded, cause
):
    field_metadata = build_field_metadata(**not_recorded)

    section = section_registry.build(
        MetadataSection, field_metadata, **BUILD_KWARGS
    )

    _assert_metadata_error_section(section, cause_match=cause)
    read_gaintable_mock.assert_not_called()


@patch(READ_GAINTABLE)
def test_should_get_flagging_statistics_section_of_a_field(
    read_gaintable_mock,
    field_metadata,
    gaintable,
):
    # (time, antenna, frequency, polarization): 2 stations, 2 channels
    initial_gaintable = gaintable.isel(time=[0]).copy(deep=True)
    # station_b: 1 of its 2 channels cannot be solved before calibration
    initial_gaintable.CALPARAM_WEIGHT.data[0, 1, 0, :] = 0
    # station_a: 1 of its 4 parallel hand gains flagged after gain
    # flagging
    gaintable.CALPARAM_WEIGHT.data[0, 0, 0, 0] = 0
    read_gaintable_mock.side_effect = [
        initial_gaintable,
        gaintable.isel(time=[0]),
    ]

    section = section_registry.build(
        FlaggingStatisticsSection, field_metadata, **BUILD_KWARGS
    )

    assert section == FlaggingStatisticsSection(
        columns=FLAGGING_STATISTICS_COLUMNS,
        rows=[
            {
                "station": "0",
                "flagged_before": 0.0,
                "flagged_after": 25.0,
                "flagged_additional": 25.0,
            },
            {
                "station": "1",
                "flagged_before": 50.0,
                "flagged_after": 0.0,
                "flagged_additional": -50.0,
            },
        ],
        totals={"flagged_before": 25.0, "flagged_after": 12.5},
        # Compared by _assert_plots
        plots=section.plots,
    )
    _assert_plots(
        section.plots,
        "Gain Flagging Plots",
        GAIN_FLAGGING_PLOTS,
        field_metadata,
    )
    # Weights come from the initial bandpass and the gain flagging
    # gaintables; stations from the run metadata
    assert read_gaintable_mock.call_args_list == [
        call([INITIAL_GAINTABLE]),
        call([FLAGGING_GAINTABLE]),
    ]


def test_should_get_error_section_if_initial_gaintable_is_not_recorded(
    build_field_metadata, gaintable
):
    field_metadata = build_field_metadata(initial_bandpass_gaintable=None)

    # Read through the repository reader, which raises for no gaintable
    with patch(READ_GAINTABLE, wraps=read_gaintable) as read_gaintable_mock:
        section = section_registry.build(
            FlaggingStatisticsSection, field_metadata, **BUILD_KWARGS
        )

    assert isinstance(section, ErrorSection)
    assert section.title == FlaggingStatisticsSection.title
    assert "field_a" in str(section.error)
    assert str(section.error.__cause__) == "No gaintable recorded"
    read_gaintable_mock.assert_called_once_with([])


def test_should_get_error_section_if_flagging_gaintable_is_not_recorded(
    build_field_metadata, gaintable
):
    field_metadata = build_field_metadata(flagging_gaintable=None)

    # The initial gaintable is read from a mock; no gain flagging
    # gaintable is read through the repository reader, which raises
    with patch(READ_GAINTABLE) as read_gaintable_mock:
        read_gaintable_mock.side_effect = _first_then_reader(gaintable)
        section = section_registry.build(
            FlaggingStatisticsSection, field_metadata, **BUILD_KWARGS
        )

    assert isinstance(section, ErrorSection)
    assert section.title == FlaggingStatisticsSection.title
    assert "field_a" in str(section.error)
    assert str(section.error.__cause__) == "No gaintable recorded"
    assert read_gaintable_mock.call_args_list == [
        call([INITIAL_GAINTABLE]),
        call([]),
    ]


def test_should_get_error_section_if_flagging_gaintable_is_corrupt(
    h5parm_files, build_field_metadata, gaintable
):
    # End to end through the reader for the gain flagging gaintable: a
    # corrupt gaintable is a bad product, shown in the section rather than
    # failing the report. The initial gaintable is read from a mock
    h5parm_files["/qa/dir/corrupt.h5parm"] = OSError("file signature")
    field_metadata = build_field_metadata(
        flagging_gaintable={"ms_a": "/qa/dir/corrupt.h5parm"}
    )

    with patch(READ_GAINTABLE) as read_gaintable_mock:
        read_gaintable_mock.side_effect = _first_then_reader(gaintable)
        section = section_registry.build(
            FlaggingStatisticsSection, field_metadata, **BUILD_KWARGS
        )

    assert isinstance(section, ErrorSection)
    assert section.title == FlaggingStatisticsSection.title
    assert "cannot be read" in str(section.error.__cause__)


def _first_then_reader(first_gaintable):
    """
    Side effect of a read_gaintable mock: the first read returns
    ``first_gaintable``, the next go through the repository reader.
    """
    reads = iter([lambda paths: first_gaintable])

    def _read(paths):
        return next(reads, read_gaintable)(paths)

    return _read


def test_should_get_cable_delays_section_of_a_field(
    build_field_metadata, delaytable_paths
):
    # Three MSs: their delay tables are joined along time and each station
    # gets its median delay, unmoved by the badly solved scan of ms_c
    field_metadata = build_field_metadata(delaytable=delaytable_paths)

    section = section_registry.build(
        CableDelaysSection, field_metadata, **BUILD_KWARGS
    )

    assert section == CableDelaysSection(
        columns=CABLE_DELAYS_COLUMNS,
        rows=[
            {
                "station": "0",
                "x_delay": pytest.approx(20.0),
                "y_delay": pytest.approx(40.0),
            },
            {
                "station": "1",
                "x_delay": pytest.approx(40.0),
                "y_delay": pytest.approx(80.0),
            },
        ],
        # Compared by _assert_plots
        plots=section.plots,
    )
    _assert_plots(section.plots, "Delay Plots", DELAY_PLOTS, field_metadata)


def test_should_get_error_section_if_no_delaytable_is_recorded(
    build_field_metadata,
):
    field_metadata = build_field_metadata(delaytable=None)

    section = section_registry.build(
        CableDelaysSection, field_metadata, **BUILD_KWARGS
    )

    assert isinstance(section, ErrorSection)
    assert section.title == CableDelaysSection.title
    assert "field_a" in str(section.error)
    assert "No delay table recorded" in str(section.error.__cause__)


@patch(BANDPASS_FIT_QUALITY)
@patch(READ_GAINTABLE)
def test_should_get_bandpass_fit_section_of_a_field(
    read_gaintable_mock,
    bandpass_fit_quality_mock,
    build_field_metadata,
    gaintable,
):
    # The fit metrics are covered by their own tests: the section only has
    # to read the bandpass gaintables and lay the metrics out per station
    read_gaintable_mock.return_value = gaintable.sel(
        antenna_name=["station_a"]
    )
    bandpass_fit_quality_mock.return_value = BandpassFitMetrics(
        {
            "station_a": {
                "x_phase_fit_quality": 1.0,
                "y_phase_fit_quality": 0.9,
                "x_gains_fit_quality": 0.8,
                "y_gains_fit_quality": np.nan,
            }
        }
    )
    field_metadata = build_field_metadata(
        bandpass_gaintable={
            "ms_a": "/qa/dir/a.h5parm",
            "ms_b": "/qa/dir/b.h5parm",
        }
    )

    section = section_registry.build(
        BandpassFitSection, field_metadata, **BUILD_KWARGS
    )

    assert section == BandpassFitSection(
        columns=get_bandpass_fit_metrics_columns(0.75, 0.75),
        rows=[
            {
                "station": "0",
                "x_phase_fit_quality": 1.0,
                "y_phase_fit_quality": 0.9,
                "x_gains_fit_quality": 0.8,
                "y_gains_fit_quality": np.nan,
            },
            # Not in the gaintable: a row with only its ID and name
            {"station": "1"},
        ],
        # Compared by _assert_plots
        plots=section.plots,
    )
    _assert_plots(
        section.plots, "Bandpass Plots", BANDPASS_PLOTS, field_metadata
    )
    # The bandpass gaintables of all MSs are read as one
    read_gaintable_mock.assert_called_once_with(
        ["/qa/dir/a.h5parm", "/qa/dir/b.h5parm"]
    )
    bandpass_fit_quality_mock.assert_called_once_with(
        read_gaintable_mock.return_value
    )


@patch(BANDPASS_FIT_QUALITY)
@patch(READ_GAINTABLE)
def test_should_set_exit_status_if_a_station_fails_the_threshold(
    read_gaintable_mock, bandpass_fit_quality_mock, field_metadata, gaintable
):
    read_gaintable_mock.return_value = gaintable
    bandpass_fit_quality_mock.return_value = BandpassFitMetrics(
        {
            "station_a": {
                "x_phase_fit_quality": 0.5,
                "y_phase_fit_quality": 1.0,
                "x_gains_fit_quality": 1.0,
                "y_gains_fit_quality": 1.0,
            }
        }
    )

    section = section_registry.build(
        BandpassFitSection, field_metadata, **BUILD_KWARGS
    )

    assert section.exit_status == (
        "Station station_a fails the fit quality thresholds."
    )


def test_should_get_error_section_if_no_bandpass_gaintable_is_recorded(
    build_field_metadata,
):
    field_metadata = build_field_metadata(bandpass_gaintable=None)

    section = section_registry.build(
        BandpassFitSection, field_metadata, **BUILD_KWARGS
    )

    assert isinstance(section, ErrorSection)
    assert section.title == BandpassFitSection.title
    assert "field_a" in str(section.error)
    assert isinstance(section.error.__cause__, RunMetadataError)
    assert "No gaintable recorded" in str(section.error.__cause__)


def test_should_get_error_section_if_bandpass_gaintable_is_corrupt(
    h5parm_files, build_field_metadata
):
    h5parm_files["/qa/dir/corrupt.h5parm"] = OSError("file signature")
    field_metadata = build_field_metadata(
        bandpass_gaintable={"ms_a": "/qa/dir/corrupt.h5parm"}
    )

    section = section_registry.build(
        BandpassFitSection, field_metadata, **BUILD_KWARGS
    )

    assert isinstance(section, ErrorSection)
    assert section.title == BandpassFitSection.title
    assert "cannot be read" in str(section.error.__cause__)


@patch(BANDPASS_FIT_QUALITY)
@patch(READ_GAINTABLE)
def test_should_get_error_section_of_each_section_if_no_stations_are_recorded(
    read_gaintable_mock,
    bandpass_fit_quality_mock,
    build_field_metadata,
    gaintable,
    delaytable_paths,
):
    # Every product of every section is recorded and readable, only the
    # stations are not: each section shows them missing as an error
    # instead of failing the report of the field
    read_gaintable_mock.return_value = gaintable
    bandpass_fit_quality_mock.return_value = BandpassFitMetrics({})
    field_metadata = build_field_metadata(
        stations=None,
        delaytable={"ms_a": delaytable_paths["ms_a"]},
    )

    for section_type in (
        MetadataSection,
        FlaggingStatisticsSection,
        CableDelaysSection,
        BandpassFitSection,
    ):
        section = section_registry.build(
            section_type, field_metadata, **BUILD_KWARGS
        )

        assert isinstance(section, ErrorSection), section_type
        assert section.title == section_type.title
        assert "No stations recorded for field field_a" in str(
            section.error.__cause__
        )


@pytest.mark.parametrize(
    "section_type, not_recorded",
    [
        (FlaggingStatisticsSection, {"flagging_gaintable": None}),
        (CableDelaysSection, {"delaytable": None}),
        (BandpassFitSection, {"bandpass_gaintable": None}),
    ],
)
def test_should_draw_no_plots_if_section_cannot_be_built(
    section_type, not_recorded, build_field_metadata
):
    field_metadata = build_field_metadata(**not_recorded)

    section = section_registry.build(
        section_type, field_metadata, **BUILD_KWARGS
    )

    assert isinstance(section, ErrorSection)
    assert not hasattr(section, "plots")


def test_should_get_metadata_section_without_plots(field_metadata):
    section = section_registry.build(
        MetadataSection, field_metadata, **BUILD_KWARGS
    )

    assert not hasattr(section, "plots")


def test_should_get_inst_logs_section_of_a_field(field_metadata, text_files):
    text_files[LOG_FILE] = "first line\nsecond line\n"

    section = section_registry.build(
        InstLogsSection, field_metadata, **BUILD_KWARGS
    )

    assert section == InstLogsSection(["first line", "second line"])


def test_should_get_error_section_if_no_log_file_is_recorded(
    build_field_metadata,
):
    field_metadata = build_field_metadata(log_file=None)

    section = section_registry.build(
        InstLogsSection, field_metadata, **BUILD_KWARGS
    )

    assert isinstance(section, ErrorSection)
    assert section.title == InstLogsSection.title
    assert "field_a" in str(section.error)
    assert "No log file recorded" in str(section.error.__cause__)
