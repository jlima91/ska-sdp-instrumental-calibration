import pytest
from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.plots import (
    _run_plotter,
    draw_plots,
    draw_uv_plot,
)

PLOTS = "ska_sdp_instrumental_calibration.qa_metrics.service.plots"
PATH = "/qa/report/ms_a/plots/field_a/gain_flagging.png"


def _fail_for_missing_input(field_metadata, plots_dir):
    raise RunMetadataError("No gain fits recorded")


def _uv_coverage_plot(field_metadata, plots_dir):
    return [f"{plots_dir}/metadata_uv_coverage.png"]


def _buggy_plot(field_metadata, plots_dir):
    raise ZeroDivisionError("bug in the plot")


def test_should_draw_plot_to_its_path(field_metadata):
    plotter = Mock()

    _run_plotter(PATH, plotter, field_metadata)

    plotter.assert_called_once_with(field_metadata, PATH)


def test_should_log_plot_that_cannot_be_drawn_for_missing_input(
    field_metadata,
):
    error = RunMetadataError("No gain fits recorded")

    with patch(f"{PLOTS}.logger") as logger_mock:
        _run_plotter(PATH, Mock(side_effect=error), field_metadata)

    logger_mock.warning.assert_called_once_with(
        "Plot %s of field %s not drawn: %s", PATH, "field_a", error
    )
    logger_mock.exception.assert_not_called()


def test_should_log_bug_of_a_plot_with_its_traceback(field_metadata):
    with patch(f"{PLOTS}.logger") as logger_mock:
        _run_plotter(PATH, Mock(side_effect=ZeroDivisionError), field_metadata)

    logger_mock.exception.assert_called_once_with(
        "Plot %s of field %s not drawn", PATH, "field_a"
    )


@pytest.mark.parametrize("cpu_count, processes", [(8, 2), (1, 1)])
@patch(f"{PLOTS}.multiprocessing.Pool")
def test_should_draw_each_plot_in_a_process_up_to_cpu_count(
    pool_mock, field_metadata, cpu_count, processes
):
    plotter = Mock()

    with patch(f"{PLOTS}.os.cpu_count", return_value=cpu_count):
        draw_plots(
            field_metadata,
            [("plots/a.png", plotter), ("plots/b.png", plotter)],
            "/qa/report/ms_a",
        )

    pool = pool_mock.return_value.__enter__.return_value
    pool_mock.assert_called_once_with(processes=processes)
    pool.starmap.assert_called_once_with(
        _run_plotter,
        [
            ("/qa/report/ms_a/plots/a.png", plotter, field_metadata),
            ("/qa/report/ms_a/plots/b.png", plotter, field_metadata),
        ],
    )


def test_should_start_no_process_without_plots(field_metadata):
    with patch(f"{PLOTS}.multiprocessing.Pool") as pool_mock:
        draw_plots(field_metadata, [], "/qa/report/ms_a")

    pool_mock.assert_not_called()


def test_should_log_kinds_of_plot_that_cannot_be_drawn_together(
    field_metadata,
):
    with patch(f"{PLOTS}.logger") as logger_mock:
        plots = draw_uv_plot(
            field_metadata,
            [_fail_for_missing_input, _buggy_plot, _uv_coverage_plot],
            "/qa/report/ms_a",
        )

    assert plots == ["/qa/report/ms_a/plots/field_a/metadata_uv_coverage.png"]
    not_drawn = logger_mock.warning.call_args.args[2]
    assert "_fail_for_missing_input of field field_a: No gain fits" in (
        not_drawn
    )
    assert "ZeroDivisionError: bug in the plot" in not_drawn
