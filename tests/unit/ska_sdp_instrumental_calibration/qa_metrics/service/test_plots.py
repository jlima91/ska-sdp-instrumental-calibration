import pickle
from functools import partial

import pytest
from mock import Mock, patch

from ska_sdp_instrumental_calibration.qa_metrics.domain.plots import Plot
from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.plots import (
    _run_plotter,
    draw_plots,
    draw_uv_plot,
)

PLOTS = "ska_sdp_instrumental_calibration.qa_metrics.service.plots"
REPORT_FOLDER = "/qa/report/ms_a"
SRC = "plots/field_a/gain_flagging.png"
PATH = f"{REPORT_FOLDER}/{SRC}"


def _fail_for_missing_input(field_metadata, plots_dir):
    raise RunMetadataError("No gain fits recorded")


def _uv_coverage_plot(field_metadata, plots_dir):
    return [f"{plots_dir}/metadata_uv_coverage.png"]


def _buggy_plot(field_metadata, plots_dir):
    raise ZeroDivisionError("bug in the plot")


def _draw_plot(field_metadata, path):
    """A drawing of a module, as the drawings of the builders are"""


def test_should_draw_plot_to_its_path():
    draw = Mock()

    _run_plotter(Plot(REPORT_FOLDER, SRC, draw))

    draw.assert_called_once_with(PATH)


def test_should_log_plot_that_cannot_be_drawn_for_missing_input():
    error = RunMetadataError("No gain fits recorded")

    with patch(f"{PLOTS}.logger") as logger_mock:
        _run_plotter(Plot(REPORT_FOLDER, SRC, Mock(side_effect=error)))

    # The path names the field of the plot
    logger_mock.warning.assert_called_once_with(
        "Plot %s not drawn: %s", PATH, error
    )
    logger_mock.exception.assert_not_called()


def test_should_log_bug_of_a_plot_with_its_traceback():
    draw = Mock(side_effect=ZeroDivisionError)

    with patch(f"{PLOTS}.logger") as logger_mock:
        _run_plotter(Plot(REPORT_FOLDER, SRC, draw))

    logger_mock.exception.assert_called_once_with("Plot %s not drawn", PATH)


def test_should_send_plot_to_its_process(field_metadata):
    # The pool pickles each plot, with its drawing bound to its field, to
    # send it to its process
    plot = Plot(REPORT_FOLDER, SRC, partial(_draw_plot, field_metadata))

    sent = pickle.loads(pickle.dumps(plot))

    assert sent.path == PATH
    assert sent.draw.func is _draw_plot
    assert sent.draw.args[0].field_name == "field_a"


@pytest.mark.parametrize("allowed_cpus", [{0, 1, 2, 3}, {5}])
@patch(f"{PLOTS}.multiprocessing.Pool")
def test_should_draw_plots_in_a_process_per_cpu_of_the_process(
    pool_mock, allowed_cpus
):
    plots = [
        Plot("/qa/report/ms_a", "plots/field_a/a.png", Mock()),
        Plot("/qa/report/ms_b", "plots/field_b/b.png", Mock()),
    ]

    # The CPUs of the process, e.g. those SLURM allows, not of the node
    with patch(
        f"{PLOTS}.os.sched_getaffinity", return_value=allowed_cpus
    ) as affinity_mock, patch(f"{PLOTS}.os.cpu_count", return_value=128):
        draw_plots(plots)

    pool = pool_mock.return_value.__enter__.return_value
    affinity_mock.assert_called_once_with(0)
    pool_mock.assert_called_once_with(processes=len(allowed_cpus))
    pool.map.assert_called_once_with(_run_plotter, plots)


def test_should_start_no_process_without_plots():
    with patch(f"{PLOTS}.multiprocessing.Pool") as pool_mock:
        draw_plots([])

    pool_mock.assert_not_called()


def test_should_raise_error_of_plots_that_cannot_be_sent():
    # e.g. a drawing that cannot be pickled: _run_plotter never runs, so
    # the error is raised to the caller
    plots = [Plot(REPORT_FOLDER, SRC, Mock())]

    with patch(f"{PLOTS}.multiprocessing.Pool") as pool_mock:
        pool = pool_mock.return_value.__enter__.return_value
        pool.map.side_effect = TypeError("cannot pickle")
        with pytest.raises(TypeError, match="cannot pickle"):
            draw_plots(plots)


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
