import json
import logging

import dask.array as da
import pytest
from mock import MagicMock, call, patch

from ska_sdp_instrumental_calibration.scheduler.scheduler import (
    InstrumentalDaskRunner,
    UpstreamOutput,
    delayed,
)
from ska_sdp_instrumental_calibration.tagger import Tags


@patch("ska_sdp_instrumental_calibration.scheduler.scheduler.task_manager")
@patch("ska_sdp_instrumental_calibration.scheduler.scheduler.DeferredTask")
def test_delayed_wrapper(deferred_mock, task_manager_mock):
    func = MagicMock(name="func")
    res = delayed(func)("arg1", "arg2", key="kwarg")

    deferred_mock.assert_called_once_with(func, "arg1", "arg2", key="kwarg")
    task_manager_mock.register.assert_called_once_with(
        deferred_mock.return_value
    )

    assert res == deferred_mock.return_value


class TestUpstreamOutput:
    def test_should_return_manage_stage_count(self):
        upstream_output = UpstreamOutput()

        assert upstream_output.get_call_count("stage1") == 0
        upstream_output.increment_call_count("stage1")
        assert upstream_output.get_call_count("stage1") == 1
        upstream_output.increment_call_count("stage1")
        assert upstream_output.get_call_count("stage1") == 2

        assert upstream_output.get_call_count("stage2") == 0
        upstream_output.increment_call_count("stage2")
        assert upstream_output.get_call_count("stage2") == 1
        upstream_output.increment_call_count("stage2")
        assert upstream_output.get_call_count("stage2") == 2

    def test_set_and_get_item(self):
        upstream_output = UpstreamOutput()
        upstream_output["foo"] = 123
        assert upstream_output["foo"] == 123

    def test_getitem_raises_attribute_error(self):
        upstream_output = UpstreamOutput()
        with pytest.raises(AttributeError):
            _ = upstream_output["missing"]

    def test_getattr_returns_value(self):
        upstream_output = UpstreamOutput()
        upstream_output["bar"] = "baz"
        assert upstream_output.bar == "baz"

    def test_getattr_raises_attribute_error(self):
        upstream_output = UpstreamOutput()
        with pytest.raises(AttributeError):
            _ = upstream_output.missing

    def test_contains(self):
        upstream_output = UpstreamOutput()
        upstream_output["x"] = 1
        assert "x" in upstream_output
        assert "y" not in upstream_output

    @patch(
        "ska_sdp_instrumental_calibration.scheduler.scheduler"
        ".multiply_gaintables"
    )
    def test_build_calibration_table(self, multiply_mock):
        upstream_output = UpstreamOutput()
        delay_gaintable = MagicMock(name="delay")
        gaintable = MagicMock(name="gaintable")
        flux_gaintable = MagicMock(name="flux")

        upstream_output["gaintable"] = gaintable

        assert upstream_output.calibration_table == gaintable

        upstream_output["delay"] = delay_gaintable
        upstream_output["flux"] = flux_gaintable

        upstream_output.add_calibration_table("delay")
        upstream_output.add_calibration_table("flux")
        upstream_output.add_calibration_table("gaintable")

        assert upstream_output.calibration_table == multiply_mock.return_value
        multiply_mock.assert_has_calls(
            [
                call(delay_gaintable, flux_gaintable),
                call(multiply_mock.return_value, gaintable),
            ]
        )


class TestInstrumentalDaskRunner:
    @patch("ska_sdp_instrumental_calibration.scheduler.scheduler.task_manager")
    def test_should_compute_tasks_on_execute(self, mock_task_manager):
        pipeline = MagicMock(name="pipeline")

        dummy_stage = MagicMock()
        dummy_stage.name = "stage1"
        pipeline.executable_stages = [dummy_stage]

        scheduler = InstrumentalDaskRunner(_pipeline_=pipeline)
        scheduler.execute()

        # Check persist called for both stages
        mock_task_manager.compute.assert_called_once()

    @patch(
        "ska_sdp_instrumental_calibration.scheduler.scheduler"
        ".task_manager.compute"
    )
    def test_should_link_logs_and_tasks_of_stages_to_their_ms(
        self, compute_mock, tmp_path, caplog
    ):
        @Tags.BROADCASTER
        def load(_):
            outputs = [UpstreamOutput(), UpstreamOutput()]
            for index, output in enumerate(outputs):
                output["ms_prefix"] = f"ms_{index}"
                output["vis"] = da.ones(4) * index
            return outputs

        def solve(output):
            logging.getLogger("stage").warning("solving")
            output["gains"] = output.vis + 1
            return output

        pipeline = MagicMock(name="pipeline", qa_dir=str(tmp_path))
        pipeline.executable_stages = [
            MagicMock(side_effect=stage, stage_definition=stage)
            for stage in (load, solve)
        ]

        InstrumentalDaskRunner(_pipeline_=pipeline).execute()

        tags = [r.tags for r in caplog.records if r.message == "solving"]
        assert tags == ["ms:ms_0", "ms:ms_1"]

        task_map = json.loads((tmp_path / "task_map.json").read_text())
        gains = [(da.ones(4) * index + 1).name for index in range(2)]
        assert [task_map[name] for name in gains] == ["ms_0", "ms_1"]
        compute_mock.assert_called_once()

    def test_should_not_write_task_map_without_ms_prefixes(self, tmp_path):
        pipeline = MagicMock(name="pipeline", qa_dir=str(tmp_path))
        pipeline.executable_stages = [
            MagicMock(side_effect=lambda output: output)
        ]

        InstrumentalDaskRunner(_pipeline_=pipeline).execute()

        assert not list(tmp_path.iterdir())

    @pytest.mark.skip(reason="Need to implement")
    def test_should_broadcast_and_aggregate(self): ...
