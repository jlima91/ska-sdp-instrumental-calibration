import json
from pathlib import Path

import pytest
from mock import patch

from ska_sdp_instrumental_calibration.qa_metrics.exceptions import (
    RunMetadataError,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.field_metadata import (  # noqa: E501
    FieldMetadata,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.manifest_schema import (  # noqa: E501
    ManifestSchema,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.run_manifest import (  # noqa: E501
    RunManifest,
)


def test_should_return_none_for_label_without_data():
    field_metadata = FieldMetadata("field", "qa_dir")

    assert (
        field_metadata.get_data_for(ManifestSchema.METADATA_SUMMARY.MS) is None
    )
    assert (
        field_metadata.get_data_for(ManifestSchema.BANDPASS.GAINTABLE) is None
    )


def test_should_delegate_storing_and_loading_to_the_label():
    field_metadata = FieldMetadata("field", "qa_dir")
    label = ManifestSchema.BANDPASS.GAINTABLE

    with patch.object(
        type(label), "store", autospec=True
    ) as store_mock, patch.object(
        type(label), "load", autospec=True, return_value={"a": "a.h5"}
    ) as load_mock:
        field_metadata.add_data_for(label, "a.h5", prefix="a")
        data = field_metadata.get_data_for(label)

    store_mock.assert_called_once_with(
        label, field_metadata.sections["bandpass"], "a.h5", prefix="a"
    )
    load_mock.assert_called_once_with(
        label, field_metadata.sections["bandpass"], prefix=None
    )
    assert data == {"a": "a.h5"}


def test_should_store_data_in_the_shape_of_each_label_level():
    field_metadata = FieldMetadata("field", "qa_dir")

    field_metadata.add_data_for(ManifestSchema.METADATA_SUMMARY.CHANNELS, 32)
    field_metadata.add_data_for(ManifestSchema.METADATA_SUMMARY.CHANNELS, 64)
    field_metadata.add_data_for(
        ManifestSchema.METADATA_SUMMARY.MS, "a.ms", prefix="a"
    )
    field_metadata.add_data_for(
        ManifestSchema.METADATA_SUMMARY.MS, "b.ms", prefix="b"
    )
    field_metadata.add_data_for(
        ManifestSchema.BANDPASS.GAINTABLE, "a.h5", prefix="a"
    )
    field_metadata.add_data_for(
        ManifestSchema.BANDPASS.GAINTABLE, "a_1.h5", prefix="a"
    )

    assert field_metadata.sections == {
        "metadata_summary": {
            "channels": 64,
            "MS": {"a": "a.ms", "b": "b.ms"},
        },
        # A stage run twice on one MS keeps only its last write
        "bandpass": {"gaintable": {"a": "a_1.h5"}},
    }


def test_should_raise_label_errors_through_add_data_for():
    field_metadata = FieldMetadata("field", "qa_dir")

    with pytest.raises(RunMetadataError, match="needs a prefix"):
        field_metadata.add_data_for(ManifestSchema.BANDPASS.GAINTABLE, "a.h5")

    with pytest.raises(RunMetadataError, match="expects str"):
        # A Path is not JSON serialisable: passed on purpose to check the
        # label rejects it at runtime
        field_metadata.add_data_for(
            ManifestSchema.METADATA_SUMMARY.MS,
            Path("a.ms"),  # pyright: ignore[reportArgumentType]
            prefix="a",
        )


def test_should_select_field_metadata_of_one_ms_prefix():
    field_metadata = FieldMetadata("field", "qa_dir")
    field_metadata.add_data_for(
        ManifestSchema.METADATA_SUMMARY.MS, "a.ms", prefix="a"
    )
    field_metadata.add_data_for(
        ManifestSchema.METADATA_SUMMARY.MS, "b.ms", prefix="b"
    )
    field_metadata.add_data_for(ManifestSchema.METADATA_SUMMARY.CHANNELS, 64)

    selected = field_metadata.select_ms_prefix("a")

    # Data of other MSs is left out; data of the field is kept
    assert selected.field_name == "field"
    assert selected.qa_dir == "qa_dir"
    assert selected.sections == {
        "metadata_summary": {"MS": {"a": "a.ms"}, "channels": 64}
    }


def test_should_store_path_like_qa_dir_as_str():
    field_metadata = FieldMetadata("field", Path("qa_dir"))

    assert field_metadata.qa_dir == "qa_dir"


def test_should_convert_field_metadata_to_dict():
    field_metadata = FieldMetadata("field", "qa_dir")
    field_metadata.add_data_for(
        ManifestSchema.METADATA_SUMMARY.MS, "a.ms", prefix="a"
    )

    assert field_metadata.to_dict() == {
        "qa_dir": "qa_dir",
        "field_name": "field",
        "sections": {"metadata_summary": {"MS": {"a": "a.ms"}}},
    }


def test_should_create_field_metadata_from_its_dict():
    field_metadata = FieldMetadata("field", "qa_dir")
    field_metadata.add_data_for(
        ManifestSchema.METADATA_SUMMARY.MS, "a.ms", prefix="a"
    )

    assert (
        FieldMetadata(**field_metadata.to_dict()).to_dict()
        == field_metadata.to_dict()
    )


def test_should_record_data_per_field():
    run_metadata = RunManifest("qa_dir")

    run_metadata.add_for_field(
        "field_a", ManifestSchema.METADATA_SUMMARY.MS, "a.ms", prefix="a"
    )
    run_metadata.add_for_field(
        "field_b", ManifestSchema.METADATA_SUMMARY.MS, "b.ms", prefix="b"
    )
    run_metadata.add_for_field(
        "field_a", ManifestSchema.BANDPASS.GAINTABLE, "a.h5", prefix="a"
    )

    field_a = run_metadata.field_metadata["field_a"]
    field_b = run_metadata.field_metadata["field_b"]
    assert field_a.field_name == "field_a"
    assert field_a.qa_dir == "qa_dir"
    assert field_a.get_data_for(ManifestSchema.METADATA_SUMMARY.MS) == {
        "a": "a.ms"
    }
    assert field_a.get_data_for(ManifestSchema.BANDPASS.GAINTABLE) == {
        "a": "a.h5"
    }
    assert field_b.get_data_for(ManifestSchema.METADATA_SUMMARY.MS) == {
        "b": "b.ms"
    }
    assert [metadata.field_name for metadata in run_metadata] == [
        "field_a",
        "field_b",
    ]


def test_should_write_run_metadata_to_json(tmp_path):
    run_metadata = RunManifest(str(tmp_path))
    run_metadata.add_for_field(
        "field", ManifestSchema.METADATA_SUMMARY.MS, "a.ms", prefix="a"
    )

    run_metadata.to_json()

    with open(tmp_path / "run_metadata.json", encoding="utf-8") as f:
        assert json.load(f) == {
            "field": {
                "qa_dir": str(tmp_path),
                "field_name": "field",
                "sections": {"metadata_summary": {"MS": {"a": "a.ms"}}},
            }
        }


def test_should_read_run_metadata_written_to_json(tmp_path):
    run_metadata = RunManifest(tmp_path)
    run_metadata.add_for_field(
        "field_a", ManifestSchema.METADATA_SUMMARY.CHANNELS, 64
    )
    run_metadata.add_for_field(
        "field_a", ManifestSchema.METADATA_SUMMARY.MS, "a.ms", prefix="a"
    )
    run_metadata.add_for_field(
        "field_b", ManifestSchema.BANDPASS.GAINTABLE, "b.h5", prefix="b"
    )
    run_metadata.to_json()

    read_metadata = RunManifest.initialize(tmp_path)

    assert read_metadata.qa_dir == tmp_path
    assert {
        name: metadata.to_dict()
        for name, metadata in read_metadata.field_metadata.items()
    } == {
        name: metadata.to_dict()
        for name, metadata in run_metadata.field_metadata.items()
    }
    field_a = read_metadata.field_metadata["field_a"]
    field_b = read_metadata.field_metadata["field_b"]
    assert field_a.get_data_for(ManifestSchema.METADATA_SUMMARY.CHANNELS) == 64
    assert field_a.get_data_for(ManifestSchema.METADATA_SUMMARY.MS) == {
        "a": "a.ms"
    }
    assert field_b.get_data_for(ManifestSchema.BANDPASS.GAINTABLE) == {
        "b": "b.h5"
    }


def test_should_raise_if_no_run_metadata_to_read(tmp_path):
    with pytest.raises(RunMetadataError, match="No run metadata"):
        RunManifest.initialize(tmp_path)
