from ska_sdp_instrumental_calibration.qa_metrics.repository.manifest_schema import (  # noqa: E501
    ManifestSchema,
)
from ska_sdp_instrumental_calibration.qa_metrics.repository.run_manifest import (  # noqa: E501
    RunManifest,
)
from ska_sdp_instrumental_calibration.qa_metrics.service.field_service import (
    get_fields_per_ms,
)


def test_should_get_field_metadata_of_each_ms():
    run_metadata = RunManifest("qa_dir")
    for prefix in ["a", "b"]:
        run_metadata.add_for_field(
            "field_a",
            ManifestSchema.METADATA_SUMMARY.MS,
            f"{prefix}.ms",
            prefix=prefix,
        )

    fields_per_ms = get_fields_per_ms(run_metadata)

    assert list(fields_per_ms) == ["a", "b"]
    for prefix, field_metadata in fields_per_ms.items():
        assert field_metadata.field_name == "field_a"
        assert field_metadata.get_data_for(
            ManifestSchema.METADATA_SUMMARY.MS
        ) == {prefix: f"{prefix}.ms"}
