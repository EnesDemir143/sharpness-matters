"""Synthetic checks for the per-cohort audit record (P 4.7 / M 15.18).

All manifests are tiny in-memory frames (plus a CSV written under ``tmp_path`` only
to exercise the SHA-256 binding). No dataset, no network, no training.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from sharpness_matters.ptx.corrected import data_checks


def normal_frame() -> pd.DataFrame:
    """4 images, 3 patients (p1 twice), 2/2 labels, two folds."""
    return pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "patient_id": ["p1", "p1", "p2", "p3"],
            "label": [1, 0, 1, 0],
            "fold": [0, 0, 1, 1],
        }
    )


def test_normal_cohort_counts_identity_and_manifest_hash(tmp_path):
    frame = normal_frame()
    manifest_path = tmp_path / "E1.csv"
    frame.to_csv(manifest_path, index=False)

    record = data_checks.cohort_audit_record(
        "E1",
        frame,
        manifest_path=manifest_path,
        code_commit="abc1234",
        as_of="2026-12-03",
    )

    assert record["cohort"] == "E1"
    assert record["identity"]["patient_id_present"] is True
    assert record["identity"]["image_equals_patient_assumption"] is False
    assert record["identity"]["source"] == "manifest column 'patient_id'"
    counts = record["counts"]
    assert counts["rows"] == 4
    assert counts["images"] == 4
    assert counts["patients"] == 3
    assert counts["max_images_per_patient"] == 2
    assert counts["labels"] == {
        "positive": 2,
        "negative": 2,
        "missing": 0,
        "other": 0,
    }
    assert counts["splits"] == {"0": 2, "1": 2}

    assert (
        record["checks"]["duplicate_image_ids"]["status"]
        == data_checks.AUDIT_RESULT_NONE
    )
    assert (
        record["checks"]["cross_split_patient_overlap"]["status"]
        == data_checks.AUDIT_RESULT_NONE
    )
    # Not supplied => unverified with a reason, never "no overlap".
    assert (
        record["checks"]["image_copy"]["status"]
        == data_checks.AUDIT_RESULT_UNVERIFIED
    )
    assert record["checks"]["image_copy"]["reason"]
    assert (
        record["checks"]["pretraining_overlap"]["status"]
        == data_checks.AUDIT_RESULT_UNVERIFIED
    )
    assert "dev_e1_patient_overlap" not in record["checks"]

    assert record["manifest"]["sha256"] == hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()
    assert record["provenance"]["date"] == "2026-12-03"
    assert record["provenance"]["code_commit"] == "abc1234"


def test_duplicate_image_id_is_found_and_counted():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "a", "b"],
            "patient_id": ["p1", "p2", "p3"],
            "label": [1, 1, 0],
            "fold": [0, 0, 1],
        }
    )
    record = data_checks.cohort_audit_record("E2", frame)

    duplicates = record["checks"]["duplicate_image_ids"]
    assert duplicates["status"] == data_checks.AUDIT_RESULT_FOUND
    assert duplicates["n"] == 1
    assert duplicates["ids"] == ["a"]
    assert record["counts"]["rows"] == 3
    assert record["counts"]["images"] == 2


def test_missing_label_is_counted_separately_from_classes():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "patient_id": ["p1", "p2", "p3"],
            "label": [1, None, 0],
            "fold": [0, 0, 1],
        }
    )
    record = data_checks.cohort_audit_record("E3", frame)

    assert record["counts"]["labels"] == {
        "positive": 1,
        "negative": 1,
        "missing": 1,
        "other": 0,
    }
    assert record["missing"]["rows_without_label"] == 1


def test_single_image_per_case_cohort():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "patient_id": ["p1", "p2", "p3"],
            "label": [1, 0, 1],
            "fold": [0, 0, 1],
        }
    )
    record = data_checks.cohort_audit_record("E4-XAI", frame)

    counts = record["counts"]
    assert counts["images"] == 3
    assert counts["patients"] == 3
    assert counts["max_images_per_patient"] == 1
    assert (
        record["checks"]["cross_split_patient_overlap"]["status"]
        == data_checks.AUDIT_RESULT_NONE
    )


def test_without_patient_column_patient_checks_are_unverified():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "label": [1, 0],
            "fold": [0, 1],
        }
    )
    record = data_checks.cohort_audit_record("E2", frame)

    assert record["identity"]["patient_id_present"] is False
    assert record["identity"]["source"] is None
    assert record["counts"]["patients"] is None
    assert record["counts"]["max_images_per_patient"] is None
    assert "patient_id" in record["missing"]["fields"]

    cross_split = record["checks"]["cross_split_patient_overlap"]
    assert cross_split["status"] == data_checks.AUDIT_RESULT_UNVERIFIED
    assert "patient identifier" in cross_split["reason"]


def test_patient_column_present_but_all_null_is_unverified_and_counted():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "patient_id": [None, None],
            "label": [1, 0],
            "fold": [0, 1],
        }
    )
    record = data_checks.cohort_audit_record("E2", frame)

    assert record["identity"]["patient_id_present"] is False
    assert "patient_id" not in record["missing"]["fields"]
    assert record["missing"]["rows_without_patient_id"] == 2
    assert (
        record["checks"]["cross_split_patient_overlap"]["status"]
        == data_checks.AUDIT_RESULT_UNVERIFIED
    )


def test_dev_e1_overlap_lists_shared_patients():
    frame = normal_frame()
    record = data_checks.cohort_audit_record(
        "E1",
        frame,
        patient_overlap_with=["p1", "p9"],
        patient_overlap_cohort="Geliştirme",
    )

    overlap = record["checks"]["dev_e1_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_FOUND
    assert overlap["n"] == 1
    assert overlap["ids"] == ["p1"]
    assert overlap["cohort"] == "Geliştirme"


def test_dev_e1_overlap_matches_int_cohort_and_str_peer_ids():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "patient_id": [12, 12],
            "label": [1, 0],
            "fold": [0, 1],
        }
    )
    record = data_checks.cohort_audit_record(
        "E1", frame, patient_overlap_with=["12", "99"]
    )
    overlap = record["checks"]["dev_e1_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_FOUND
    assert overlap["n"] == 1
    assert overlap["ids"] == ["12"]


def test_dev_e1_overlap_matches_str_cohort_and_int_peer_ids():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "patient_id": ["12", "12"],
            "label": [1, 0],
            "fold": [0, 1],
        }
    )
    record = data_checks.cohort_audit_record(
        "E1", frame, patient_overlap_with=[12, 99]
    )
    overlap = record["checks"]["dev_e1_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_FOUND
    assert overlap["n"] == 1
    assert overlap["ids"] == ["12"]


def test_float_patient_ids_from_csv_with_nan_still_match(tmp_path):
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "patient_id": [12, 12, 13, None],
            "label": [1, 0, 1, 0],
            "fold": [0, 1, 1, 1],
        }
    )
    path = tmp_path / "E1.csv"
    frame.to_csv(path, index=False)
    # Plain read (no dtype=str): the NaN forces float64, so 12 -> 12.0.
    loaded = pd.read_csv(path)
    assert loaded["patient_id"].dtype.kind == "f"

    record = data_checks.cohort_audit_record(
        "E1",
        loaded,
        manifest_path=path,
        patient_overlap_with=["12", "99"],
    )
    assert record["counts"]["patients"] == 2
    assert record["counts"]["max_images_per_patient"] == 2
    assert record["missing"]["rows_without_patient_id"] == 1

    overlap = record["checks"]["dev_e1_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_FOUND
    assert overlap["ids"] == ["12"]

    cross_split = record["checks"]["cross_split_patient_overlap"]
    assert cross_split["status"] == data_checks.AUDIT_RESULT_FOUND
    assert cross_split["ids"] == ["12"]


def test_cross_split_patient_overlap_is_found():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "patient_id": ["p1", "p1", "p2", "p3"],
            "label": [1, 0, 1, 0],
            "fold": [0, 1, 0, 1],
        }
    )
    record = data_checks.cohort_audit_record("E1", frame)

    overlap = record["checks"]["cross_split_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_FOUND
    assert overlap["n"] == 1
    assert overlap["ids"] == ["p1"]


def test_supplied_check_results_pass_through_and_are_validated():
    frame = normal_frame()
    copy_result = {
        "status": data_checks.AUDIT_RESULT_FOUND,
        "n": 2,
        "ids": ["a", "b"],
    }
    pretraining = {
        "status": data_checks.AUDIT_RESULT_UNVERIFIED,
        "reason": "pretraining source record not available",
    }
    record = data_checks.cohort_audit_record(
        "E1",
        frame,
        image_copy=copy_result,
        pretraining_overlap=pretraining,
        source_checks=[
            {"id": "9.4-SIIM", "status": "NO CHANGE NEEDED (evidence: x)", "code": "NO CHANGE NEEDED"}
        ],
    )
    assert record["checks"]["image_copy"] == copy_result
    assert record["checks"]["pretraining_overlap"] == pretraining
    assert record["source_checks"][0]["id"] == "9.4-SIIM"

    with pytest.raises(ValueError):
        data_checks.cohort_audit_record(
            "E1", frame, image_copy={"status": "tamam"}
        )
    with pytest.raises(ValueError):
        data_checks.cohort_audit_record(
            "E1", frame, image_copy={"status": data_checks.AUDIT_RESULT_UNVERIFIED}
        )
    with pytest.raises(ValueError):
        data_checks.cohort_audit_record(
            "E1", frame, image_copy={"status": data_checks.AUDIT_RESULT_FOUND}
        )


def test_writer_is_atomic_sorted_and_refuses_to_replace(tmp_path):
    out_dir = tmp_path / "audit"
    e1 = data_checks.cohort_audit_record("E1", normal_frame(), as_of="2026-12-03")
    e4 = data_checks.cohort_audit_record(
        "E4-sınıflandırma", normal_frame(), as_of="2026-12-03"
    )
    paths = data_checks.write_cohort_audit_records(
        [e1, e4], out_dir, as_of="2026-12-03", code_commit="deadbeef"
    )

    assert [path.name for path in paths] == [
        "cohort_audit_e1_2026-12-03.json",
        "cohort_audit_e4-siniflandirma_2026-12-03.json",
    ]
    assert not list(out_dir.glob("*.tmp"))

    raw = paths[0].read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert list(parsed.keys()) == sorted(parsed.keys())
    assert parsed["provenance"]["code_commit"] == "deadbeef"
    assert parsed["provenance"]["date"] == "2026-12-03"

    # Rewriting the same record is idempotent (same bytes, same path).
    again = data_checks.write_cohort_audit_records(
        [e1], out_dir, as_of="2026-12-03", code_commit="deadbeef"
    )
    assert again == [paths[0]]
    assert paths[0].read_text(encoding="utf-8") == raw

    # A different result under the same cohort/date is rejected, not overwritten.
    changed = json.loads(json.dumps(e1))
    changed["counts"]["rows"] += 1
    with pytest.raises(RuntimeError):
        data_checks.write_cohort_audit_records(
            [changed], out_dir, as_of="2026-12-03", code_commit="deadbeef"
        )
    assert paths[0].read_text(encoding="utf-8") == raw


# ------------------------------------------------- partial identity / counterpart scope


def test_partial_patient_identity_blocks_clean_cross_split():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "patient_id": ["p1", None, "p2"],
            "label": [1, 0, 1],
            "fold": [0, 1, 0],
        }
    )
    record = data_checks.cohort_audit_record("E1", frame)

    assert record["identity"]["patient_id_complete"] is False
    assert record["identity"]["patient_id_missing_rows"] == 1
    cross_split = record["checks"]["cross_split_patient_overlap"]
    assert cross_split["status"] == data_checks.AUDIT_RESULT_UNVERIFIED
    assert "partial patient identity" in cross_split["reason"]


def test_partial_patient_identity_keeps_concrete_overlap_positive():
    frame = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "patient_id": ["p1", "p1", None],
            "label": [1, 0, 1],
            "fold": [0, 1, 1],
        }
    )
    record = data_checks.cohort_audit_record(
        "E1",
        frame,
        patient_overlap_with=["p1", "p9"],
        patient_overlap_complete=False,
    )

    cross_split = record["checks"]["cross_split_patient_overlap"]
    assert cross_split["status"] == data_checks.AUDIT_RESULT_FOUND
    assert cross_split["ids"] == ["p1"]
    overlap = record["checks"]["dev_e1_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_FOUND
    assert overlap["ids"] == ["p1"]


def test_incomplete_counterpart_scope_blocks_clean_dev_e1_overlap():
    frame = normal_frame()
    record = data_checks.cohort_audit_record(
        "E1", frame, patient_overlap_with=["p9"], patient_overlap_complete=False
    )
    overlap = record["checks"]["dev_e1_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_UNVERIFIED
    assert "counterpart" in overlap["reason"]

    complete = data_checks.cohort_audit_record(
        "E1", frame, patient_overlap_with=["p9"], patient_overlap_complete=True
    )
    assert (
        complete["checks"]["dev_e1_patient_overlap"]["status"]
        == data_checks.AUDIT_RESULT_NONE
    )


# ------------------------------------------------------------- hash binding / runner


def test_verify_manifest_hash_reports_bytes_and_mismatch(tmp_path):
    manifest = tmp_path / "E1.csv"
    normal_frame().to_csv(manifest, index=False)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()

    matched = data_checks.verify_manifest_hash(manifest, digest)
    assert matched["sha256"] == digest
    assert matched["verified"] is True
    assert matched["source"] == "argument"

    mismatch = data_checks.verify_manifest_hash(manifest, "0" * 64)
    assert mismatch["verified"] is False
    assert "mismatch" in mismatch["reason"]

    (tmp_path / "E1.csv.sha256").write_text(digest + "\n", encoding="utf-8")
    sidecar = data_checks.verify_manifest_hash(manifest)
    assert sidecar["verified"] is True
    assert sidecar["source"] == "sidecar"


def test_read_cohort_manifest_with_digest_hashes_the_parsed_bytes(tmp_path):
    manifest = tmp_path / "E1.csv"
    normal_frame().to_csv(manifest, index=False)

    frame, digest = data_checks.read_cohort_manifest_with_digest(manifest)
    assert digest == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert frame["patient_id"].tolist() == ["p1", "p1", "p2", "p3"]


def test_run_cohort_audit_batch_writes_and_reports_ready(tmp_path):
    manifest = tmp_path / "E1.csv"
    normal_frame().to_csv(manifest, index=False)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    spec = {
        "version": 1,
        "cohorts": [
            {
                "cohort": "E1",
                "manifest": "E1.csv",
                "manifest_sha256": digest,
                "evidence": {"patient_overlap_with": ["p1", "p9"]},
            }
        ],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    payload = data_checks.run_cohort_audit(
        spec_path, out_dir=tmp_path / "audit", as_of="2026-12-03"
    )

    assert payload["ready"] is True
    assert payload["blocking"] == []
    record = payload["records"][0]
    assert record["manifest"]["sha256"] == digest
    assert record["manifest"]["verified"] is True
    assert record["checks"]["dev_e1_patient_overlap"]["status"] == (
        data_checks.AUDIT_RESULT_FOUND
    )
    assert len(payload["outputs"]) == 1
    assert Path(payload["outputs"][0]).is_file()


def test_run_cohort_audit_reads_patient_ids_from_spec_relative_file(tmp_path):
    manifest = tmp_path / "E1.csv"
    normal_frame().to_csv(manifest, index=False)
    (tmp_path / "dev_ids.csv").write_text(
        "patient_id\np1\np9\n", encoding="utf-8"
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "version": 1,
                "cohorts": [
                    {
                        "cohort": "E1",
                        "manifest": "E1.csv",
                        "evidence": {
                            "patient_overlap_with": {"path": "dev_ids.csv"}
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    payload = data_checks.run_cohort_audit(
        spec_path, out_dir=tmp_path / "audit", as_of="2026-12-03", write=False
    )

    overlap = payload["records"][0]["checks"]["dev_e1_patient_overlap"]
    assert overlap["status"] == data_checks.AUDIT_RESULT_FOUND
    assert overlap["ids"] == ["p1"]


def test_run_cohort_audit_without_expected_hash_does_not_block(tmp_path):
    manifest = tmp_path / "E2.csv"
    normal_frame().to_csv(manifest, index=False)
    payload = data_checks.run_cohort_audit(
        {
            "version": 1,
            "cohorts": [{"cohort": "E2", "manifest": str(manifest)}],
        },
        out_dir=tmp_path / "audit",
        as_of="2026-12-03",
    )

    assert payload["ready"] is True
    assert payload["blocking"] == []
    record = payload["records"][0]
    assert record["manifest"]["sha256"]
    assert record["manifest"]["verified"] is False
    assert "not verified" in record["manifest"]["reason"]


def test_run_cohort_audit_rejects_manifest_hash_mismatch(tmp_path):
    manifest = tmp_path / "E2.csv"
    normal_frame().to_csv(manifest, index=False)
    with pytest.raises(ValueError):
        data_checks.run_cohort_audit(
            {
                "version": 1,
                "cohorts": [
                    {
                        "cohort": "E2",
                        "manifest": str(manifest),
                        "manifest_sha256": "0" * 64,
                    }
                ],
            },
            out_dir=tmp_path / "audit",
            write=False,
        )


def test_run_cohort_audit_rejects_unknown_evidence_key(tmp_path):
    manifest = tmp_path / "E2.csv"
    normal_frame().to_csv(manifest, index=False)
    with pytest.raises(ValueError):
        data_checks.run_cohort_audit(
            {
                "version": 1,
                "cohorts": [
                    {
                        "cohort": "E2",
                        "manifest": str(manifest),
                        "evidence": {"image_copy_result": {}},
                    }
                ],
            },
            out_dir=tmp_path / "audit",
            write=False,
        )


def test_verify_existing_audit_matches_record_to_current_bytes(tmp_path):
    manifest = tmp_path / "holdout.csv"
    normal_frame().to_csv(manifest, index=False)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    data_checks.preflight_cohort_audit(
        "holdout",
        manifest,
        out_dir=tmp_path / "audit",
        expected_sha256=digest,
        as_of="2026-12-03",
    )

    verified = data_checks.verify_existing_cohort_audit(
        "holdout", manifest, audit_dir=tmp_path / "audit"
    )
    assert verified["ready"] is True
    assert verified["manifest_sha256"] == digest
    assert Path(verified["path"]).name == "cohort_audit_holdout_2026-12-03.json"

    # A changed manifest can no longer be bound to the frozen record.
    manifest.write_text(
        manifest.read_text(encoding="utf-8") + "e,p4,1,1\n", encoding="utf-8"
    )
    changed = data_checks.verify_existing_cohort_audit(
        "holdout", manifest, audit_dir=tmp_path / "audit"
    )
    assert changed["ready"] is False
    assert any(
        item["kind"] == "manifest_hash_mismatch" for item in changed["blocking"]
    )


def test_verify_existing_audit_fails_closed_when_inputs_are_missing(tmp_path):
    manifest = tmp_path / "holdout.csv"
    normal_frame().to_csv(manifest, index=False)

    with pytest.raises(FileNotFoundError):
        data_checks.verify_existing_cohort_audit(
            "holdout", tmp_path / "absent.csv", audit_dir=tmp_path / "audit"
        )
    with pytest.raises(FileNotFoundError):
        data_checks.verify_existing_cohort_audit(
            "holdout", manifest, audit_dir=tmp_path / "empty"
        )


def test_verify_existing_audit_require_checks_blocks_unverified(tmp_path):
    manifest = tmp_path / "holdout.csv"
    normal_frame().to_csv(manifest, index=False)
    data_checks.preflight_cohort_audit(
        "holdout", manifest, out_dir=tmp_path / "audit", as_of="2026-12-03"
    )

    default = data_checks.verify_existing_cohort_audit(
        "holdout", manifest, audit_dir=tmp_path / "audit"
    )
    assert default["ready"] is True
    assert any(item["check"] == "image_copy" for item in default["unverified"])

    strict = data_checks.verify_existing_cohort_audit(
        "holdout",
        manifest,
        audit_dir=tmp_path / "audit",
        require_checks=("image_copy",),
    )
    assert strict["ready"] is False
    assert any(
        item["kind"] == "required_check_unverified" for item in strict["blocking"]
    )


def test_cohort_audit_cli_builds_records(tmp_path):
    from click.testing import CliRunner

    manifest = tmp_path / "holdout.csv"
    normal_frame().to_csv(manifest, index=False)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "version": 1,
                "cohorts": [
                    {
                        "cohort": "holdout",
                        "manifest": manifest.name,
                        "manifest_sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        data_checks.cli,
        [
            "cohort-audit",
            "--input",
            str(spec_path),
            "--out",
            str(tmp_path / "audit"),
            "--as-of",
            "2026-12-03",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "holdout:" in result.output
    assert (tmp_path / "audit" / "cohort_audit_holdout_2026-12-03.json").is_file()

