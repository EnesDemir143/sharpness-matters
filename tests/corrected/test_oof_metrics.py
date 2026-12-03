"""OOF threshold trace and OOF metric record (M §15.2, §15.6.3).

Hand-computed values use the exact Clopper-Pearson form: for `k = n = 2` the interval
is `[sqrt(0.025), 1]`; for `k = 1, n = 2` it is `[1 - sqrt(0.975), sqrt(0.975)]`; for
`k = 0, n = 2` it is `[0, 1 - sqrt(0.025)]`.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import pytest

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected import threshold
from sharpness_matters.ptx.corrected.cv_record import OOF_CSV_NAME, run_dir

LABELS = [1, 0, 1, 0]
PROBS = [0.9, 0.8, 0.7, 0.6]


@pytest.fixture
def ckpt_dir(tmp_path, monkeypatch):
    root = tmp_path / "checkpoints"
    monkeypatch.setattr(cfg.ptx.model, "checkpoint_dir", str(root))
    return root


def _record(tau=0.7, target=0.95):
    return {
        "model_name": "dummy",
        "img_size": 8,
        "k_folds": 1,
        "tau": tau,
        "target_sensitivity": target,
        "fold_summary": {
            "auroc": {"mean": 0.5, "sd": None},
            "auprc": {"mean": 0.6, "sd": None},
        },
        "folds": [
            {
                "fold": 0,
                "n_val": 4,
                "n_pos": 2,
                "n_neg": 2,
                "prevalence": 0.5,
                "val_auroc": 0.5,
                "val_auprc": 0.6,
            }
        ],
    }


def _oof_frame():
    return pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "label": LABELS,
            "fold": [0, 0, 0, 0],
            "prob": PROBS,
        }
    )


def test_tau_grid_rows_hand_computed():
    rows = threshold.tau_grid_rows(LABELS, PROBS)
    assert [row["threshold"] for row in rows] == [0.6, 0.7, 0.8, 0.9]
    assert [tuple(row[key] for key in ("tp", "fp", "fn", "tn")) for row in rows] == [
        (2, 2, 0, 0),
        (2, 1, 0, 1),
        (1, 1, 1, 1),
        (1, 0, 1, 2),
    ]
    assert [row["sensitivity"] for row in rows] == [1.0, 1.0, 0.5, 0.5]
    assert [row["specificity"] for row in rows] == [0.0, 0.5, 0.5, 1.0]


def test_tau_record_hand_computed_with_exact_clopper_pearson_bounds():
    locked = threshold.tau_record(LABELS, PROBS, 0.7)
    assert (locked["tp"], locked["fp"], locked["fn"], locked["tn"]) == (2, 1, 0, 1)
    assert locked["n_pos"] == 2 and locked["n_neg"] == 2
    assert locked["sensitivity"] == 1.0
    # k = n = 2: lower = 0.025 ** (1/2), upper = 1.
    assert locked["sensitivity_ci"] == pytest.approx([0.025 ** 0.5, 1.0])
    assert locked["specificity"] == 0.5
    # k = 1, n = 2: [1 - sqrt(0.975), sqrt(0.975)].
    assert locked["specificity_ci"] == pytest.approx(
        [1.0 - 0.975 ** 0.5, 0.975 ** 0.5]
    )

    high = threshold.tau_record(LABELS, PROBS, 0.9)
    assert (high["tp"], high["fp"], high["fn"], high["tn"]) == (1, 0, 1, 2)
    assert high["sensitivity"] == 0.5
    assert high["sensitivity_ci"] == pytest.approx(
        [1.0 - 0.975 ** 0.5, 0.975 ** 0.5]
    )
    assert high["specificity"] == 1.0
    assert high["specificity_ci"] == pytest.approx([0.025 ** 0.5, 1.0])

    lowest = threshold.tau_record(LABELS, PROBS, 0.6)
    assert lowest["specificity"] == 0.0
    # k = 0, n = 2: lower = 0, upper = 1 - sqrt(0.025).
    assert lowest["specificity_ci"] == pytest.approx([0.0, 1.0 - 0.025 ** 0.5])


def test_single_class_and_zero_denominators_are_none():
    all_negative = threshold.tau_record(
        np.zeros(3, dtype=int), np.array([0.2, 0.4, 0.6]), 0.5
    )
    assert all_negative["n_pos"] == 0 and all_negative["n_neg"] == 3
    assert all_negative["sensitivity"] is None
    assert all_negative["sensitivity_ci"] is None
    assert all_negative["tp"] == 0 and all_negative["fn"] == 0
    assert all_negative["specificity"] == pytest.approx(2 / 3)

    all_positive = threshold.tau_record(
        np.ones(3, dtype=int), np.array([0.2, 0.4, 0.6]), 0.5
    )
    assert all_positive["n_neg"] == 0
    assert all_positive["specificity"] is None
    assert all_positive["specificity_ci"] is None
    assert all_positive["tn"] == 0 and all_positive["fp"] == 0

    # The grid keeps the undefined rate as None instead of fabricating a number.
    rows = threshold.tau_grid_rows(np.zeros(2, dtype=int), np.array([0.1, 0.2]))
    assert [row["sensitivity"] for row in rows] == [None, None]


def test_oof_metrics_record_reuses_fold_summary_and_writes_null_for_single_class():
    labels = np.ones(3, dtype=int)
    probs = np.array([0.2, 0.4, 0.6])
    oof = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "label": labels,
            "fold": [0, 0, 0],
            "prob": probs,
        }
    )
    record = _record(tau=0.2, target=1.0)
    payload = threshold.oof_metrics_record(record, oof)

    assert payload["n_pos"] == 3 and payload["n_neg"] == 0
    assert payload["auc"] is None and payload["auroc_ci"] is None
    assert payload["auprc"] is None and payload["auprc_ci"] is None
    assert payload["specificity"] is None and payload["specificity_ci"] is None
    assert payload["brier"] is not None
    assert payload["fold_summary"] == record["fold_summary"]
    assert payload["fold_table"][0]["val_auprc"] == 0.6
    # strict JSON: no NaN, undefined cells serialized as null
    serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
    assert "NaN" not in serialized
    assert json.loads(serialized)["specificity"] is None


def test_oof_metrics_record_rejects_tau_that_is_not_the_selection_rule_value():
    with pytest.raises(RuntimeError, match="does not reproduce oof_threshold"):
        threshold.oof_metrics_record(_record(tau=0.6), _oof_frame())


def test_write_oof_metrics_is_atomic_sorted_and_hash_linked(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)

    json_path = threshold.write_oof_metrics(_record(), oof)
    assert json_path == directory / "oof_metrics.json"
    payload = json.loads(json_path.read_text())
    assert list(payload) == sorted(payload)
    assert payload["tau"] == pytest.approx(0.7)
    assert payload["sensitivity"] == pytest.approx(1.0)
    assert payload["sensitivity_ci"] == pytest.approx([0.025 ** 0.5, 1.0])
    assert payload["specificity"] == pytest.approx(0.5)
    assert payload["fold_summary"] == _record()["fold_summary"]
    assert payload["tau_selection"]["code_commit"] is not None
    assert payload["tau_selection"]["selection_rule"] == (
        threshold.THRESHOLD_SELECTION_RULE
    )
    # At the standard 0.5 threshold every probability is a positive decision here.
    assert payload["threshold_0_5"]["sensitivity"] == pytest.approx(1.0)
    assert payload["threshold_0_5"]["specificity"] == pytest.approx(0.0)
    assert payload["tau_trace"]["sensitivity_ci"] == pytest.approx(
        [0.025 ** 0.5, 1.0]
    )
    assert payload["threshold_selection_rule"] == threshold.THRESHOLD_SELECTION_RULE
    assert payload["tau_selection"]["oof_sha256"] == hashlib.sha256(
        (directory / OOF_CSV_NAME).read_bytes()
    ).hexdigest()

    grid = pd.read_csv(directory / "tau_threshold_grid.csv")
    assert list(grid.columns) == threshold.TAU_GRID_COLUMNS
    assert len(grid) == 4
    assert payload["tau_grid"]["sha256"] == hashlib.sha256(
        (directory / "tau_threshold_grid.csv").read_bytes()
    ).hexdigest()
    # No temp file is left behind, even though both writes go through one.
    assert not [path for path in directory.iterdir() if path.name.startswith(".")]


def test_write_oof_metrics_leaves_no_partial_file_when_replace_fails(
    ckpt_dir, monkeypatch
):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)

    def fail(*_args, **_kwargs):
        raise OSError("replace failed")

    monkeypatch.setattr(threshold.os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        threshold.write_oof_metrics(_record(), oof)

    assert not (directory / "oof_metrics.json").exists()
    assert not (directory / "tau_threshold_grid.csv").exists()
    assert not [path for path in directory.iterdir() if path.name.startswith(".")]


def test_train_with_kfold_hook_writes_oof_metrics_record(tmp_path, ckpt_dir):
    """The trainer calls `write_oof_metrics` with the same frame and locked τ.

    Reuses the synthetic trainer helpers from `test_train.py`; the record is the real
    `train_with_kfold` output, so the tau-recompute guard runs on trainer output too.
    """
    from test_train import (
        TRAINER_KWARGS,
        TinyDataset,
        _development_labels,
        _factory,
        _manifest,
    )

    from sharpness_matters.ptx.train import train_kfold

    labels = _development_labels()
    fold_of_id = {
        image_id: int(index >= len(labels) // 2)
        for index, image_id in enumerate(labels)
    }
    manifest_path = tmp_path / "siim_folds.csv"
    manifest = _manifest(manifest_path, fold_of_id, labels)

    record = train_kfold.train_with_kfold(
        TinyDataset(labels),
        TinyDataset(labels),
        k_folds=2,
        num_epochs=1,
        batch_size=4,
        num_workers=0,
        img_size=8,
        fold_manifest=manifest,
        fold_manifest_path=manifest_path,
        model_name="dummy",
        model_factory=_factory(),
        trainer_kwargs=TRAINER_KWARGS,
    )

    directory = run_dir("dummy", 8)
    payload = json.loads((directory / "oof_metrics.json").read_text())
    assert payload["tau"] == record["tau"]
    assert payload["auc"] == pytest.approx(record["pooled_oof_auroc"])
    assert payload["auprc"] == pytest.approx(record["pooled_oof_auprc"])
    assert payload["fold_summary"] == record["fold_summary"]
    assert payload["tau_trace"]["threshold"] == record["tau"]
    assert payload["tau_selection"]["tau"] == record["tau"]
    assert payload["n_pos"] + payload["n_neg"] == len(labels)

    oof = pd.read_csv(directory / OOF_CSV_NAME)
    grid = pd.read_csv(directory / "tau_threshold_grid.csv")
    assert len(grid) == oof["prob"].nunique()
    assert payload["tau_grid"]["sha256"] == hashlib.sha256(
        (directory / "tau_threshold_grid.csv").read_bytes()
    ).hexdigest()


def _artifact_hashes(directory):
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in (
            OOF_CSV_NAME,
            "tau_threshold_grid.csv",
            "oof_metrics.json",
        )
    }


def test_write_oof_metrics_completion_retry_keeps_published_bytes(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)

    summary = threshold.write_oof_metrics(_record(), oof)
    hashes = _artifact_hashes(directory)
    completion_path = directory / threshold.OOF_COMPLETION_NAME
    assert (Path(str(completion_path) + ".sha256")).is_file()
    completion = json.loads(completion_path.read_text())
    assert completion["version"] == threshold.OOF_COMPLETION_VERSION
    assert completion["tau"] == pytest.approx(0.7)
    assert completion["artifacts"]["oof_metrics"]["sha256"] == hashes[
        "oof_metrics.json"
    ]

    # Simulate an interruption after the summary, before the completion record.
    completion_path.unlink()
    Path(str(completion_path) + ".sha256").unlink()
    again = threshold.write_oof_metrics(_record(), oof)

    assert again == summary
    assert _artifact_hashes(directory) == hashes
    restored = json.loads(completion_path.read_text())
    assert restored == completion
    assert threshold.verify_oof_artifacts(
        _record(), directory=directory
    ) == completion


def test_write_oof_metrics_refuses_to_replace_a_changed_locked_grid(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)
    threshold.write_oof_metrics(_record(), oof)

    grid_path = directory / "tau_threshold_grid.csv"
    locked_bytes = grid_path.read_bytes()
    grid_path.write_bytes(locked_bytes.replace(b"0.6", b"0.61"))

    with pytest.raises(RuntimeError, match="sidecar|locked hash|completion record"):
        threshold.write_oof_metrics(_record(), oof)
    # The changed artifact is reported, never repaired or replaced.
    assert grid_path.read_bytes() != locked_bytes


def test_verify_oof_artifacts_rejects_a_missing_completion_record(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)
    threshold.write_oof_metrics(_record(), oof)
    (directory / threshold.OOF_COMPLETION_NAME).unlink()

    with pytest.raises(RuntimeError, match="completion record is missing"):
        threshold.verify_oof_artifacts(_record(), directory=directory)


def test_verify_oof_artifacts_rejects_a_summary_with_another_tau(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)
    threshold.write_oof_metrics(_record(), oof)

    summary_path = directory / "oof_metrics.json"
    payload = json.loads(summary_path.read_text())
    payload["tau"] = 0.6
    summary_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not match the completion record"):
        threshold.verify_oof_artifacts(_record(), directory=directory)


def test_verify_tau_is_exact_by_default_and_accepts_an_explicit_tolerance():
    assert threshold.verify_tau(0.7, 0.7) == pytest.approx(0.7)
    assert threshold.verify_tau(0.7, 0.7000001, tolerance=1e-6) == pytest.approx(
        0.7000001
    )
    with pytest.raises(RuntimeError, match="tau drift"):
        threshold.verify_tau(0.7, 0.7000001)


def test_write_oof_metrics_retry_after_grid_only_keeps_the_grid(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)
    threshold.write_oof_metrics(_record(), oof)

    grid_path = directory / "tau_threshold_grid.csv"
    grid_digest = hashlib.sha256(grid_path.read_bytes()).hexdigest()
    summary_path = directory / "oof_metrics.json"
    completion_path = directory / threshold.OOF_COMPLETION_NAME
    for path in (summary_path, completion_path):
        path.unlink()
        Path(str(path) + ".sha256").unlink()

    threshold.write_oof_metrics(_record(), oof)

    assert hashlib.sha256(grid_path.read_bytes()).hexdigest() == grid_digest
    assert summary_path.is_file() and completion_path.is_file()
    threshold.verify_oof_artifacts(_record(), directory=directory)


def _weighted_factory(weight):
    from test_train import TinyModel

    def build(**kwargs):
        model = TinyModel(**kwargs)
        with torch.no_grad():
            model.linear.weight.fill_(weight)
            model.linear.bias.fill_(0.0)
        return model

    return build


def _train_tiny(tmp_path, *, factory=None, hook=None):
    from test_train import (
        TRAINER_KWARGS,
        TinyDataset,
        _development_labels,
        _factory,
        _manifest,
    )

    from sharpness_matters.ptx.train import train_kfold

    labels = _development_labels()
    fold_of_id = {
        image_id: int(index >= len(labels) // 2)
        for index, image_id in enumerate(labels)
    }
    manifest_path = tmp_path / "siim_folds.csv"
    manifest = _manifest(manifest_path, fold_of_id, labels)
    return train_kfold.train_with_kfold(
        TinyDataset(labels),
        TinyDataset(labels),
        k_folds=2,
        num_epochs=1,
        batch_size=4,
        num_workers=0,
        img_size=8,
        fold_manifest=manifest,
        fold_manifest_path=manifest_path,
        model_name="dummy",
        model_factory=factory if factory is not None else _factory(),
        trainer_kwargs=TRAINER_KWARGS,
        fold_diagnostic=hook,
    )


def test_retrain_with_an_identical_oof_keeps_the_completion_bytes(tmp_path, ckpt_dir):
    record = _train_tiny(tmp_path, factory=_weighted_factory(1.0))
    directory = run_dir("dummy", 8)
    names = (
        OOF_CSV_NAME,
        "tau_threshold_grid.csv",
        "oof_metrics.json",
        threshold.OOF_COMPLETION_NAME,
    )
    before = {name: (directory / name).read_bytes() for name in names}

    _train_tiny(tmp_path, factory=_weighted_factory(1.0))

    for name, data in before.items():
        assert (directory / name).read_bytes() == data
        if name != OOF_CSV_NAME:
            sidecar = Path(str(directory / name) + ".sha256")
            assert sidecar.is_file()
    threshold.verify_oof_artifacts(record, directory=directory)


def test_retrain_guard_refuses_a_different_oof_before_writing(tmp_path, ckpt_dir):
    _train_tiny(tmp_path, factory=_weighted_factory(1.0))
    directory = run_dir("dummy", 8)
    oof_before = (directory / OOF_CSV_NAME).read_bytes()
    record_before = (directory / "cv_record.json").read_bytes()
    completion_before = (
        directory / threshold.OOF_COMPLETION_NAME
    ).read_bytes()

    with pytest.raises(RuntimeError):
        _train_tiny(tmp_path, factory=_weighted_factory(-1.0))

    assert (directory / OOF_CSV_NAME).read_bytes() == oof_before
    assert (directory / "cv_record.json").read_bytes() == record_before
    assert (
        directory / threshold.OOF_COMPLETION_NAME
    ).read_bytes() == completion_before


def test_fold_diagnostic_runs_once_per_fold_in_eval_mode(tmp_path, ckpt_dir):
    calls = []

    def hook(payload):
        assert payload["model"].training is False
        calls.append(payload)

    record = _train_tiny(tmp_path, hook=hook)

    folds = {entry["fold"]: entry for entry in record["folds"]}
    assert len(calls) == len(folds) == 2
    for call in calls:
        assert set(call) == {
            "fold",
            "train_idx",
            "eval_dataset",
            "model",
            "checkpoint_path",
            "checkpoint_sha256",
        }
        assert call["train_idx"]
        assert call["checkpoint_path"] == folds[call["fold"]]["checkpoint_path"]
        assert call["checkpoint_sha256"] == folds[call["fold"]]["sha256"]


def test_fold_diagnostic_exception_aborts_before_records(tmp_path, ckpt_dir):
    def hook(payload):
        raise RuntimeError("diagnostic boom")

    with pytest.raises(RuntimeError, match="diagnostic boom"):
        _train_tiny(tmp_path, hook=hook)

    directory = run_dir("dummy", 8)
    assert not (directory / threshold.OOF_COMPLETION_NAME).exists()


def test_completed_run_missing_summary_fails_fast_without_rewriting(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)
    threshold.write_oof_metrics(_record(), oof)

    summary_path = directory / "oof_metrics.json"
    summary_path.unlink()
    Path(str(summary_path) + ".sha256").unlink()

    with pytest.raises(RuntimeError, match="completion record but missing"):
        threshold.write_oof_metrics(_record(), oof)
    assert not summary_path.exists()


def test_interrupted_before_completion_refuses_a_changed_locked_grid(ckpt_dir):
    oof = _oof_frame()
    directory = run_dir("dummy", 8)
    directory.mkdir(parents=True, exist_ok=True)
    oof.to_csv(directory / OOF_CSV_NAME, index=False)
    threshold.write_oof_metrics(_record(), oof)

    completion_path = directory / threshold.OOF_COMPLETION_NAME
    completion_path.unlink()
    Path(str(completion_path) + ".sha256").unlink()

    grid_path = directory / "tau_threshold_grid.csv"
    tampered = grid_path.read_bytes().replace(b"0.6", b"0.61")
    grid_path.write_bytes(tampered)

    with pytest.raises(RuntimeError, match="no longer matches its locked sidecar"):
        threshold.write_oof_metrics(_record(), oof)
    assert grid_path.read_bytes() == tampered
