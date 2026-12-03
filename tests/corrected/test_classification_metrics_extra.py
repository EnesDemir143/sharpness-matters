"""Behavioral tests for classification AUPRC, sensitivity and specificity.

These are isolated metric tests: the helper is called with hand-written probabilities,
and `eval_res` is exercised with inference monkeypatched away. They lock the protocol
conventions: AUPRC is sklearn average precision (not trapezoidal PR area), decisions are
`p >= tau` (inclusive), and a single-class cohort yields `None`, never a fabricated
AUROC/AUPRC/specificity. The metric dict must also survive strict JSON and CSV output.
"""

import json
import logging
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from sharpness_matters.ptx.utils import classification_eval

LOGGER = logging.getLogger("test_classification_metrics_extra")

# Ties at 0.4 (one positive, one negative) and 0.6 (one positive, one negative).
LABELS = np.array([0, 1, 1, 0, 1, 0])
PROBS = np.array([0.2, 0.8, 0.4, 0.4, 0.6, 0.6])
TAU = 0.6


class _UnusedLoader:
    """Stand-in for DataLoader; inference is monkeypatched, so it is never iterated."""

    def __init__(self, *args, **kwargs):
        pass


class _SizeOnlyDataset:
    def __init__(self, size):
        self._size = int(size)

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        raise AssertionError("evaluation loader must not be iterated in this test")


class _DummyModel:
    @classmethod
    def load_from_checkpoint(cls, path):
        return cls()

    def eval(self):
        return self

    def to(self, device):
        return self


def _run_eval_res(monkeypatch, tmp_path, labels, probs, tau, **kwargs):
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    checkpoint = tmp_path / "fold_0.ckpt"
    checkpoint.write_bytes(b"synthetic checkpoint for metrics only")
    monkeypatch.setattr(
        classification_eval, "fold_checkpoints", lambda record: [str(checkpoint)]
    )
    monkeypatch.setattr(classification_eval, "DataLoader", _UnusedLoader)
    monkeypatch.setattr(
        classification_eval,
        "evaluate_fold",
        lambda fold, loader, model: {
            "logits": probs.copy(),
            "labels": labels.copy(),
        },
    )
    ids = [f"id{index}" for index in range(labels.size)]
    return classification_eval.eval_res(
        _SizeOnlyDataset(labels.size),
        8,
        "resnet",
        _DummyModel,
        LOGGER,
        ids=ids,
        labels=labels,
        record={"k_folds": 1, "tau": float(tau)},
        **kwargs,
    )


def test_known_probabilities_and_ties_use_sklearn_average_precision():
    """Tied scores are one operating point; AUPRC is AP, not trapezoidal PR area."""
    metrics = classification_eval.binary_classification_metrics(LABELS, PROBS, TAU)

    # Manual step-wise AP: 1/3 (at 0.8) + 2/9 (at 0.6 tie) + 1/5 (at 0.4 tie).
    expected_ap = 1.0 / 3.0 + 2.0 / 9.0 + 1.0 / 5.0
    assert metrics["auprc"] == pytest.approx(expected_ap, abs=1e-12)
    assert metrics["auprc"] == pytest.approx(
        average_precision_score(LABELS, PROBS), abs=1e-12
    )

    # `precision_recall_curve` returns recall in decreasing order; sklearn's `auc`
    # orients the integration, so this is the positive trapezoidal PR area. It differs
    # from step-wise AP on the same tied input, which is the convention under test.
    precision, recall, _ = precision_recall_curve(LABELS, PROBS)
    trapezoid = float(auc(recall, precision))
    assert trapezoid > 0.0
    assert abs(metrics["auprc"] - trapezoid) > 1e-3

    # Ensemble cells at tau=0.6: predictions 0,1,0,0,1,1.
    assert metrics["auc"] == pytest.approx(7.0 / 9.0)
    assert metrics["acc"] == pytest.approx(4.0 / 6.0)
    assert metrics["f1"] == pytest.approx(4.0 / 6.0)
    assert metrics["sensitivity"] == pytest.approx(2.0 / 3.0)
    assert metrics["specificity"] == pytest.approx(2.0 / 3.0)
    assert metrics["prevalence"] == pytest.approx(0.5)
    assert metrics["n_pos"] == 3
    assert metrics["n_neg"] == 3


def test_tau_boundary_is_inclusive_at_the_exact_probability():
    labels = np.array([0, 1, 0, 1])
    probs = np.array([0.4, 0.6, 0.7, 0.9])

    at_boundary = classification_eval.binary_classification_metrics(labels, probs, 0.6)
    # The positive sample at exactly 0.6 must count as a true positive.
    assert at_boundary["sensitivity"] == pytest.approx(1.0)
    assert at_boundary["specificity"] == pytest.approx(0.5)

    above_boundary = classification_eval.binary_classification_metrics(
        labels, probs, 0.7
    )
    # Raising tau above 0.6 drops that positive: sensitivity halves.
    assert above_boundary["sensitivity"] == pytest.approx(0.5)
    assert above_boundary["specificity"] == pytest.approx(0.5)


def test_reported_tau_reproduces_decisions_at_full_precision(monkeypatch, tmp_path):
    """A positive sitting exactly on tau must stay positive when tau is re-applied.

    tau is one of the observed OOF probabilities, so rounding it up by even 5e-7
    (the old 6-decimal output) pushes that sample below the threshold.
    """
    tau = 0.47670790553092957
    labels = np.array([0, 0, 1, 1, 1])
    probs = np.array([0.10, 0.30, tau, 0.70, 0.90])
    assert round(tau, 6) > tau  # the case this test guards against

    _, metrics = _run_eval_res(monkeypatch, tmp_path, labels, probs, tau)

    assert metrics["tau"] == tau
    assert json.loads(json.dumps(metrics))["tau"] == tau
    reapplied = probs >= metrics["tau"]
    reproduced_true_positives = int(np.count_nonzero(reapplied & (labels == 1)))
    assert reproduced_true_positives == round(metrics["sensitivity"] * labels.sum())


def test_single_class_returns_none_for_undefined_cells():
    all_negative = classification_eval.binary_classification_metrics(
        [0, 0, 0], [0.1, 0.6, 0.9], 0.5
    )
    assert all_negative["auc"] is None
    assert all_negative["auprc"] is None
    assert all_negative["sensitivity"] is None
    assert all_negative["specificity"] == pytest.approx(1.0 / 3.0)
    assert all_negative["prevalence"] == 0.0
    assert all_negative["n_pos"] == 0
    assert all_negative["n_neg"] == 3

    all_positive = classification_eval.binary_classification_metrics(
        [1, 1, 1], [0.2, 0.6, 0.9], 0.5
    )
    # All-positive AUPRC is degenerate (precision is 1 at every recall); not 1.0.
    assert all_positive["auc"] is None
    assert all_positive["auprc"] is None
    assert all_positive["sensitivity"] == pytest.approx(2.0 / 3.0)
    assert all_positive["specificity"] is None
    assert all_positive["prevalence"] == 1.0
    assert all_positive["n_pos"] == 3
    assert all_positive["n_neg"] == 0

    for metrics in (all_negative, all_positive):
        for value in metrics.values():
            if isinstance(value, float):
                assert math.isfinite(value)

    ci = classification_eval.auroc_confidence_interval(
        np.zeros(3), np.array([0.1, 0.6, 0.9])
    )
    assert ci == (None, None)


def test_eval_res_emits_metrics_and_serializes_to_csv_and_strict_json(
    monkeypatch, tmp_path
):
    pred_df, metrics = _run_eval_res(monkeypatch, tmp_path, LABELS, PROBS, TAU)

    np.testing.assert_allclose(pred_df["prob"].to_numpy(), PROBS)
    assert list(metrics) == [
        "acc",
        "auc",
        "f1",
        "auprc",
        "sensitivity",
        "specificity",
        "prevalence",
        "n_pos",
        "n_neg",
        "auroc_ci",
        "auroc_ci_unit",
        "auroc_ci_cluster_aware",
        "tau",
        "ppv",
        "npv",
        "ppv_ci",
        "npv_ci",
        "mcc",
        "balanced_acc",
        "brier",
        "brier_reference",
        "auprc_ci",
        "brier_ci",
        "acc_always_negative",
        "sensitivity_ci",
        "specificity_ci",
        "uncertainty_unit",
        "n_clusters",
        "threshold_0_5",
        "bootstrap",
    ]
    # Image unit: the single-model AUROC interval keeps its documented exception.
    assert metrics["uncertainty_unit"] == "image"
    assert metrics["n_clusters"] is None
    assert metrics["auroc_ci_unit"] == "image"
    assert metrics["auroc_ci_cluster_aware"] is False
    assert metrics["bootstrap"]["n"] == 2000
    assert metrics["bootstrap"]["seed"] == 42
    assert metrics["bootstrap"]["unit"] == "image"
    assert metrics["bootstrap"]["ci_level"] == 0.95
    assert metrics["bootstrap"]["n_clusters"] is None
    assert metrics["bootstrap"]["auroc_unit"] == "image"
    assert set(metrics["bootstrap"]["n_used"]) == {"auroc", "auprc", "brier"}
    assert 0 < metrics["bootstrap"]["n_used"]["auprc"] <= 2000
    assert 0 < metrics["bootstrap"]["n_used"]["brier"] <= 2000
    # Both image-level draws use the same index stream, so the usable counts agree.
    assert metrics["bootstrap"]["n_used"]["auroc"] == metrics["bootstrap"]["n_used"]["auprc"]
    assert metrics["threshold_0_5"]["threshold"] == 0.5
    assert set(metrics["threshold_0_5"]) == {
        "threshold",
        "tp",
        "fp",
        "fn",
        "tn",
        "sensitivity",
        "sensitivity_ci",
        "specificity",
        "specificity_ci",
        "ppv",
        "ppv_ci",
        "npv",
        "npv_ci",
        "acc",
        "f1",
        "mcc",
        "balanced_acc",
    }
    assert metrics["auprc"] == pytest.approx(0.7556, abs=1e-4)
    # Protocol §15 cells, computed from the same predictions at the same tau.
    assert metrics["ppv"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["npv"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["mcc"] == pytest.approx(0.3333, abs=1e-4)
    assert metrics["balanced_acc"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["brier"] == pytest.approx(0.1867, abs=1e-4)
    assert metrics["brier_reference"] == pytest.approx(0.25)
    assert metrics["acc_always_negative"] == pytest.approx(0.5)
    assert len(metrics["ppv_ci"]) == 2 and len(metrics["npv_ci"]) == 2
    assert len(metrics["specificity_ci"]) == 2
    assert len(metrics["auprc_ci"]) == 2
    assert metrics["sensitivity"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["specificity"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["prevalence"] == pytest.approx(0.5)
    assert metrics["n_pos"] == 3 and metrics["n_neg"] == 3
    assert len(metrics["auroc_ci"]) == 2

    csv_path = tmp_path / "classification_resnet_test.csv"
    pd.DataFrame([metrics]).to_csv(csv_path, index=False)
    frame = pd.read_csv(csv_path)
    for column in (
        "auprc",
        "sensitivity",
        "specificity",
        "prevalence",
        "n_pos",
        "n_neg",
        "ppv",
        "npv",
        "ppv_ci",
        "npv_ci",
        "mcc",
        "balanced_acc",
        "brier",
        "brier_reference",
        "auprc_ci",
        "acc_always_negative",
        "specificity_ci",
    ):
        assert column in frame.columns
    assert frame.loc[0, "auprc"] == pytest.approx(0.7556, abs=1e-4)
    assert frame.loc[0, "sensitivity"] == pytest.approx(0.6667, abs=1e-4)
    assert frame.loc[0, "specificity"] == pytest.approx(0.6667, abs=1e-4)
    assert frame.loc[0, "n_pos"] == 3

    payload = json.loads(json.dumps(metrics, allow_nan=False))
    assert payload["auprc"] == pytest.approx(0.7556, abs=1e-4)
    assert payload["sensitivity"] == pytest.approx(0.6667, abs=1e-4)
    assert payload["auroc_ci"][0] <= payload["auroc_ci"][1]


def test_eval_res_single_class_writes_null_not_fabricated_numbers(
    monkeypatch, tmp_path
):
    # E3-like positive-only cohort: no AUROC, no AUPRC, no specificity at tau.
    pred_df, metrics = _run_eval_res(
        monkeypatch, tmp_path, [1, 1, 1], [0.2, 0.6, 0.9], 0.5
    )

    assert list(pred_df["label"]) == [1, 1, 1]
    assert metrics["auc"] is None
    assert metrics["auprc"] is None
    assert metrics["specificity"] is None
    assert metrics["auroc_ci"] is None
    assert metrics["sensitivity"] == pytest.approx(0.6667, abs=1e-4)
    assert metrics["prevalence"] == 1.0
    assert metrics["n_pos"] == 3 and metrics["n_neg"] == 0
    # New §15 cells: only the all-positive side is defined.
    assert metrics["ppv"] == pytest.approx(1.0)
    assert metrics["npv"] == 0.0
    assert metrics["npv_ci"] == list(
        classification_eval.clopper_pearson_interval(0, 1)
    )
    assert metrics["mcc"] is None
    assert metrics["balanced_acc"] is None
    assert metrics["specificity_ci"] is None
    assert metrics["auprc_ci"] is None
    assert metrics["brier"] == pytest.approx(0.27)
    assert metrics["brier_reference"] == pytest.approx(0.0)
    assert metrics["acc_always_negative"] == 0.0

    payload = json.loads(json.dumps(metrics, allow_nan=False))
    assert payload["auc"] is None
    assert payload["auprc"] is None
    assert payload["specificity"] is None
    assert payload["auroc_ci"] is None

    csv_path = tmp_path / "classification_positive_only.csv"
    pd.DataFrame([metrics]).to_csv(csv_path, index=False)
    frame = pd.read_csv(csv_path)
    assert pd.isna(frame.loc[0, "auc"])
    assert pd.isna(frame.loc[0, "auprc"])
    assert pd.isna(frame.loc[0, "specificity"])
    assert frame.loc[0, "sensitivity"] == pytest.approx(0.6667, abs=1e-4)
    assert frame.loc[0, "n_neg"] == 0


# --------------------------------------------------------- protocol metric helpers §15


def test_clopper_pearson_interval_known_values():
    low, high = classification_eval.clopper_pearson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.3085, abs=1e-4)

    low, high = classification_eval.clopper_pearson_interval(10, 10)
    assert low == pytest.approx(0.6915, abs=1e-4)
    assert high == 1.0

    low, high = classification_eval.clopper_pearson_interval(5, 10)
    assert low == pytest.approx(0.1871, abs=1e-4)
    assert high == pytest.approx(0.8129, abs=1e-4)

    # n=0 has no estimable proportion; it is None, never a fabricated interval.
    assert classification_eval.clopper_pearson_interval(0, 0) == (None, None)
    with pytest.raises(ValueError):
        classification_eval.clopper_pearson_interval(3, 2)


def test_threshold_metrics_hand_computed():
    # 5 positives, 5 negatives; at 0.5 (inclusive) -> 3 TP, 2 FP, 2 FN, 3 TN.
    labels = np.array([1, 1, 1, 0, 0, 1, 0, 1, 0, 0])
    probs = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    metrics = classification_eval.threshold_metrics(labels, probs, 0.5)

    assert metrics["threshold"] == 0.5
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (3, 2, 2, 3)
    assert metrics["sensitivity"] == pytest.approx(3.0 / 5.0)
    assert metrics["specificity"] == pytest.approx(3.0 / 5.0)
    assert metrics["ppv"] == pytest.approx(3.0 / 5.0)
    assert metrics["npv"] == pytest.approx(3.0 / 5.0)
    assert metrics["acc"] == pytest.approx(6.0 / 10.0)
    assert metrics["f1"] == pytest.approx(6.0 / 10.0)
    assert metrics["mcc"] == pytest.approx(0.2)
    assert metrics["balanced_acc"] == pytest.approx(0.6)
    assert metrics["acc_always_negative"] == pytest.approx(0.5)
    # Intervals are [lo, hi] lists from the exact binomial interval.
    assert metrics["sensitivity_ci"] == list(
        classification_eval.clopper_pearson_interval(3, 5)
    )
    assert metrics["specificity_ci"] == list(
        classification_eval.clopper_pearson_interval(3, 5)
    )
    assert metrics["ppv_ci"] == list(
        classification_eval.clopper_pearson_interval(3, 5)
    )
    assert metrics["npv_ci"] == list(
        classification_eval.clopper_pearson_interval(3, 5)
    )


def test_threshold_metrics_zero_denominators_are_none():
    # All positives predicted positive: specificity/NPV/MCC/balanced accuracy have
    # no negative side at all.
    all_pos = classification_eval.threshold_metrics([1, 1], [0.9, 0.9], 0.5)
    assert all_pos["specificity"] is None
    assert all_pos["specificity_ci"] is None
    assert all_pos["npv"] is None
    assert all_pos["npv_ci"] is None
    assert all_pos["mcc"] is None
    assert all_pos["balanced_acc"] is None
    assert all_pos["ppv"] == pytest.approx(1.0)
    assert all_pos["ppv_ci"] == list(
        classification_eval.clopper_pearson_interval(2, 2)
    )
    assert all_pos["acc_always_negative"] == 0.0

    # All negatives: sensitivity/PPV/MCC/balanced accuracy are undefined.
    all_neg = classification_eval.threshold_metrics([0, 0], [0.1, 0.4], 0.5)
    assert all_neg["sensitivity"] is None
    assert all_neg["sensitivity_ci"] is None
    assert all_neg["ppv"] is None
    assert all_neg["ppv_ci"] is None
    assert all_neg["mcc"] is None
    assert all_neg["balanced_acc"] is None
    assert all_neg["acc_always_negative"] == 1.0

    # No positive prediction and no positive label: F1's denominator is zero.
    empty = classification_eval.threshold_metrics([0, 0], [0.1, 0.4], 0.5)
    assert empty["f1"] is None
    assert empty["tn"] == 2

    # n=0 has no defined rate; every denominator-free cell is None, never 0/NaN.
    zero = classification_eval.threshold_metrics([], [], 0.5)
    assert (zero["tp"], zero["fp"], zero["fn"], zero["tn"]) == (0, 0, 0, 0)
    for key in (
        "sensitivity",
        "sensitivity_ci",
        "specificity",
        "specificity_ci",
        "ppv",
        "ppv_ci",
        "npv",
        "npv_ci",
        "acc",
        "f1",
        "mcc",
        "balanced_acc",
        "acc_always_negative",
    ):
        assert zero[key] is None
    assert classification_eval.brier_metrics([], []) == {
        "brier": None,
        "brier_reference": None,
    }
    assert classification_eval.bootstrap_metric_ci(
        [], [], "brier", n_bootstrap=5
    ) == {"ci": None, "n_requested": 5, "n_used": 0}


def test_threshold_metrics_mcc_large_cohort_does_not_overflow():
    # 100k positives + 100k negatives, perfectly separated: all four confusion-sum
    # factors are 100k, so their int64 product (1e20) overflows and only a float
    # product keeps MCC at 1.0 (a wrapped int64 product would give a wrong value).
    labels = np.array([1] * 100_000 + [0] * 100_000)
    probs = np.array([0.9] * 100_000 + [0.1] * 100_000)
    metrics = classification_eval.threshold_metrics(labels, probs, 0.5)

    assert metrics["mcc"] == pytest.approx(1.0)
    assert metrics["balanced_acc"] == pytest.approx(1.0)
    # The additive cell in the legacy helper has its own MCC implementation.
    legacy = classification_eval.binary_classification_metrics(labels, probs, 0.5)
    assert legacy["mcc"] == pytest.approx(1.0)
    assert legacy["balanced_acc"] == pytest.approx(1.0)
    assert legacy["acc_always_negative"] == pytest.approx(0.5)


def test_brier_metrics_hand_computed():
    metrics = classification_eval.brier_metrics([0, 1], [0.2, 0.8])
    assert metrics["brier"] == pytest.approx(0.04)
    assert metrics["brier_reference"] == pytest.approx(0.25)

    three = classification_eval.brier_metrics([1, 1, 0], [0.9, 0.6, 0.2])
    assert three["brier"] == pytest.approx(0.07)
    assert three["brier_reference"] == pytest.approx(2.0 / 9.0)


def test_binary_classification_metrics_adds_protocol_cells_additively():
    metrics = classification_eval.binary_classification_metrics(LABELS, PROBS, TAU)

    # Existing keys/values are untouched.
    assert metrics["acc"] == pytest.approx(4.0 / 6.0)
    assert metrics["f1"] == pytest.approx(4.0 / 6.0)
    assert metrics["sensitivity"] == pytest.approx(2.0 / 3.0)
    assert metrics["specificity"] == pytest.approx(2.0 / 3.0)
    # New cells agree with the single-operating-point helper at the same tau.
    for key in (
        "mcc",
        "balanced_acc",
        "brier",
        "brier_reference",
        "acc_always_negative",
    ):
        assert key in metrics
    assert metrics["mcc"] == pytest.approx(1.0 / 3.0)
    assert metrics["balanced_acc"] == pytest.approx(2.0 / 3.0)
    assert metrics["acc_always_negative"] == pytest.approx(0.5)
    assert metrics["brier"] == pytest.approx(0.18666666666666668)
    assert metrics["brier_reference"] == pytest.approx(0.25)


def test_bootstrap_metric_ci_is_seeded_and_skips_single_class_resamples():
    labels = np.array([1, 0, 0, 0, 0, 0])
    probs = np.array([0.9, 0.6, 0.5, 0.4, 0.3, 0.2])

    first = classification_eval.bootstrap_metric_ci(
        labels, probs, "auprc", n_bootstrap=25, seed=7
    )
    second = classification_eval.bootstrap_metric_ci(
        labels, probs, "auprc", n_bootstrap=25, seed=7
    )
    assert first == second
    assert first["n_requested"] == 25
    assert 0 < first["n_used"] <= 25
    # One positive in six samples: some resamples contain no positive and are skipped.
    assert first["n_used"] < first["n_requested"]
    assert len(first["ci"]) == 2
    assert first["ci"][0] <= first["ci"][1]

    brier_first = classification_eval.bootstrap_metric_ci(
        labels, probs, "brier", n_bootstrap=25, seed=7
    )
    brier_second = classification_eval.bootstrap_metric_ci(
        labels, probs, "brier", n_bootstrap=25, seed=7
    )
    assert brier_first == brier_second
    assert brier_first["n_used"] < brier_first["n_requested"]
    assert brier_first["ci"][0] <= brier_first["ci"][1]

    with pytest.raises(ValueError):
        classification_eval.bootstrap_metric_ci(labels, probs, "auroc")


def test_patient_cluster_bootstrap_is_seeded_and_rejects_auroc():
    labels = np.array([1, 0, 1, 0, 1, 1, 0, 0])
    probs = np.array([0.9, 0.2, 0.8, 0.7, 0.55, 0.4, 0.6, 0.1])
    patients = np.array(["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"])

    first = classification_eval.cluster_bootstrap_metric_ci(
        labels, probs, patients, "auprc", n_bootstrap=50, seed=7
    )
    second = classification_eval.cluster_bootstrap_metric_ci(
        labels, probs, patients, "auprc", n_bootstrap=50, seed=7
    )
    assert first == second
    assert first["n_clusters"] == 4
    assert 0 < first["n_used"] <= 50
    assert first["ci"][0] <= first["ci"][1]

    rates = classification_eval.cluster_bootstrap_threshold_ci(
        labels, probs, patients, 0.5, n_bootstrap=50, seed=7
    )
    assert rates["n_clusters"] == 4
    for key in ("sensitivity_ci", "specificity_ci", "ppv_ci", "npv_ci"):
        assert rates[key][0] <= rates[key][1]

    # AUROC deliberately has no clustered variant: the single-model interval stays
    # image-level and must not be mislabelled as patient-aware.
    with pytest.raises(ValueError, match="AUROC"):
        classification_eval.cluster_bootstrap_metric_ci(
            labels, probs, patients, "auroc"
        )
    with pytest.raises(ValueError):
        classification_eval.cluster_bootstrap_metric_ci(
            labels, probs, np.array(["p0"] * 7 + [""]), "brier"
        )


def test_eval_res_patient_unit_keeps_auroc_image_and_clusters_the_rest(
    monkeypatch, tmp_path
):
    labels = np.array([1, 0, 1, 0, 1, 1])
    probs = np.array([0.9, 0.2, 0.8, 0.7, 0.55, 0.4])
    patients = np.array(["p0", "p0", "p1", "p1", "p2", "p2"])

    pred_df, metrics = _run_eval_res(
        monkeypatch,
        tmp_path,
        labels,
        probs,
        TAU,
        patients=patients,
        n_bootstrap=40,
        bootstrap_seed=9,
    )

    assert list(pred_df["image_id"]) == [f"id{i}" for i in range(labels.size)]
    assert metrics["uncertainty_unit"] == "patient"
    assert metrics["n_clusters"] == 3
    assert metrics["bootstrap"]["unit"] == "patient"
    assert metrics["bootstrap"]["n"] == 40
    assert metrics["bootstrap"]["seed"] == 9
    assert metrics["bootstrap"]["n_clusters"] == 3
    # The single-model AUROC interval is the documented image-level exception.
    assert metrics["auroc_ci_unit"] == "image"
    assert metrics["auroc_ci_cluster_aware"] is False
    assert metrics["bootstrap"]["auroc_unit"] == "image"
    # Rate intervals come from the patient bootstrap, not Clopper-Pearson.
    expected = classification_eval.cluster_bootstrap_threshold_ci(
        labels, probs, patients, TAU, n_bootstrap=40, seed=9
    )
    assert metrics["sensitivity_ci"] == pytest.approx(
        [round(value, 4) for value in expected["sensitivity_ci"]]
    )
    assert metrics["threshold_0_5"]["specificity_ci"] == pytest.approx(
        [
            round(value, 4)
            for value in classification_eval.cluster_bootstrap_threshold_ci(
                labels, probs, patients, 0.5, n_bootstrap=40, seed=9
            )["specificity_ci"]
        ]
    )

    # Empty ids must fail closed instead of collapsing into a shared cluster.
    with pytest.raises(ValueError, match="patient ids"):
        _run_eval_res(
            monkeypatch,
            tmp_path,
            labels,
            probs,
            TAU,
            patients=np.array(["p0", "p0", "p1", "p1", "p2", ""]),
        )


def test_validate_bootstrap_policy_rejects_truncating_and_out_of_range_inputs():
    validator = classification_eval.validate_bootstrap_policy
    assert validator(25, 0) == (25, 0)
    assert validator(np.int64(25), np.int64(7)) == (25, 7)
    for count, seed in ((0, 1), (-1, 1), (True, 1), (1.5, 1), (10, -1), (10, 2**32), (10, 1.7), (10, True)):
        with pytest.raises(ValueError):
            validator(count, seed)
