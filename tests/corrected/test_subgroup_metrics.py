"""E3 baseline subgroup metrics (P §11.1/§11.3).

Hand-computed three-group fixture plus a single-class group and an `unknown` bucket
(image without a demographics row / missing group value). No dataset, no model.
"""

import numpy as np
import pandas as pd
import pytest

from sharpness_matters.ptx.datasets.extract_demographics import subgroup_metrics

TAU = 0.5


@pytest.fixture
def predictions() -> pd.DataFrame:
    rows = [
        # A: two positives hit, one negative cleared.
        ("a1", 1, 0.90),
        ("a2", 1, 0.80),
        ("a3", 0, 0.20),
        # B: one positive hit, one missed; one negative cleared.
        ("b1", 0, 0.30),
        ("b2", 1, 0.20),
        ("b3", 1, 0.85),
        # C: the only positive hit; one negative cleared, one false positive.
        ("c1", 1, 0.60),
        ("c2", 0, 0.40),
        ("c3", 0, 0.70),
        # D: single-class (only positives).
        ("d1", 1, 0.90),
        ("d2", 1, 0.40),
        # No demographics row -> unknown; one row with a missing group value as well.
        ("u1", 1, 0.95),
        ("u2", 0, 0.05),
        ("u3", 0, 0.10),
    ]
    return pd.DataFrame(rows, columns=["image_id", "label", "prob"])


@pytest.fixture
def demographics() -> pd.DataFrame:
    rows = [
        ("a1", "A"),
        ("a2", "A"),
        ("a3", "A"),
        ("b1", "B"),
        ("b2", "B"),
        ("b3", "B"),
        ("c1", "C"),
        ("c2", "C"),
        ("c3", "C"),
        ("d1", "D"),
        ("d2", "D"),
        ("u3", np.nan),
    ]
    return pd.DataFrame(rows, columns=["image_id", "sex"])


def _row(frame: pd.DataFrame, group: str) -> pd.Series:
    return frame[frame["sex"] == group].iloc[0]


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple:
    from scipy.stats import beta

    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lower, upper


def test_group_counts_and_rates_are_hand_computed(predictions, demographics):
    frame = subgroup_metrics(predictions, demographics, "sex", TAU)

    assert list(frame["sex"]) == ["A", "B", "C", "D", "unknown"]
    assert set(frame.columns) == {
        "sex",
        "n",
        "n_pos",
        "prevalence",
        "auroc",
        "auroc_ci_lower",
        "auroc_ci_upper",
        "sensitivity",
        "sensitivity_ci_lower",
        "sensitivity_ci_upper",
        "specificity",
        "specificity_ci_lower",
        "specificity_ci_upper",
        "fpr",
        "fpr_ci_lower",
        "fpr_ci_upper",
    }

    group_a = _row(frame, "A")
    assert (group_a["n"], group_a["n_pos"]) == (3, 2)
    assert group_a["prevalence"] == pytest.approx(2 / 3)
    assert group_a["sensitivity"] == pytest.approx(1.0)
    assert group_a["specificity"] == pytest.approx(1.0)
    assert group_a["fpr"] == pytest.approx(0.0)
    assert group_a["auroc"] == pytest.approx(1.0)
    assert group_a["sensitivity_ci_lower"] == pytest.approx(_clopper_pearson(2, 2)[0])
    assert group_a["sensitivity_ci_upper"] == pytest.approx(1.0)
    assert group_a["specificity_ci_lower"] == pytest.approx(_clopper_pearson(1, 1)[0])
    assert group_a["fpr_ci_lower"] == pytest.approx(0.0)
    assert group_a["fpr_ci_upper"] == pytest.approx(1.0 - _clopper_pearson(1, 1)[0])

    group_b = _row(frame, "B")
    assert (group_b["n"], group_b["n_pos"]) == (3, 2)
    assert group_b["sensitivity"] == pytest.approx(0.5)
    assert group_b["specificity"] == pytest.approx(1.0)
    assert group_b["auroc"] == pytest.approx(0.5)

    group_c = _row(frame, "C")
    assert (group_c["n"], group_c["n_pos"]) == (3, 1)
    assert group_c["prevalence"] == pytest.approx(1 / 3)
    assert group_c["sensitivity"] == pytest.approx(1.0)
    assert group_c["specificity"] == pytest.approx(0.5)
    assert group_c["fpr"] == pytest.approx(0.5)
    assert group_c["fpr_ci_lower"] == pytest.approx(
        1.0 - _clopper_pearson(1, 2)[1]
    )
    assert group_c["fpr_ci_upper"] == pytest.approx(
        1.0 - _clopper_pearson(1, 2)[0]
    )
    assert group_c["auroc"] == pytest.approx(0.5)


def test_single_class_group_has_no_auroc_or_specificity(predictions, demographics):
    frame = subgroup_metrics(predictions, demographics, "sex", TAU)

    group_d = _row(frame, "D")

    assert (group_d["n"], group_d["n_pos"]) == (2, 2)
    assert group_d["prevalence"] == pytest.approx(1.0)
    assert group_d["auroc"] is None
    assert group_d["auroc_ci_lower"] is None
    assert group_d["auroc_ci_upper"] is None
    assert group_d["sensitivity"] == pytest.approx(0.5)
    assert group_d["sensitivity_ci_lower"] == pytest.approx(_clopper_pearson(1, 2)[0])
    assert group_d["specificity"] is None
    assert group_d["fpr"] is None
    assert group_d["fpr_ci_lower"] is None


def test_missing_demographics_rows_become_one_unknown_group(predictions, demographics):
    """A missing join row and a NaN group value both land in `unknown`, not dropped."""
    frame = subgroup_metrics(predictions, demographics, "sex", TAU)

    unknown = _row(frame, "unknown")

    assert (unknown["n"], unknown["n_pos"]) == (3, 1)
    assert unknown["prevalence"] == pytest.approx(1 / 3)
    assert unknown["sensitivity"] == pytest.approx(1.0)
    assert unknown["specificity"] == pytest.approx(1.0)
    assert unknown["auroc"] == pytest.approx(1.0)
    assert int(frame["n"].sum()) == len(predictions)


def test_auroc_interval_is_seeded_and_deterministic(predictions, demographics):
    first = subgroup_metrics(predictions, demographics, "sex", TAU)
    second = subgroup_metrics(predictions, demographics, "sex", TAU)

    pd.testing.assert_frame_equal(first, second)
    for _, row in first.iterrows():
        if row["auroc"] is None:
            continue
        assert row["auroc_ci_lower"] <= row["auroc"] <= row["auroc_ci_upper"]


def test_empty_demographics_puts_every_prediction_in_unknown(predictions):
    frame = subgroup_metrics(
        predictions, pd.DataFrame(columns=["image_id", "sex"]), "sex", TAU
    )

    assert list(frame["sex"]) == ["unknown"]
    assert int(frame["n"].iloc[0]) == len(predictions)


def test_invalid_inputs_raise(predictions, demographics):
    with pytest.raises(ValueError, match="missing column"):
        subgroup_metrics(predictions, demographics, "age_group", TAU)

    with pytest.raises(ValueError, match="missing column"):
        subgroup_metrics(predictions.drop(columns=["prob"]), demographics, "sex", TAU)

    duplicated = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="one row per image"):
        subgroup_metrics(duplicated, demographics, "sex", TAU)


def test_alpha_applies_to_every_clopper_pearson_interval(predictions, demographics):
    """alpha != 0.05 must move sensitivity/specificity/FPR, not only the AUROC."""
    default = subgroup_metrics(predictions, demographics, "sex", TAU)
    relaxed = subgroup_metrics(predictions, demographics, "sex", TAU, alpha=0.10)

    group_a = _row(relaxed, "A")
    sens_lower = _clopper_pearson(2, 2, alpha=0.10)[0]
    spec_lower = _clopper_pearson(1, 1, alpha=0.10)[0]
    assert group_a["sensitivity_ci_lower"] == pytest.approx(sens_lower)
    assert group_a["sensitivity_ci_upper"] == pytest.approx(1.0)
    assert group_a["specificity_ci_lower"] == pytest.approx(spec_lower)
    assert group_a["fpr_ci_lower"] == pytest.approx(0.0)
    assert group_a["fpr_ci_upper"] == pytest.approx(1.0 - spec_lower)
    # The 0.05 default is a different interval, so alpha really propagated.
    assert group_a["sensitivity_ci_lower"] != pytest.approx(
        _row(default, "A")["sensitivity_ci_lower"]
    )


def test_categorical_age_bands_with_missing_rows_do_not_raise(predictions):
    """`pd.cut` category + missing age row + missing demographics row -> unknown."""
    ages = pd.DataFrame(
        [
            ("a1", 20.0),
            ("a2", 70.0),
            ("a3", np.nan),
            ("b1", 35.0),
        ],
        columns=["image_id", "age"],
    )
    ages["age_group"] = pd.cut(
        ages["age"],
        bins=[0, 18, 30, 45, 60, 75, 100],
        labels=["0-17", "18-29", "30-44", "45-59", "60-74", "75+"],
        right=False,
    )

    frame = subgroup_metrics(predictions, ages, "age_group", TAU)

    assert list(frame["age_group"]) == ["18-29", "30-44", "60-74", "unknown"]
    unknown = frame[frame["age_group"] == "unknown"].iloc[0]
    # a3 has a missing age; the other ten images have no demographics row.
    assert int(unknown["n"]) == len(predictions) - 3
    assert int(unknown["n_pos"]) == 6
    assert int(frame["n"].sum()) == len(predictions)


def test_undefined_metrics_are_literal_none_not_nan(predictions, demographics):
    frame = subgroup_metrics(predictions, demographics, "sex", TAU)

    group_d = _row(frame, "D")

    assert group_d["auroc"] is None
    assert group_d["specificity"] is None
    assert group_d["specificity_ci_lower"] is None
    assert group_d["fpr"] is None
    assert group_d["fpr_ci_upper"] is None
    assert frame["auroc"].isna().sum() == 1
    assert frame.to_dict(orient="records")[3]["auroc"] is None
    # Defined values stay floats, not strings/objects from the None fill.
    assert isinstance(_row(frame, "A")["sensitivity"], float)
