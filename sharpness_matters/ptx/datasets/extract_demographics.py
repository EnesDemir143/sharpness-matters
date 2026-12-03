"""
Demographic Analysis for VinBig and SIIM-ACR Datasets

This script analyzes the demographic distribution (age and sex) of medical imaging datasets
using the VinDataset or ChestXrayDataset (SIIM-ACR) classes. It generates comprehensive statistics and visualizations.

Usage:
    # Analyze VinDR dataset (an ID+label manifest is required in stage 2)
    python sharpness_matters/ptx/datasets/extract_demographics.py \
        --dataset vindr --vindr-manifest manifests/reference_like_combined.csv
    
    # Analyze SIIM-ACR dataset (test split by default)
    python sharpness_matters/ptx/datasets/extract_demographics.py --dataset siim_acr
    
    # Analyze SIIM-ACR train split
    python sharpness_matters/ptx/datasets/extract_demographics.py --dataset siim_acr --split train
    
    # Analyze both train and test splits of SIIM-ACR
    python sharpness_matters/ptx/datasets/extract_demographics.py --dataset siim_acr --split both
    
    # Specify output directory
    python sharpness_matters/ptx/datasets/extract_demographics.py --dataset siim_acr --split both --output-dir /path/to/output
"""

import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import argparse
import numpy as np
from typing import Dict, Tuple, Any, Optional
from sklearn.metrics import roc_auc_score


from sharpness_matters.ptx.datasets.vin_dataset import VinDataset
from sharpness_matters.ptx.datasets.siim_acr_dataset import ChestXrayDataset
from sharpness_matters.ptx.utils.classification_eval import (
    clopper_pearson_interval,
    threshold_metrics,
)
from sharpness_matters.ptx.utils.logging_utils import initialize_logger
from sharpness_matters.config.load_config import cfg

logger = initialize_logger(level="info")
HOME = Path(__file__).resolve().parent.parent
SIIM_ROOT_DIR = cfg.ptx.siim_acr.root_dir
SIIM_TRAIN_DICOM_SUBDIR = "dicom-images-train"
VINDR_ROOT_DIR = cfg.ptx.vindr.root_dir


def dedupe_demographics_by_image_id(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, int]:
    """Collapse duplicate ``image_id`` rows; returns (frame, removed row count).

    # B (Section 10.2): the author's VinDr derivation counts an ID that is in both
    #   the negative and the positive list twice (PTX-03), and the E5 reference-like
    #   manifest reproduces that on purpose. Demographic denominators are reported
    #   over unique images, so duplicates are removed here (first row kept) and the
    #   removed count is returned for the record.
    #   check: tests/corrected/test_data.py::test_demographics_dedupe_by_image_id
    """
    if "image_id" not in df.columns:
        return df, 0
    before = len(df)
    deduped = df.drop_duplicates(subset="image_id", keep="first").reset_index(drop=True)
    return deduped, before - len(deduped)


UNKNOWN_GROUP = "unknown"


def _auroc_with_bootstrap_ci(
    labels: np.ndarray,
    probs: np.ndarray,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """AUROC plus a seeded percentile bootstrap interval.

    A group with a single class, or an interval whose resamples never retain both
    classes, returns `None` instead of a fabricated value. The RNG is
    `numpy.random.RandomState(seed)` (legacy MT19937, local state), so repeated calls on
    the same group are byte-identical.
    """
    labels = np.asarray(labels).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    if labels.size == 0 or np.unique(labels).size < 2:
        return None, None, None
    auroc = float(roc_auc_score(labels, probs))
    rng = np.random.RandomState(int(seed))
    n = int(labels.size)
    values = []
    for _ in range(int(n_bootstrap)):
        indices = rng.randint(0, n, size=n)
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size < 2:
            continue
        values.append(float(roc_auc_score(sampled_labels, probs[indices])))
    if not values:
        return auroc, None, None
    lower, upper = np.percentile(
        np.asarray(values), [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return auroc, float(lower), float(upper)


SUBGROUP_METRIC_COLUMNS = [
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
]


def subgroup_metrics(
    pred_df: pd.DataFrame,
    demo_df: pd.DataFrame,
    by: str,
    tau: float,
    id_col: str = "image_id",
    label_col: str = "label",
    prob_col: str = "prob",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Per-group classification metrics for one demographic column.

    Pure function: no file is written and no output path is assumed (the output path of
    a subgroup table is still open). `pred_df` supplies one row per image
    (`id_col`, `label_col`, `prob_col`) and `demo_df` supplies `id_col` plus the
    grouping column `by` (e.g. `age_group`, `sex`). The two are joined on `id_col`
    (demographics deduplicated on the first row per image); an image without a
    demographics row, or with a missing `by` value, is reported as the `unknown` group.

    Each returned row carries `n`, `n_pos`, `prevalence`, the AUROC with a two-sided
    percentile bootstrap interval (fixed seed 42), and the `tau` operating point from
    `classification_eval.threshold_metrics`: sensitivity and specificity with their
    exact Clopper-Pearson intervals, and `fpr = 1 - specificity` with the mirrored
    interval (`1 - upper`, `1 - lower`). `alpha` applies to every interval, including
    the sensitivity/specificity/FPR bounds (recomputed here because
    `threshold_metrics` fixes alpha=0.05). A categorical `by` (this module's `pd.cut`
    age bands) is grouped on its plain values. Every value whose denominator is empty,
    and every AUROC of a single-class group, is undefined and stored as a literal
    `None` (object-dtype metric columns; no NaN coercion).

    P §11.3 note: tube/drain and projection variables do not exist in the VinDr and
    SIIM-ACR exports this module reads, so they are recorded as 'doğrulanamadı' in the
    protocol and are not annotated here; only the columns actually present in `demo_df`
    can be grouped.
    """
    for column in (id_col, label_col, prob_col):
        if column not in pred_df.columns:
            raise ValueError(f"pred_df is missing column {column!r}")
    for column in (id_col, by):
        if column not in demo_df.columns:
            raise ValueError(f"demo_df is missing column {column!r}")
    if pred_df[id_col].duplicated().any():
        raise ValueError(
            f"pred_df must hold one row per image; column {id_col!r} repeats"
        )

    predictions = pred_df[[id_col, label_col, prob_col]].copy()
    demographics = demo_df[[id_col, by]].drop_duplicates(subset=id_col, keep="first")
    merged = predictions.merge(demographics, on=id_col, how="left")
    # A categorical `by` (e.g. this module's `pd.cut` age bands) cannot take the new
    # 'unknown' category, so grouping runs on the plain object values.
    group_values = merged[by]
    if isinstance(group_values.dtype, pd.CategoricalDtype):
        group_values = group_values.astype(object)
    groups = group_values.where(group_values.notna(), UNKNOWN_GROUP)

    rows = []
    ordered_groups = sorted(
        groups.unique(), key=lambda value: (value == UNKNOWN_GROUP, str(value))
    )
    for value in ordered_groups:
        subset = merged[groups == value]
        labels = subset[label_col].to_numpy()
        probs = subset[prob_col].to_numpy(dtype=np.float64)
        n = int(len(subset))
        n_pos = int(np.count_nonzero(labels == 1))
        operating = threshold_metrics(labels, probs, float(tau))
        auroc, auroc_lower, auroc_upper = _auroc_with_bootstrap_ci(
            labels, probs, alpha=alpha
        )
        # `threshold_metrics` fixes alpha=0.05; the requested alpha is applied here.
        sensitivity_ci = (
            clopper_pearson_interval(
                operating["tp"], operating["tp"] + operating["fn"], alpha=alpha
            )
            if n_pos
            else None
        )
        specificity_ci = (
            clopper_pearson_interval(
                operating["tn"], operating["tn"] + operating["fp"], alpha=alpha
            )
            if operating["tn"] + operating["fp"]
            else None
        )
        specificity = operating["specificity"]
        fpr = None if specificity is None else 1.0 - specificity
        fpr_ci = (
            None
            if specificity_ci is None
            else [1.0 - specificity_ci[1], 1.0 - specificity_ci[0]]
        )
        rows.append(
            {
                by: value,
                "n": n,
                "n_pos": n_pos,
                "prevalence": (float(n_pos) / n) if n else None,
                "auroc": auroc,
                "auroc_ci_lower": auroc_lower,
                "auroc_ci_upper": auroc_upper,
                "sensitivity": operating["sensitivity"],
                "sensitivity_ci_lower": (
                    None if sensitivity_ci is None else sensitivity_ci[0]
                ),
                "sensitivity_ci_upper": (
                    None if sensitivity_ci is None else sensitivity_ci[1]
                ),
                "specificity": specificity,
                "specificity_ci_lower": (
                    None if specificity_ci is None else specificity_ci[0]
                ),
                "specificity_ci_upper": (
                    None if specificity_ci is None else specificity_ci[1]
                ),
                "fpr": fpr,
                "fpr_ci_lower": None if fpr_ci is None else fpr_ci[0],
                "fpr_ci_upper": None if fpr_ci is None else fpr_ci[1],
            }
        )
    return _frame_with_literal_none(rows, [by] + SUBGROUP_METRIC_COLUMNS)


def _frame_with_literal_none(
    rows: list, columns: list
) -> pd.DataFrame:
    """Build the subgroup frame, keeping undefined metrics as literal `None`.

    `pandas` coerces `None` in a float column to NaN; the metric columns are stored as
    object dtype and every NaN is replaced by `None`, so "undefined" survives a
    `to_dict`/JSON round trip as the protocol requires. Counts and prevalence stay
    numeric.
    """
    frame = pd.DataFrame(rows, columns=columns)
    for column in columns:
        if column in ("n", "n_pos", "prevalence"):
            continue
        frame[column] = frame[column].astype(object).where(frame[column].notna(), None)
    return frame


def analyze_demographics(
    dataset: Any, dataset_name: str = "Unknown", output_dir: str = f"{HOME}/output"
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Analyze the demographic distribution of a medical imaging dataset.

    Args:
        dataset (Any): Dataset instance (VinDataset or ChestXrayDataset)
        dataset_name (str): Name of the dataset for labeling outputs
        output_dir (str): Directory to save results and plots

    Returns:
        Tuple[Dict[str, Any], pd.DataFrame]: Dictionary containing all demographic statistics and DataFrame with demographics data
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Extracting demographics from {dataset_name} dataset...")
    demographics = dataset.get_all_demographics()

    # Convert to DataFrame for easier analysis
    df = pd.DataFrame(demographics)

    # B (Section 10.2): demographics are reported over unique image IDs. The E5
    #   reference-like manifest keeps an ID that the author's lists counted twice
    #   (duplicate rows, Section 4.2), so the same image would otherwise enter the
    #   age/sex denominators twice.
    #   check: tests/corrected/test_data.py::test_demographics_dedupe_by_image_id
    df, duplicate_rows_removed = dedupe_demographics_by_image_id(df)
    if duplicate_rows_removed:
        logger.info(
            f"Removed {duplicate_rows_removed} duplicate image_id row(s); "
            "demographics are reported over unique image IDs"
        )

    # Ensure age column is properly typed
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    logger.info(f"Total samples: {len(df)}")
    logger.info(f"Samples with age data: {df['age'].notna().sum()}")
    logger.info(f"Samples with sex data: {df['sex'].notna().sum()}")

    # Basic statistics
    stats = {
        "dataset_name": dataset_name,
        "total_samples": len(df),
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "samples_with_age": int(df["age"].notna().sum()),
        "samples_with_sex": int(df["sex"].notna().sum()),
        "samples_with_both": int(df[["age", "sex"]].notna().all(axis=1).sum()),
        "positive_samples": int(df["label"].sum()),
        "negative_samples": int((df["label"] == 0).sum()),
    }

    logger.info(f"Basic stats: {stats}")

    # Age statistics
    age_stats = analyze_age_distribution(df, dataset_name, output_dir)
    stats.update(age_stats)

    # Sex statistics
    sex_stats = analyze_sex_distribution(df, dataset_name, output_dir)
    stats.update(sex_stats)

    # Cross-tabulation analysis
    crosstab_stats = analyze_crosstabs(df, dataset_name, output_dir)
    stats.update(crosstab_stats)

    # Save detailed demographics CSV
    output_csv = os.path.join(output_dir, f"{dataset_name.lower()}_demographics.csv")
    df.to_csv(output_csv, index=False)
    logger.info(f"Demographics saved to {output_csv}")

    # Save summary statistics
    output_json = os.path.join(
        output_dir, f"{dataset_name.lower()}_demographic_stats.json"
    )
    with open(output_json, "w") as f:
        json.dump(stats, f, indent=2, default=str)

    return stats, df


def analyze_age_distribution(
    df: pd.DataFrame, dataset_name: str, output_dir: str
) -> Dict[str, Any]:
    """
    Analyze age distribution and create visualizations.

    Args:
        df (pd.DataFrame): DataFrame containing demographics data
        dataset_name (str): Name of the dataset for labeling outputs
        output_dir (str): Directory to save results and plots

    Returns:
        Dict[str, Any]: Dictionary containing age statistics
    """
    age_stats = {}

    # Filter out missing age data
    age_data = df[df["age"].notna()]

    # Debug: Check age data types and values
    logger.info(f"Age data types: {age_data['age'].dtype}")
    logger.info(f"Age data sample: {age_data['age'].head(10).tolist()}")

    if len(age_data) > 0:
        age_stats["age_mean"] = float(age_data["age"].mean())
        age_stats["age_median"] = float(age_data["age"].median())
        age_stats["age_std"] = float(age_data["age"].std())
        age_stats["age_min"] = int(age_data["age"].min())
        age_stats["age_max"] = int(age_data["age"].max())
        age_stats["age_q25"] = float(age_data["age"].quantile(0.25))
        age_stats["age_q75"] = float(age_data["age"].quantile(0.75))

        # Age groups
        age_bins = [0, 18, 30, 45, 60, 75, 100]
        age_labels = ["0-17", "18-29", "30-44", "45-59", "60-74", "75+"]
        age_data["age_group"] = pd.cut(
            age_data["age"], bins=age_bins, labels=age_labels, right=False
        )
        age_group_counts_series = age_data["age_group"].value_counts()
        age_group_counts = age_group_counts_series.to_dict()
        age_stats["age_groups"] = {str(k): int(v) for k, v in age_group_counts.items()}

        # Visualizations
        plt.figure(figsize=(15, 5))

        # Age histogram
        plt.subplot(1, 3, 1)
        plt.hist(age_data["age"], bins=20, edgecolor="black", alpha=0.7)
        plt.title(f"{dataset_name} Age Distribution")
        plt.xlabel("Age (years)")
        plt.ylabel("Frequency")
        plt.grid(True, alpha=0.3)

        # Age by label (pneumothorax)
        plt.subplot(1, 3, 2)
        age_by_label = age_data.groupby("label")["age"].apply(list)
        labels = ["Negative", "Positive"]
        ages_by_label = [age_by_label.get(0, []), age_by_label.get(1, [])]
        plt.boxplot(ages_by_label, labels=labels)
        plt.title("Age Distribution by Pneumothorax Label")
        plt.ylabel("Age (years)")
        plt.grid(True, alpha=0.3)

        # Age groups bar plot
        plt.subplot(1, 3, 3)
        age_group_counts_series.plot(kind="bar")
        plt.title("Age Groups Distribution")
        plt.xlabel("Age Group")
        plt.ylabel("Count")
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"{dataset_name.lower()}_age_distribution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        logger.info(
            f"Age statistics: Mean={age_stats['age_mean']:.1f}, Median={age_stats['age_median']:.1f}"
        )
    else:
        logger.warning("No age data available for analysis")

    return age_stats


def analyze_sex_distribution(
    df: pd.DataFrame, dataset_name: str, output_dir: str
) -> Dict[str, Any]:
    """
    Analyze sex distribution and create visualizations.

    Args:
        df (pd.DataFrame): DataFrame containing demographics data
        dataset_name (str): Name of the dataset for labeling outputs
        output_dir (str): Directory to save results and plots

    Returns:
        Dict[str, Any]: Dictionary containing sex statistics
    """
    sex_stats = {}

    # Filter out missing sex data
    sex_data = df[df["sex"].notna()]

    if len(sex_data) > 0:
        sex_counts = sex_data["sex"].value_counts()
        sex_stats["sex_distribution"] = sex_counts.to_dict()
        sex_stats["sex_percentages"] = {
            k: float(v / len(sex_data) * 100) for k, v in sex_counts.items()
        }

        # Visualizations
        plt.figure(figsize=(12, 4))

        # Sex distribution pie chart
        plt.subplot(1, 3, 1)
        plt.pie(
            sex_counts.values, labels=sex_counts.index, autopct="%1.1f%%", startangle=90
        )
        plt.title(f"{dataset_name} Sex Distribution")

        # Sex by label
        plt.subplot(1, 3, 2)
        sex_label_crosstab = pd.crosstab(sex_data["sex"], sex_data["label"])
        sex_label_crosstab.plot(kind="bar")
        plt.title("Sex Distribution by Pneumothorax Label")
        plt.xlabel("Sex")
        plt.ylabel("Count")
        plt.legend(["Negative", "Positive"])
        plt.xticks(rotation=0)
        plt.grid(True, alpha=0.3)

        # Sex proportions by label
        plt.subplot(1, 3, 3)
        sex_label_proportions = pd.crosstab(
            sex_data["sex"], sex_data["label"], normalize="columns"
        )
        sex_label_proportions.plot(kind="bar")
        plt.title("Sex Proportions by Pneumothorax Label")
        plt.xlabel("Sex")
        plt.ylabel("Proportion")
        plt.legend(["Negative", "Positive"])
        plt.xticks(rotation=0)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"{dataset_name.lower()}_sex_distribution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        logger.info(f"Sex distribution: {sex_stats['sex_distribution']}")
    else:
        logger.warning("No sex data available for analysis")

    return sex_stats


def analyze_crosstabs(
    df: pd.DataFrame, dataset_name: str, output_dir: str
) -> Dict[str, Any]:
    """
    Analyze cross-tabulations between demographics and labels.

    Args:
        df (pd.DataFrame): DataFrame containing demographics data
        dataset_name (str): Name of the dataset for labeling outputs
        output_dir (str): Directory to save results and plots

    Returns:
        Dict[str, Any]: Dictionary containing cross-tabulation statistics
    """
    crosstab_stats = {}

    # Filter data with both age and sex
    complete_data = df[df[["age", "sex"]].notna().all(axis=1)]

    if len(complete_data) > 0:
        # Age groups for crosstab
        age_bins = [0, 30, 50, 70, 100]
        age_labels = ["0-29", "30-49", "50-69", "70+"]
        complete_data = complete_data.copy()
        complete_data["age_group"] = pd.cut(
            complete_data["age"], bins=age_bins, labels=age_labels, right=False
        )

        # Crosstabs
        age_sex_crosstab = pd.crosstab(complete_data["age_group"], complete_data["sex"])
        age_label_crosstab = pd.crosstab(
            complete_data["age_group"], complete_data["label"]
        )
        sex_label_crosstab = pd.crosstab(complete_data["sex"], complete_data["label"])

        # Store as dictionaries
        crosstab_stats["age_sex_crosstab"] = age_sex_crosstab.to_dict()
        crosstab_stats["age_label_crosstab"] = age_label_crosstab.to_dict()
        crosstab_stats["sex_label_crosstab"] = sex_label_crosstab.to_dict()

        # Visualizations
        plt.figure(figsize=(15, 5))

        # Age-Sex heatmap
        plt.subplot(1, 3, 1)
        sns.heatmap(age_sex_crosstab, annot=True, fmt="d", cmap="Blues")
        plt.title("Age Group × Sex")
        plt.ylabel("Age Group")
        plt.xlabel("Sex")

        # Age-Label heatmap
        plt.subplot(1, 3, 2)
        sns.heatmap(age_label_crosstab, annot=True, fmt="d", cmap="Oranges")
        plt.title("Age Group × Pneumothorax Label")
        plt.ylabel("Age Group")
        plt.xlabel("Label (0=Neg, 1=Pos)")

        # Sex-Label heatmap
        plt.subplot(1, 3, 3)
        sns.heatmap(sex_label_crosstab, annot=True, fmt="d", cmap="Greens")
        plt.title("Sex × Pneumothorax Label")
        plt.ylabel("Sex")
        plt.xlabel("Label (0=Neg, 1=Pos)")

        plt.tight_layout()
        plt.savefig(
            os.path.join(
                output_dir, f"{dataset_name.lower()}_demographic_crosstabs.png"
            ),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        logger.info("Cross-tabulation analysis completed")
    else:
        logger.warning("Insufficient data for cross-tabulation analysis")

    return crosstab_stats


def print_summary(stats: Dict[str, Any]) -> None:
    """
    Print a formatted summary of the demographic analysis.

    Args:
        stats (Dict[str, Any]): Dictionary containing demographic statistics
    """
    dataset_name = stats.get("dataset_name", "Unknown")
    print("\n" + "=" * 60)
    print(f"{dataset_name.upper()} DATASET DEMOGRAPHIC ANALYSIS SUMMARY")
    print("=" * 60)

    print(f"\nDATASET OVERVIEW:")
    print(f"  Total samples: {stats['total_samples']:,}")
    print(f"  Positive samples (pneumothorax): {stats['positive_samples']:,}")
    print(f"  Negative samples: {stats['negative_samples']:,}")
    print(
        f"  Samples with age data: {stats['samples_with_age']:,} ({stats['samples_with_age']/stats['total_samples']*100:.1f}%)"
    )
    print(
        f"  Samples with sex data: {stats['samples_with_sex']:,} ({stats['samples_with_sex']/stats['total_samples']*100:.1f}%)"
    )
    print(f"  Samples with both age & sex: {stats['samples_with_both']:,}")

    if "age_mean" in stats:
        print(f"\nAGE STATISTICS:")
        print(f"  Mean age: {stats['age_mean']:.1f} years")
        print(f"  Median age: {stats['age_median']:.1f} years")
        print(f"  Age range: {stats['age_min']} - {stats['age_max']} years")
        print(f"  Standard deviation: {stats['age_std']:.1f} years")

        if "age_groups" in stats:
            print(f"\nAGE GROUP DISTRIBUTION:")
            for group, count in stats["age_groups"].items():
                if group != "nan":
                    print(f"  {group}: {count:,}")

    if "sex_distribution" in stats:
        print(f"\nSEX DISTRIBUTION:")
        for sex, count in stats["sex_distribution"].items():
            percentage = stats["sex_percentages"][sex]
            print(f"  {sex}: {count:,} ({percentage:.1f}%)")

    print("\n" + "=" * 60)


def create_split_comparison(
    combined_df: pd.DataFrame, output_dir: str, dataset_name: str = "Dataset"
) -> None:
    """
    Create comparison visualizations between train and test splits.

    Args:
        combined_df (pd.DataFrame): Combined DataFrame with train/test splits
        output_dir (str): Directory to save output plots
        dataset_name (str): Name of the dataset for labeling
    """
    plt.figure(figsize=(15, 10))

    # Age distribution comparison
    plt.subplot(2, 3, 1)
    train_ages = combined_df[combined_df["split"] == "train"]["age"].dropna()
    test_ages = combined_df[combined_df["split"] == "test"]["age"].dropna()

    plt.hist(
        [train_ages, test_ages],
        bins=20,
        alpha=0.7,
        label=["Train", "Test"],
        edgecolor="black",
    )
    plt.title("Age Distribution: Train vs Test")
    plt.xlabel("Age (years)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Age boxplot comparison
    plt.subplot(2, 3, 2)
    age_data_by_split = [train_ages, test_ages]
    plt.boxplot(age_data_by_split, labels=["Train", "Test"])
    plt.title("Age Distribution: Train vs Test")
    plt.ylabel("Age (years)")
    plt.grid(True, alpha=0.3)

    # Sex distribution comparison
    plt.subplot(2, 3, 3)
    sex_split_crosstab = pd.crosstab(
        combined_df["sex"], combined_df["split"], normalize="columns"
    )
    sex_split_crosstab.plot(kind="bar", ax=plt.gca())
    plt.title("Sex Distribution: Train vs Test")
    plt.xlabel("Sex")
    plt.ylabel("Proportion")
    plt.xticks(rotation=0)
    plt.legend(["Test", "Train"])
    plt.grid(True, alpha=0.3)

    # Label distribution comparison
    plt.subplot(2, 3, 4)
    label_split_crosstab = pd.crosstab(
        combined_df["label"], combined_df["split"], normalize="columns"
    )
    label_split_crosstab.plot(kind="bar", ax=plt.gca())
    plt.title("Label Distribution: Train vs Test")
    plt.xlabel("Label (0=Neg, 1=Pos)")
    plt.ylabel("Proportion")
    plt.xticks(rotation=0)
    plt.legend(["Test", "Train"])
    plt.grid(True, alpha=0.3)

    # Age by label and split
    plt.subplot(2, 3, 5)
    for split in ["train", "test"]:
        split_data = combined_df[combined_df["split"] == split]
        age_by_label = split_data.groupby("label")["age"].apply(list)
        ages_neg = age_by_label.get(0, [])
        ages_pos = age_by_label.get(1, [])

        if ages_neg:
            plt.boxplot(
                [ages_neg],
                positions=[0 if split == "train" else 0.4],
                widths=0.3,
                patch_artist=True,
                boxprops=dict(
                    facecolor="lightblue" if split == "train" else "lightcoral"
                ),
            )
        if ages_pos:
            plt.boxplot(
                [ages_pos],
                positions=[1 if split == "train" else 1.4],
                widths=0.3,
                patch_artist=True,
                boxprops=dict(
                    facecolor="lightblue" if split == "train" else "lightcoral"
                ),
            )

    plt.title("Age by Label and Split")
    plt.ylabel("Age (years)")
    plt.xticks([0.2, 1.2], ["Negative", "Positive"])
    plt.grid(True, alpha=0.3)

    # Sample size comparison
    plt.subplot(2, 3, 6)
    split_counts = combined_df["split"].value_counts()
    plt.bar(split_counts.index, split_counts.values, color=["lightblue", "lightcoral"])
    plt.title("Sample Size: Train vs Test")
    plt.xlabel("Split")
    plt.ylabel("Count")
    for i, v in enumerate(split_counts.values):
        plt.text(i, v + max(split_counts.values) * 0.01, str(v), ha="center")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    filename = f'{dataset_name.lower().replace("-", "_").replace(" ", "_")}_split_comparison.png'
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches="tight")
    plt.close()

    logger.info("Split comparison visualization saved")


def load_siim_dataset(split: str = "test") -> Any:
    """
    Load SIIM-ACR dataset with default parameters.

    Args:
        split (str): Data split to load ('train' or 'test')

    Returns:
        Any: ChestXrayDataset instance
    """
    # B (Section 10.3 / Y10): the archive may hold a second, nested copy of itself
    #   (`<root>/pneumothorax/dicom-images-train`). A recursive scan from the root
    #   maps every ImageId to two files and the ambiguity check rejects the cohort,
    #   so only the top-level `dicom-images-train/<study>/<series>/<id>.dcm` tree
    #   is indexed, the same pattern the training and evaluation paths use.
    #   check: tests/corrected/test_demographics_siim.py
    dicom_dir = os.path.join(SIIM_ROOT_DIR, SIIM_TRAIN_DICOM_SUBDIR)
    label_dir = os.path.join(SIIM_ROOT_DIR, "train-rle.csv")

    import glob

    file_paths = sorted(glob.glob(os.path.join(dicom_dir, "*", "*", "*.dcm")))

    if not file_paths:
        raise FileNotFoundError(f"No DICOM files found in {dicom_dir}")

    if not os.path.exists(label_dir):
        raise FileNotFoundError(f"Label file not found at {label_dir}")

    logger.info(f"Found {len(file_paths)} DICOM files")

    dataset = ChestXrayDataset(
        file_paths=file_paths,
        label_dir=label_dir,
        img_size=224,
        split=split,  # Use specified split
        test_size=0.1,
    )

    return dataset


def main() -> None:
    """Main function to run the demographic analysis."""
    parser = argparse.ArgumentParser(
        description="Analyze demographics of medical imaging datasets"
    )
    parser.add_argument(
        "--dataset",
        choices=["vindr", "siim_acr"],
        default="vindr",
        help="Dataset to analyze: vindr or siim_acr",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="test",
        help="Data split to analyze: train, test, or both (only for SIIM-ACR)",
    )
    parser.add_argument(
        "--vindr-manifest",
        default=None,
        help=(
            "ID+label manifest of the VinDr cohort (required for --dataset vindr); "
            "e.g. manifests/reference_like_combined.csv (E5) or "
            "manifests/reference_like_clean.csv (E5-clean)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=f"{HOME}/output/demographics",
        help="Output directory for results",
    )

    args = parser.parse_args()

    if args.dataset == "vindr" and not args.vindr_manifest:
        parser.error(
            "--vindr-manifest is required for --dataset vindr: stage 2 VinDataset "
            "reads an ID+label manifest, not the author's .txt lists"
        )

    logger.info(f"Starting {args.dataset} dataset demographic analysis...")

    try:
        # Initialize dataset based on choice
        if args.dataset == "vindr":
            # B (PTX-03/PTX-08, Section 4.2): the cohort comes from a frozen manifest
            dataset = VinDataset(manifest_csv=args.vindr_manifest, img_size=224)
            dataset_name = "VinDR"
        elif args.dataset == "siim_acr":
            if args.split == "both":
                # Analyze both train and test splits
                logger.info("Analyzing both train and test splits...")

                # Train split
                logger.info("Processing training split...")
                train_dataset = load_siim_dataset(split="train")
                train_dataset_name = "SIIM-ACR Train"
                train_stats, train_df = analyze_demographics(
                    train_dataset, train_dataset_name, args.output_dir
                )

                # Test split
                logger.info("Processing test split...")
                test_dataset = load_siim_dataset(split="test")
                test_dataset_name = "SIIM-ACR Test"
                test_stats, test_df = analyze_demographics(
                    test_dataset, test_dataset_name, args.output_dir
                )

                # Print summaries for both
                print_summary(train_stats)
                print_summary(test_stats)

                # Combined analysis
                logger.info("Creating combined analysis...")
                combined_df = pd.concat(
                    [train_df.assign(split="train"), test_df.assign(split="test")],
                    ignore_index=True,
                )

                # Save combined demographics
                combined_csv = os.path.join(
                    args.output_dir, "siim_acr_combined_demographics.csv"
                )
                combined_df.to_csv(combined_csv, index=False)
                logger.info(f"Combined demographics saved to {combined_csv}")

                # Create split comparison visualization
                create_split_comparison(combined_df, args.output_dir, "SIIM-ACR")

                logger.info("Analysis completed for both splits!")
                return

            else:
                dataset = load_siim_dataset(split=args.split)
                dataset_name = f"SIIM-ACR {args.split.title()}"

        # Run analysis
        stats, df = analyze_demographics(dataset, dataset_name, args.output_dir)

        # Print summary
        print_summary(stats)

        logger.info("Analysis completed successfully!")
        logger.info("Results saved in output directory:")
        logger.info(
            f"  - {dataset_name.lower()}_demographics.csv: Detailed demographics data"
        )
        logger.info(
            f"  - {dataset_name.lower()}_demographic_stats.json: Summary statistics"
        )
        logger.info(
            f"  - {dataset_name.lower()}_age_distribution.png: Age analysis plots"
        )
        logger.info(
            f"  - {dataset_name.lower()}_sex_distribution.png: Sex analysis plots"
        )
        logger.info(
            f"  - {dataset_name.lower()}_demographic_crosstabs.png: Cross-tabulation heatmaps"
        )

    except Exception as e:
        logger.error(f"Error during analysis: {e}")
        raise


if __name__ == "__main__":
    main()
