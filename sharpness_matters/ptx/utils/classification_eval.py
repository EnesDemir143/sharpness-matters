"""
Utility file for evaluation of classification performance
"""

import hashlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from scipy.stats import norm
import scipy.stats as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from tqdm import tqdm
from typing import Any, Dict, List, Optional, Tuple, Union, Type
from sharpness_matters.ptx.corrected.cv_record import fold_checkpoints, load_cv_record

# B (PTX-18 / PTX-07, Section 6.1): current -> the fold checkpoint was discovered with
#   `os.listdir(...)[0]` and a fold without a checkpoint was skipped (`continue`); a
#   run with 4/5 checkpoints silently passed as a 5-fold ensemble. Problem -> no fold
#   identity and no integrity check. New -> checkpoints and their SHA-256 come from the
#   run's `cv_record.json` (`load_cv_record`); a missing fold, a missing file or a hash
#   mismatch raises instead of shrinking the ensemble. Path + sha256 are still logged.
#   check: tests/corrected/test_classif_eval.py::test_missing_fold_checkpoint_raises,
#   ::test_sha256_mismatch_raises
# B (PTX-09 / Section 6.2): decision A -> fold outputs are averaged as sigmoid
#   probabilities exactly as the author, no logit averaging.
#   check: ::test_ensemble_is_mean_of_fold_probabilities
# B (Section 6.3): current -> fold and ensemble decisions used a fixed 0.5; new -> the
#   baseline's own OOF threshold `record["tau"]`, decision `p >= tau`, reported in the
#   metrics dict. check: ::test_threshold_uses_tau
# B (PTX-08 / Section 6.4): current -> `eval_res` returned bare arrays and the caller
#   wrote anonymous `.npy` files; new -> an ID-keyed DataFrame
#   (`image_id,label,prob,prob_fold0..k`) in dataset order, verified against the
#   dataset-order labels. check: ::test_output_id_order_matches_input,
#   ::test_label_misalignment_raises
# B (protocol §4.4 classification): current -> only acc/auc/f1 at tau; new -> AUPRC
#   (sklearn average precision, the same convention as pixel-AUPRC), sensitivity and
#   specificity at `p >= tau`, prevalence and class counts, all from the existing OOF
#   tau and ensemble probabilities. A single-class cohort reports AUROC/AUPRC and the
#   undefined rate as `None`, never a fabricated value.
#   check: tests/corrected/test_classification_metrics_extra.py


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_bootstrap_policy(
    n_bootstrap: Any, seed: Any
) -> Tuple[int, int]:
    """Validate one resampling policy and return it as `(int, int)`.

    The policy is a positive integer resample count and a seed in
    `0 <= seed < 2**32`; booleans and non-integral floats are rejected instead of
    being silently truncated. Both the API and the CLI call this, so a bad
    `--n-bootstrap`/seed fails before any data work or persistent write.
    """
    import operator

    def as_index(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, got bool {value!r}")
        try:
            return int(operator.index(value))
        except TypeError as error:
            raise ValueError(
                f"{name} must be an integer, got {type(value).__name__} {value!r}"
            ) from error

    count = as_index(n_bootstrap, "n_bootstrap")
    seed_value = as_index(seed, "bootstrap seed")
    if count <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {count}")
    if not 0 <= seed_value < 2**32:
        raise ValueError(
            f"bootstrap seed must lie in [0, 2**32), got {seed_value}"
        )
    return count, seed_value


def auroc_confidence_interval(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    confidence=0.95,
    n_bootstrap=2000,
    return_n_used: bool = False,
):
    """
    Compute the confidence interval for AUROC using bootstrapping.
    Args:
        y_true (np.ndarray): Ground truth binary labels (0 or 1).
        y_scores (np.ndarray): Predicted scores (probabilities or raw scores).
        confidence (float): Confidence level (default: 0.95).
        n_bootstrap (int): Number of bootstrap samples (default: 2000).
        return_n_used (bool): Also return the number of resamples that retained both
            classes. Callers that record `n_used` need the count; legacy callers keep
            the two-value return.
    Returns:
        (float, float): Lower and upper bounds of the AUROC confidence interval, or
        `(None, None)` when AUROC is undefined (a single-class input, or no bootstrap
        resample retained both classes). No fabricated interval is returned. With
        `return_n_used=True`, a third element is the usable resample count.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_scores = np.asarray(y_scores, dtype=np.float64).reshape(-1)
    if y_true.shape != y_scores.shape:
        raise ValueError(
            f"labels and scores must have the same length, got {y_true.size} and "
            f"{y_scores.size}"
        )
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return (None, None, 0) if return_n_used else (None, None)
    bootstrapped_aurocs = []
    n = len(y_true)
    # Perform bootstrapping
    for _ in range(n_bootstrap):
        indices = np.random.choice(np.arange(n), size=n, replace=True)
        if len(np.unique(y_true[indices])) < 2:
            continue  # Skip if there's only one class in the resampled data
        bootstrapped_aurocs.append(roc_auc_score(y_true[indices], y_scores[indices]))
    if not bootstrapped_aurocs:
        return (None, None, 0) if return_n_used else (None, None)
    # Compute confidence interval from percentiles
    lower_percentile = (1 - confidence) / 2 * 100
    upper_percentile = (1 + confidence) / 2 * 100
    ci_lower = np.percentile(bootstrapped_aurocs, lower_percentile)
    ci_upper = np.percentile(bootstrapped_aurocs, upper_percentile)

    if return_n_used:
        return ci_lower, ci_upper, len(bootstrapped_aurocs)
    return ci_lower, ci_upper


def seeded_auroc_confidence_interval(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
    return_n_used: bool = False,
):
    """`auroc_confidence_interval` with a fixed seed and the global RNG restored.

    The base helper draws from NumPy's global state, so two identical runs would
    otherwise report different intervals. This wrapper seeds it deterministically and
    restores the caller's state, matching the `bootstrap_metric_ci` policy.
    """
    state = np.random.get_state()
    np.random.seed(int(seed))
    try:
        return auroc_confidence_interval(
            y_true,
            y_scores,
            confidence=confidence,
            n_bootstrap=int(n_bootstrap),
            return_n_used=return_n_used,
        )
    finally:
        np.random.set_state(state)


def delong_roc_test(y_true: np.ndarray, scores1: np.ndarray, scores2: np.ndarray):
    """
    Perform DeLong's test to compare two AUROCs.
    Parameters:
    y_true: Ground truth binary labels
    scores1: Predicted scores from the first classifier
    scores2: Predicted scores from the second classifier
    Returns:
    z_stat: Z-statistic
    p_value: P-value for the significance test
    """
    # Compute AUROCs
    auc1 = roc_auc_score(y_true, scores1)
    auc2 = roc_auc_score(y_true, scores2)

    def compute_delong_covariance(scores, y_true):
        order = np.argsort(scores)[::-1]
        scores = scores[order]
        y_true = y_true[order]

        unique_scores = np.unique(scores)
        m, n = np.sum(y_true == 1), np.sum(y_true == 0)
        auc_partial_sums = np.zeros_like(unique_scores)

        for idx, score in enumerate(unique_scores):
            y_positive = np.sum(y_true[scores == score] == 1)
            auc_partial_sums[idx] = y_positive / (m * n)

        covariance = np.cov(auc_partial_sums)
        return covariance

    # Compute covariance matrices
    cov1 = compute_delong_covariance(scores1, y_true)
    cov2 = compute_delong_covariance(scores2, y_true)
    diff = auc1 - auc2
    var = cov1 + cov2
    z_stat = diff / np.sqrt(var)
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))
    return z_stat, p_value


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    """`numerator / denominator`, or `None` when the denominator is empty."""
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _rounded(value: Optional[float], digits: int = 4) -> Optional[float]:
    """Round a metric to `digits`, preserving `None` (undefined) as `None`."""
    if value is None:
        return None
    return float(np.round(float(value), digits))


def _rounded_interval(value: Optional[List[float]]) -> Optional[List[float]]:
    """Round a two-element interval, preserving `None` (undefined) as `None`."""
    if value is None:
        return None
    return [_rounded(value[0]), _rounded(value[1])]


def _rounded_operating_point(block: Dict[str, Any]) -> Dict[str, Any]:
    """Round every float/list cell of an operating-point block; counts stay ints."""
    rounded: Dict[str, Any] = {}
    for key, value in block.items():
        if isinstance(value, list):
            rounded[key] = _rounded_interval(value)
        elif isinstance(value, bool):
            rounded[key] = value
        elif isinstance(value, (int, np.integer)):
            rounded[key] = int(value)
        else:
            rounded[key] = _rounded(value)
    return rounded


def clopper_pearson_interval(
    k: int, n: int, alpha: float = 0.05
) -> Tuple[Optional[float], Optional[float]]:
    """Two-sided exact Clopper-Pearson interval for `k / n`.

    Matches the interval used by the final pipeline's `_clopper_pearson`
    (`successes=k`, `failures=n-k`, `confidence=1-alpha`): `k == 0` has lower bound
    `0.0`, `k == n` has upper bound `1.0`, and `n == 0` has no estimable proportion
    (`(None, None)`). A value outside `0 <= k <= n` is rejected instead of clamped.
    """
    k = int(k)
    n = int(n)
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if n == 0:
        return (None, None)
    if not 0 <= k <= n:
        raise ValueError(f"k must lie in [0, n], got k={k} for n={n}")
    lower = 0.0 if k == 0 else float(st.beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(st.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lower, upper)


def _binary_vectors(
    y_true: Union[np.ndarray, List[int]],
    probs: Union[np.ndarray, List[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and flatten binary labels and finite probabilities."""
    labels = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(probs, dtype=np.float64).reshape(-1)
    if labels.shape != probabilities.shape:
        raise ValueError(
            f"labels and probs must have the same length, got {labels.size} and "
            f"{probabilities.size}"
        )
    if labels.size and not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if labels.size and not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be binary {0, 1}")
    return labels.astype(int), probabilities


def threshold_metrics(
    y_true: Union[np.ndarray, List[int]],
    probs: Union[np.ndarray, List[float]],
    threshold: float,
) -> Dict[str, Any]:
    """Every protocol §15.3/§15.4 cell at the `p >= threshold` operating point.

    Confusion counts, rates and exact Clopper-Pearson intervals. A rate whose
    denominator is empty (no positives, no negatives, no predicted positives, no
    predicted negatives) is `None`, and so is its interval. `f1` is `None` when
    `2tp + fp + fn == 0`; `mcc` is `None` when any confusion-sum factor is zero;
    `balanced_acc` is `None` unless both sensitivity and specificity are defined.
    """
    labels, probabilities = _binary_vectors(y_true, probs)
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    decision = probabilities >= threshold
    truth = labels == 1
    tp = int(np.count_nonzero(decision & truth))
    fp = int(np.count_nonzero(decision & ~truth))
    fn = int(np.count_nonzero(~decision & truth))
    tn = int(np.count_nonzero(~decision & ~truth))
    n = int(labels.size)
    n_pos = tp + fn
    n_neg = tn + fp
    predicted_pos = tp + fp
    predicted_neg = tn + fn

    sensitivity = _ratio(tp, n_pos)
    specificity = _ratio(tn, n_neg)
    ppv = _ratio(tp, predicted_pos)
    npv = _ratio(tn, predicted_neg)
    accuracy = _ratio(tp + tn, n)
    f1_denominator = 2 * tp + fp + fn
    f1 = None if f1_denominator == 0 else 2.0 * tp / f1_denominator
    mcc_factors = (tp + fp, tp + fn, tn + fp, tn + fn)
    mcc = (
        None
        if any(factor == 0 for factor in mcc_factors)
        else float(
            (tp * tn - fp * fn)
            / np.sqrt(np.prod(np.asarray(mcc_factors, dtype=np.float64)))
        )
    )
    balanced_acc = (
        None
        if sensitivity is None or specificity is None
        else (sensitivity + specificity) / 2.0
    )
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": sensitivity,
        "sensitivity_ci": (
            list(clopper_pearson_interval(tp, n_pos)) if n_pos > 0 else None
        ),
        "specificity": specificity,
        "specificity_ci": (
            list(clopper_pearson_interval(tn, n_neg)) if n_neg > 0 else None
        ),
        "ppv": ppv,
        "ppv_ci": (
            list(clopper_pearson_interval(tp, predicted_pos))
            if predicted_pos > 0
            else None
        ),
        "npv": npv,
        "npv_ci": (
            list(clopper_pearson_interval(tn, predicted_neg))
            if predicted_neg > 0
            else None
        ),
        "acc": accuracy,
        "f1": f1,
        "mcc": mcc,
        "balanced_acc": balanced_acc,
        "acc_always_negative": _ratio(n_neg, n),
    }


def brier_metrics(
    y_true: Union[np.ndarray, List[int]],
    probs: Union[np.ndarray, List[float]],
) -> Dict[str, Any]:
    """Brier score (mean squared error) and the constant-prevalence reference.

    `brier_reference = pi * (1 - pi)` with `pi` the observed prevalence, i.e. the
    Brier score of always predicting `pi`. Both are `None` for empty input.
    """
    labels, probabilities = _binary_vectors(y_true, probs)
    n = int(labels.size)
    if n == 0:
        return {"brier": None, "brier_reference": None}
    prevalence = float(np.count_nonzero(labels == 1)) / float(n)
    return {
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "brier_reference": prevalence * (1.0 - prevalence),
    }


def operating_point_block(
    point: Dict[str, Any], rate_ci: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """The extended `p >= threshold` block, optionally with cluster rate intervals.

    `point` comes from `threshold_metrics`, so the raw counts and point estimates are
    never recomputed. When patient clustering is in force, `rate_ci` carries the
    patient-bootstrap intervals and replaces only the four rate intervals.
    """
    block = {
        key: point[key]
        for key in (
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
        )
    }
    if rate_ci is not None:
        for name in ("sensitivity", "specificity", "ppv", "npv"):
            block[f"{name}_ci"] = rate_ci[f"{name}_ci"]
    return block


def bootstrap_metric_ci(
    y_true: Union[np.ndarray, List[int]],
    probs: Union[np.ndarray, List[float]],
    metric: str,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Percentile bootstrap interval for AUPRC or Brier, seeded and reproducible.

    The resampling RNG is `numpy.random.RandomState(seed)` (legacy MT19937, not the
    global state), images are resampled with replacement without class
    stratification, and a resample containing a single class is skipped (protocol
    §11.2) because its AUPRC/Brier is not on the same scale. `n_requested` is the
    requested resample count, `n_used` the number that contained both classes;
    `ci` is `[lo, hi]` (percentiles `alpha/2`, `1-alpha/2`) or `None` when no resample
    was usable.
    """
    labels, probabilities = _binary_vectors(y_true, probs)
    if metric not in ("auprc", "brier"):
        raise ValueError(f"metric must be 'auprc' or 'brier', got {metric!r}")
    n_bootstrap = int(n_bootstrap)
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    n = int(labels.size)
    rng = np.random.RandomState(int(seed))
    values = []
    if n > 0:
        for _ in range(n_bootstrap):
            indices = rng.randint(0, n, size=n)
            sampled_labels = labels[indices]
            if np.unique(sampled_labels).size < 2:
                continue
            sampled_probs = probabilities[indices]
            if metric == "auprc":
                values.append(
                    float(average_precision_score(sampled_labels, sampled_probs))
                )
            else:
                values.append(
                    float(np.mean((sampled_probs - sampled_labels) ** 2))
                )
    if not values:
        ci = None
    else:
        lower, upper = np.percentile(
            np.asarray(values), [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
        )
        ci = [float(lower), float(upper)]
    return {"ci": ci, "n_requested": n_bootstrap, "n_used": len(values)}


def _cluster_index_groups(groups: Union[np.ndarray, List[Any]]) -> List[np.ndarray]:
    """Image indices grouped by cluster id, in the cluster's sorted first-seen order.

    A cluster is one patient (protokol §11.2): every image of a resampled patient
    enters together, so repeated images of the same patient cannot be treated as
    independent draws. Empty or missing ids are rejected instead of silently becoming
    one shared cluster.
    """
    values = np.asarray(groups, dtype=object).reshape(-1)
    if values.size == 0:
        return []
    if any(value is None for value in values):
        raise ValueError("cluster ids must not contain None")
    as_text = np.asarray([str(value).strip() for value in values], dtype=str)
    if np.any(as_text == "") or np.any(np.char.lower(as_text) == "nan") or np.any(
        np.char.lower(as_text) == "none"
    ):
        raise ValueError("cluster ids must not be empty or missing")
    order = {cluster: position for position, cluster in enumerate(np.unique(as_text))}
    buckets: List[List[int]] = [[] for _ in range(len(order))]
    for index, cluster in enumerate(as_text):
        buckets[order[cluster]].append(index)
    return [np.asarray(indices, dtype=int) for indices in buckets]


def _percentile_interval(values: List[float], alpha: float) -> Optional[List[float]]:
    """Two-sided percentile interval of a non-empty sample."""
    lower, upper = np.percentile(
        np.asarray(values), [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return [float(lower), float(upper)]


def cluster_bootstrap_metric_ci(
    y_true: Union[np.ndarray, List[int]],
    probs: Union[np.ndarray, List[float]],
    groups: Union[np.ndarray, List[Any]],
    metric: str,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Patient-cluster percentile bootstrap for AUPRC or Brier (protokol §11.2).

    Resampling unit is the cluster (patient): a draw samples clusters with
    replacement and pools every image of each selected cluster. Single-class draws
    are skipped exactly like `bootstrap_metric_ci`; `n_used` counts usable draws and
    `n_clusters` the distinct ids. AUROC is deliberately not accepted: the
    single-model AUROC interval stays image-level (`auroc_confidence_interval`) and
    that limitation is recorded by the caller.
    """
    labels, probabilities = _binary_vectors(y_true, probs)
    if metric not in ("auprc", "brier"):
        raise ValueError(
            "clustered metric must be 'auprc' or 'brier'; single-model AUROC keeps "
            f"its image-level interval, got {metric!r}"
        )
    if len(groups) != labels.size:
        raise ValueError(
            f"groups and labels must have the same length, got {len(groups)} and "
            f"{labels.size}"
        )
    n_bootstrap = int(n_bootstrap)
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    clusters = _cluster_index_groups(groups)
    rng = np.random.RandomState(int(seed))
    values: List[float] = []
    if clusters:
        for _ in range(n_bootstrap):
            chosen = rng.randint(0, len(clusters), size=len(clusters))
            indices = np.concatenate([clusters[index] for index in chosen])
            sampled_labels = labels[indices]
            if np.unique(sampled_labels).size < 2:
                continue
            sampled_probs = probabilities[indices]
            if metric == "auprc":
                values.append(
                    float(average_precision_score(sampled_labels, sampled_probs))
                )
            else:
                values.append(
                    float(np.mean((sampled_probs - sampled_labels) ** 2))
                )
    return {
        "ci": None if not values else _percentile_interval(values, alpha),
        "n_requested": n_bootstrap,
        "n_used": len(values),
        "n_clusters": len(clusters),
    }


def cluster_bootstrap_threshold_ci(
    y_true: Union[np.ndarray, List[int]],
    probs: Union[np.ndarray, List[float]],
    groups: Union[np.ndarray, List[Any]],
    threshold: float,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Patient-cluster percentile intervals for the rates at `p >= threshold`.

    Each draw resamples patients (all their images together) and computes
    sensitivity/specificity/PPV/NPV on the pooled draw; a rate whose denominator is
    empty in a draw is skipped for that rate. The point estimates themselves are not
    changed — only their intervals — and the raw confusion counts stay unconditional.
    """
    labels, probabilities = _binary_vectors(y_true, probs)
    if len(groups) != labels.size:
        raise ValueError(
            f"groups and labels must have the same length, got {len(groups)} and "
            f"{labels.size}"
        )
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    n_bootstrap = int(n_bootstrap)
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    clusters = _cluster_index_groups(groups)
    rng = np.random.RandomState(int(seed))
    draws: Dict[str, List[float]] = {
        "sensitivity": [],
        "specificity": [],
        "ppv": [],
        "npv": [],
    }
    if clusters:
        for _ in range(n_bootstrap):
            chosen = rng.randint(0, len(clusters), size=len(clusters))
            indices = np.concatenate([clusters[index] for index in chosen])
            truth = labels[indices] == 1
            decision = probabilities[indices] >= threshold
            tp = int(np.count_nonzero(decision & truth))
            fp = int(np.count_nonzero(decision & ~truth))
            fn = int(np.count_nonzero(~decision & truth))
            tn = int(np.count_nonzero(~decision & ~truth))
            rates = {
                "sensitivity": _ratio(tp, tp + fn),
                "specificity": _ratio(tn, tn + fp),
                "ppv": _ratio(tp, tp + fp),
                "npv": _ratio(tn, tn + fn),
            }
            for name, value in rates.items():
                if value is not None:
                    draws[name].append(value)
    result: Dict[str, Any] = {
        "n_requested": n_bootstrap,
        "n_clusters": len(clusters),
        "n_used": {},
    }
    for name, values in draws.items():
        result[f"{name}_ci"] = None if not values else _percentile_interval(values, alpha)
        result["n_used"][name] = len(values)
    return result


def binary_classification_metrics(
    labels: Union[np.ndarray, List[int]],
    probs: Union[np.ndarray, List[float]],
    tau: float,
) -> Dict[str, Any]:
    """Binary metrics at `p >= tau`, plus threshold-free AUPRC and prevalence.

    Protocol §4.4 reports classification AUPRC together with prevalence, and
    sensitivity/specificity at the baseline's fixed transfer threshold. This helper is
    the single implementation of those cells for the primary label of every B cohort
    (E1 holdout, E2 `vindr_test`/`vindr_wide`, E4): the inputs are the existing ensemble
    probabilities and the run's OOF `tau`. Because `tau` is the OOF-locked
    target-sensitivity threshold, `specificity` here is also the protocol's specificity
    at that operating point.

    AUPRC convention: `sklearn.metrics.average_precision_score`, i.e. step-wise average
    precision (each change in recall contributes the precision at that operating
    point). It is *not* the trapezoidal area under the precision-recall curve
    (`sklearn.metrics.auc(recall, precision)`): AP is step-wise, while the trapezoidal
    area linearly interpolates between operating points, so the two can differ even
    without tied scores; ties are one further source of divergence. This matches the
    pixel-AUPRC convention in `saliency_eval`. Tied scores are evaluated together at one
    threshold, so no tie-breaking rule is invented.

    Undefined cells are `None`, never a fabricated number:
    - `auc` and `auprc` need both classes. A single-class cohort has no ranking, and an
      all-positive AUPRC is degenerate (precision is 1 at every recall), so it is not
      reported as 1.0.
    - `sensitivity` needs at least one positive; `specificity` needs at least one
      negative.
    - `prevalence = n_pos / N` is always defined and finite.

    Args:
        labels: Binary ground-truth labels (`0`/`1`) in dataset order.
        probs: The same samples' ensemble probabilities in dataset order.
        tau: Decision threshold; a sample is positive when `prob >= tau` (inclusive).

    Returns:
        dict with `acc`, `auc`, `f1`, `auprc`, `sensitivity`, `specificity`,
        `prevalence`, `n_pos`, `n_neg`, `mcc`, `balanced_acc`, `brier`,
        `brier_reference`, `acc_always_negative`. Values are unrounded floats/int;
        `None` marks a structurally undefined metric.

    Raises:
        ValueError: empty input, length mismatch, non-finite probabilities or tau, or
            labels outside {0, 1}.
    """
    raw_labels = np.asarray(labels).reshape(-1)
    probabilities = np.asarray(probs, dtype=np.float64).reshape(-1)
    if raw_labels.shape != probabilities.shape:
        raise ValueError(
            f"labels and probs must have the same length, got {raw_labels.size} and "
            f"{probabilities.size}"
        )
    if raw_labels.size == 0:
        raise ValueError("cannot compute classification metrics from empty input")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if not np.isin(raw_labels, (0, 1)).all():
        raise ValueError("labels must be binary {0, 1}")
    tau = float(tau)
    if not np.isfinite(tau):
        raise ValueError(f"tau must be finite, got {tau}")
    y_true = raw_labels.astype(int)
    n_pos = int(np.count_nonzero(y_true == 1))
    n_neg = int(y_true.size - n_pos)
    decision = probabilities >= tau
    true_positives = int(np.count_nonzero(decision & (y_true == 1)))
    false_positives = int(np.count_nonzero(decision & (y_true == 0)))
    false_negatives = int(np.count_nonzero(~decision & (y_true == 1)))
    true_negatives = int(np.count_nonzero(~decision & (y_true == 0)))
    # Both classes are required for a ranking metric. A single-class cohort has no
    # negative/positive contrast, so no AUROC or AUPRC is fabricated.
    both_classes = n_pos > 0 and n_neg > 0
    auc = float(roc_auc_score(y_true, probabilities)) if both_classes else None
    auprc = (
        float(average_precision_score(y_true, probabilities))
        if both_classes
        else None
    )
    sensitivity = _ratio(true_positives, n_pos)
    specificity = _ratio(true_negatives, n_neg)
    mcc_factors = (
        true_positives + false_positives,
        true_positives + false_negatives,
        true_negatives + false_positives,
        true_negatives + false_negatives,
    )
    mcc = (
        None
        if any(factor == 0 for factor in mcc_factors)
        else float(
            (true_positives * true_negatives - false_positives * false_negatives)
            / np.sqrt(np.prod(np.asarray(mcc_factors, dtype=np.float64)))
        )
    )
    prevalence = float(n_pos) / float(y_true.size)
    return {
        "acc": float(accuracy_score(y_true, decision)),
        "auc": auc,
        "f1": float(f1_score(y_true, decision, zero_division=0)),
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "prevalence": prevalence,
        "n_pos": n_pos,
        "n_neg": n_neg,
        # Protocol §15.3/§15.4/§15.5 cells (additive; existing keys above are
        # byte-for-byte the previous values).
        "mcc": mcc,
        "balanced_acc": (
            None
            if sensitivity is None or specificity is None
            else (sensitivity + specificity) / 2.0
        ),
        "brier": float(np.mean((probabilities - y_true) ** 2)),
        "brier_reference": prevalence * (1.0 - prevalence),
        "acc_always_negative": _ratio(n_neg, int(y_true.size)),
    }


# Evaluation function for a single fold
def evaluate_fold(fold_number: int, val_loader: DataLoader, model: torch.nn.Module):
    """
    Evaluate a single cross-validation fold, collecting model sigmoid outputs and labels.
    Args:
        fold_number (int): Index of the current fold (for logging only).
        val_loader (DataLoader): Validation data loader yielding batches with keys "data" and "label".
        model (torch.nn.Module): Trained (or current) model returning raw logits of shape (B, 1) or (B,).
    Returns:
        dict: {
            "logits": np.ndarray of shape (N,), sigmoid probabilities for each sample,
            "labels": np.ndarray of shape (N,), ground-truth labels
        }
    """

    all_labels = []
    all_logits = []
    # Evaluate on validation data
    with torch.no_grad():
        for batch in tqdm(val_loader):
            pixel_values = batch["data"].to(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            labels = batch["label"].to("cuda" if torch.cuda.is_available() else "cpu")
            logits = model(pixel_values).squeeze(1)
            preds = torch.sigmoid(logits).cpu().numpy()
            all_labels.extend(labels.cpu().numpy())
            all_logits.append(preds)
    # Stack logits for this fold
    all_logits = np.concatenate(all_logits, axis=0)
    print(f"Fold {fold_number} - Collected {len(all_logits)} logits")
    return {"logits": all_logits, "labels": np.array(all_labels)}


def classification_collate(
    batch: List[Dict[str, torch.Tensor]]
) -> Dict[str, torch.Tensor]:
    """Collate only the classification inputs: `data` stacked, `label` as a tensor.

    # B (§6.6 / §7.1): current -> the evaluation loader used the default collate;
    #   problem -> the classification datasets carry a `mask` whose type and grid
    #   differ per source (VinDataset: [1,s,s] tensor, PTX498: native-grid numpy), so a
    #   batch crossing the Vin->PTX498 boundary of the ConcatDataset crashed on a key
    #   the classifier never reads; new -> every other key is ignored here.
    #   check: tests/corrected/test_classif_eval.py::test_collate_spans_mixed_masks
    """
    data = torch.stack([item["data"] for item in batch], dim=0)
    labels = torch.as_tensor([int(item["label"]) for item in batch], dtype=torch.long)
    return {"data": data, "label": labels}


def _dataset_order_labels(dataset: Dataset, ids: List[str]) -> Optional[np.ndarray]:
    """Dataset-order labels when the dataset exposes an `image_id -> label` dict.

    Used as a fallback when the caller does not pass `labels`; `ConcatDataset` is
    walked slice by slice so the ID order of the concatenation is preserved.
    """
    labels = getattr(dataset, "labels", None)
    if isinstance(labels, dict):
        if any(image_id not in labels for image_id in ids):
            return None
        return np.asarray([int(labels[image_id]) for image_id in ids])
    subsets = getattr(dataset, "datasets", None)
    if subsets is not None:
        parts = []
        start = 0
        for subset in subsets:
            stop = start + len(subset)
            part = _dataset_order_labels(subset, ids[start:stop])
            if part is None:
                return None
            parts.append(part)
            start = stop
        return np.concatenate(parts) if parts else None
    return None


def eval_res(
    dataset: Dataset,
    img_size: int,
    model_name: str,
    model_class: Type[torch.nn.Module],
    logger,
    ids: List[str],
    labels: Optional[np.ndarray] = None,
    record: Optional[Dict[str, Any]] = None,
    patients: Optional[np.ndarray] = None,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
):
    """
    Evaluate a cross-validated classification model and aggregate ensemble metrics.
    Loads each fold's best checkpoint from the run's cv record, collects sigmoid
    probabilities and labels, computes per-fold (acc, auc, f1) and ensemble metrics by
    averaging sigmoid probabilities across folds, and returns ID-keyed predictions.
    Ensemble metrics include threshold-free AUPRC and sensitivity/specificity at the
    run's OOF `tau`; see `binary_classification_metrics` for the exact conventions.
    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Validation dataset (same for all folds).
    img_size : int
        Image size suffix of the run whose cv record is read.
    model_name : str
        Base model name used in directory structure.
    model_class : Type[torch.nn.Module]
        LightningModule class with `load_from_checkpoint`.
    logger : logging.Logger
        Logger for debug output.
    ids : List[str]
        Image IDs in dataset order; defines the order of the returned frame.
    labels : Optional[np.ndarray]
        Expected labels in dataset order. When omitted, they are taken from the
        dataset's `labels` dict if it has one.
    record : Optional[Dict[str, Any]]
        Already loaded and verified cv record (the holdout path loads it to verify
        provenance first); reloaded when omitted.
    patients : Optional[np.ndarray]
        Patient id per image in dataset order. When given, the uncertainty unit is
        `patient`: AUPRC/Brier and the τ/0.5 rate intervals use a patient-cluster
        bootstrap (protokol §11.2). The AUROC interval deliberately stays image-level
        because `auroc_confidence_interval` does not support clustering; the returned
        `auroc_ci_unit` records that exception. Empty/None ids raise.
    n_bootstrap, bootstrap_seed:
        Resample count and seed of the one bootstrap policy (image or patient unit).
    Returns
    -------
    pred_df : pd.DataFrame
        Columns `image_id,label,prob,prob_fold0..prob_foldk-1` in dataset order;
        `prob` is the mean of the fold sigmoid probabilities.
    ensemble_metrics : dict
        Dict with keys: 'acc', 'auc', 'f1', 'auprc', 'sensitivity', 'specificity',
        'prevalence', 'n_pos', 'n_neg', 'auroc_ci', 'auroc_ci_unit',
        'auroc_ci_cluster_aware', 'tau', 'ppv', 'npv', 'ppv_ci', 'npv_ci', 'mcc',
        'balanced_acc', 'brier', 'brier_reference', 'auprc_ci', 'brier_ci',
        'acc_always_negative', 'sensitivity_ci', 'specificity_ci',
        'uncertainty_unit', 'n_clusters', 'threshold_0_5', 'bootstrap'. A metric that
        is structurally undefined for a single-class cohort is `None`, not NaN or a
        fabricated value. `threshold_0_5` carries the same extended cells at the
        fixed 0.5 point.
    """
    # Input preflight before any record read or fold inference: an invalid bootstrap
    # policy or a patient/id mismatch must fail before the model loop, not after it.
    n_bootstrap, bootstrap_seed = validate_bootstrap_policy(n_bootstrap, bootstrap_seed)
    ids = [str(image_id) for image_id in ids]
    if len(ids) != len(dataset):
        raise RuntimeError(
            f"ID/dataset length mismatch: {len(ids)} ids vs {len(dataset)} samples"
        )
    patient_ids: Optional[List[str]] = None
    if patients is not None:
        raw_patients = np.asarray(patients, dtype=object).reshape(-1)
        if raw_patients.size != len(ids):
            raise RuntimeError(
                f"patient/id length mismatch: {raw_patients.size} patient ids vs "
                f"{len(ids)} images"
            )
        if any(
            value is None
            or (isinstance(value, float) and np.isnan(value))
            or str(value).strip().lower() in ("", "nan", "none")
            for value in raw_patients
        ):
            raise ValueError("patient ids must not be empty when clustering is used")
        patient_ids = [str(value).strip() for value in raw_patients]
    # Checkpoints and the operating threshold come from the run's cv record, which
    # verifies every fold is present and every recorded sha256 matches (Section 6.1).
    if record is None:
        record = load_cv_record(model_name, img_size)
    checkpoints = fold_checkpoints(record)
    k_folds = len(checkpoints)
    if int(record["k_folds"]) != k_folds:
        raise RuntimeError(
            f"cv record covers {k_folds} folds but declares k_folds={record['k_folds']}"
        )
    # Section 6.3: the baseline's own OOF threshold, not a fixed 0.5.
    tau = float(record["tau"])
    expected_labels = (
        np.asarray(labels).astype(int).reshape(-1)
        if labels is not None
        else _dataset_order_labels(dataset, ids)
    )
    if expected_labels is not None and len(expected_labels) != len(ids):
        raise RuntimeError(
            f"label/id length mismatch: {len(expected_labels)} labels vs {len(ids)} ids"
        )

    val_loader = DataLoader(
        dataset,
        batch_size=32,
        num_workers=8,
        shuffle=False,
        collate_fn=classification_collate,
    )
    fold_probs = []
    fold_labels = []
    metrics = {"acc": [], "auc": [], "f1": []}
    print(f"Evaluating {model_name} model with image size {img_size}...")
    # Compute fold-wise metrics
    for fold, checkpoint_path in enumerate(checkpoints):
        print(f"\nEvaluating Fold {fold + 1}/{k_folds}...")
        # Evaluate this fold
        model = model_class.load_from_checkpoint(checkpoint_path)
        logger.info(
            f"Fold {fold}: checkpoint={checkpoint_path} sha256={_sha256(checkpoint_path)}"
        )
        model.eval()
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        fold_results = evaluate_fold(fold, val_loader, model)
        probs = np.asarray(fold_results["logits"], dtype=np.float64).reshape(-1)
        fold_label = np.asarray(fold_results["labels"]).astype(int).reshape(-1)
        if len(probs) != len(ids):
            raise RuntimeError(
                f"fold {fold}: {len(probs)} predictions for {len(ids)} dataset ids"
            )
        # Labels are the same for every fold; a change means the loader reordered the
        # dataset between folds, so the IDs no longer describe the predictions.
        if fold_labels and not np.array_equal(fold_labels[0], fold_label):
            raise RuntimeError(
                f"fold {fold}: label order changed between folds; predictions are not "
                "ID-aligned"
            )
        if expected_labels is not None and not np.array_equal(
            expected_labels, fold_label
        ):
            raise RuntimeError(
                f"fold {fold}: label misalignment, dataset-order labels differ from "
                "the evaluated labels"
            )
        fold_probs.append(probs)
        fold_labels.append(fold_label)
        fold_preds = (probs >= tau).astype(int)
        fold_scores = {
            "acc": float(accuracy_score(fold_label, fold_preds)),
            "auc": (
                float(roc_auc_score(fold_label, probs))
                if np.unique(fold_label).size == 2
                else None
            ),
            "f1": float(f1_score(fold_label, fold_preds, zero_division=0)),
        }
        # A fold whose validation slice happens to be single-class has no AUROC; it is
        # skipped from that fold mean instead of aborting the whole evaluation.
        for key in metrics:
            if fold_scores[key] is not None:
                metrics[key].append(fold_scores[key])
        logger.debug(
            f"Fold {fold} confusion matrix at tau={tau}: "
            f"{confusion_matrix(fold_label, fold_preds).tolist()}"
        )
    # Compute average metrics from all folds (None when every fold was undefined)
    for key in metrics:
        metrics[key] = _rounded(np.mean(metrics[key])) if metrics[key] else None
    # Section 6.2 (decision A): the ensemble is the mean of the fold sigmoid
    # probabilities, exactly as the author; logits are never averaged.
    all_probs_ensemble = np.mean(fold_probs, axis=0)
    all_labels = fold_labels[0]
    # Protocol §4.4: all classification cells come from the same ensemble
    # probabilities and the run's own OOF tau.
    scores = binary_classification_metrics(all_labels, all_probs_ensemble, tau)
    all_preds = (all_probs_ensemble >= tau).astype(int)
    cm = confusion_matrix(all_labels, all_preds)
    if scores["auc"] is not None:
        ci_low, ci_high, auroc_n_used = seeded_auroc_confidence_interval(
            all_labels,
            all_probs_ensemble,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
            return_n_used=True,
        )
        ci = (ci_low, ci_high)
    else:
        ci, auroc_n_used = (None, None), 0
    # Protocol §15.3/§15.4/§15.5 and §11.2: PPV/NPV, MCC, balanced accuracy, Brier
    # with its constant-prevalence reference, and the bootstrap intervals of the same
    # ensemble scores. Repeated patients switch the resampling unit to the patient;
    # the single-model AUROC interval has no clustered variant and stays image-level.
    point = threshold_metrics(all_labels, all_probs_ensemble, tau)
    brier = brier_metrics(all_labels, all_probs_ensemble)
    uncertainty_unit = "patient" if patient_ids is not None else "image"
    n_clusters = len(set(patient_ids)) if patient_ids is not None else None
    if patient_ids is not None:
        auprc_boot = cluster_bootstrap_metric_ci(
            all_labels,
            all_probs_ensemble,
            patient_ids,
            "auprc",
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        brier_boot = cluster_bootstrap_metric_ci(
            all_labels,
            all_probs_ensemble,
            patient_ids,
            "brier",
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        tau_rate_ci = cluster_bootstrap_threshold_ci(
            all_labels,
            all_probs_ensemble,
            patient_ids,
            tau,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        half_rate_ci = cluster_bootstrap_threshold_ci(
            all_labels,
            all_probs_ensemble,
            patient_ids,
            0.5,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
    else:
        auprc_boot = bootstrap_metric_ci(
            all_labels,
            all_probs_ensemble,
            "auprc",
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        brier_boot = bootstrap_metric_ci(
            all_labels,
            all_probs_ensemble,
            "brier",
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        tau_rate_ci = None
        half_rate_ci = None
    at_tau = operating_point_block(point, tau_rate_ci)
    at_half = operating_point_block(
        threshold_metrics(all_labels, all_probs_ensemble, 0.5), half_rate_ci
    )
    # Save metrics as dict for ease of reporting csv. Values are Python/native so the
    # dict is strict-JSON safe: undefined single-class cells are None, never NaN.
    ensemble_metrics = {
        "acc": _rounded(scores["acc"]),
        "auc": _rounded(scores["auc"]),
        "f1": _rounded(scores["f1"]),
        "auprc": _rounded(scores["auprc"]),
        "sensitivity": _rounded(scores["sensitivity"]),
        "specificity": _rounded(scores["specificity"]),
        "prevalence": _rounded(scores["prevalence"]),
        "n_pos": scores["n_pos"],
        "n_neg": scores["n_neg"],
        "auroc_ci": (
            [_rounded(ci[0]), _rounded(ci[1])] if ci[0] is not None else None
        ),
        "auroc_ci_unit": "image",
        "auroc_ci_cluster_aware": False,
        "tau": float(tau),
        "ppv": _rounded(point["ppv"]),
        "npv": _rounded(point["npv"]),
        "ppv_ci": _rounded_interval(at_tau["ppv_ci"]),
        "npv_ci": _rounded_interval(at_tau["npv_ci"]),
        "mcc": _rounded(point["mcc"]),
        "balanced_acc": _rounded(point["balanced_acc"]),
        "brier": _rounded(brier["brier"]),
        "brier_reference": _rounded(brier["brier_reference"]),
        "auprc_ci": _rounded_interval(auprc_boot["ci"]),
        "brier_ci": _rounded_interval(brier_boot["ci"]),
        "acc_always_negative": _rounded(point["acc_always_negative"]),
        "sensitivity_ci": _rounded_interval(at_tau["sensitivity_ci"]),
        "specificity_ci": _rounded_interval(at_tau["specificity_ci"]),
        "uncertainty_unit": uncertainty_unit,
        "n_clusters": n_clusters,
        "threshold_0_5": _rounded_operating_point(at_half),
        "bootstrap": {
            "n": int(n_bootstrap),
            "seed": int(bootstrap_seed),
            "unit": uncertainty_unit,
            "ci_level": 0.95,
            "n_clusters": n_clusters,
            "n_used": {
                "auroc": int(auroc_n_used),
                "auprc": int(auprc_boot["n_used"]),
                "brier": int(brier_boot["n_used"]),
            },
            "auroc_unit": "image",
        },
    }
    # Log metrics
    logger.debug("\nEnsemble Evaluation Results:")
    logger.debug(f"Threshold tau: {tau}")
    logger.debug(f"Accuracy: {ensemble_metrics['acc']}")
    logger.debug(f"AUC: {ensemble_metrics['auc']}")
    logger.debug(f"AUPRC (sklearn average precision): {ensemble_metrics['auprc']}")
    logger.debug(f"Sensitivity: {ensemble_metrics['sensitivity']}")
    logger.debug(f"Specificity: {ensemble_metrics['specificity']}")
    logger.debug(f"Prevalence: {ensemble_metrics['prevalence']}")
    logger.debug(f"AUROC CI: {ensemble_metrics['auroc_ci']}")
    logger.debug(f"F1: {ensemble_metrics['f1']}")
    logger.debug(f"Confusion Matrix: {cm}")
    # Section 6.4: predictions are keyed by ImageId, in dataset order.
    pred_df = pd.DataFrame(
        {"image_id": ids, "label": all_labels, "prob": all_probs_ensemble}
    )
    for fold, probs in enumerate(fold_probs):
        pred_df[f"prob_fold{fold}"] = probs
    return pred_df, ensemble_metrics
