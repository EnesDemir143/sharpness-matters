"""OOF operating threshold for the Stage-2 (B) baseline.

B (§5.8 / protocol §5.3): current -> the author's evaluation compares at a fixed 0.5
(`classification_eval.py` L183, L199) and trains no OOF record; problem -> 0.5 is not the
baseline's own operating point and cannot be justified per model/resolution; new
behaviour -> the baseline threshold is the highest OOF probability tau whose decision
`p >= tau` still reaches the nominal target sensitivity, and tau is one of the observed
OOF probabilities (no interpolation, no threshold outside the data).
Check: tests/corrected/test_train.py::test_oof_threshold_*.

The selection is recorded, not only the chosen value (M §15.2 "Kayıt — τ seçim izi",
protocol §5.3/§11.1): `tau_grid_rows` lists every observed OOF threshold with its raw
TP/FP/FN/TN and rates; `tau_record` is the locked-τ row with exact Clopper-Pearson
intervals; `oof_metrics_record`/`write_oof_metrics` build and atomically store the
OOF metric summary M §15.6.3 asks for (top-level cells at the locked τ plus the nested
`threshold_0_5` block), including the fold mean±sample-SD summary already written to
`cv_record.json`. File names: `oof_metrics.json` is the name named by the task;
`tau_threshold_grid.csv` is provisional until M §17 fixes artifact names.
Check: tests/corrected/test_oof_metrics.py.
"""

import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from sharpness_matters.ptx.corrected.cv_record import (
    OOF_CSV_NAME,
    file_sha256,
    run_dir,
)
from sharpness_matters.ptx.utils.classification_eval import (
    auroc_confidence_interval,
    brier_metrics,
    bootstrap_metric_ci,
    threshold_metrics,
)

ArrayLike = Union[Sequence[float], np.ndarray]

OOF_METRICS_NAME = "oof_metrics.json"
TAU_GRID_NAME = "tau_threshold_grid.csv"
# Write-once proof that the OOF csv, the τ grid and the OOF summary were all
# published and belong together. Written last; carries the three SHA-256 values and
# the locked τ, so a reader never has to guess whether a run finished.
OOF_COMPLETION_NAME = "oof_completion.json"
OOF_COMPLETION_VERSION = 1
# M §15.2 "Eşik ızgarası (CSV)": one row per unique observed OOF score, raw counts so
# the file itself can be re-checked; rates are exact ratios of those counts.
TAU_GRID_COLUMNS = [
    "threshold",
    "tp",
    "fp",
    "fn",
    "tn",
    "sensitivity",
    "specificity",
]
# M §15.2 "Seçim özeti (JSON)" / protocol §5.3: nominal sensitivity target reached with
# the highest observed OOF probability; ties at tau count as positives.
THRESHOLD_SELECTION_RULE = (
    "protocol §5.3/§11.1: tau is the highest observed OOF probability whose decision "
    "p >= tau still reaches the nominal target sensitivity; ties at tau are positive "
    "decisions; tau is restricted to observed OOF probabilities (no interpolation, no "
    "threshold outside the data)"
)
BOOTSTRAP_SEED = 42


def oof_threshold(
    labels: ArrayLike, probs: ArrayLike, target_sensitivity: float
) -> float:
    """Highest observed probability tau with OOF sensitivity of `p >= tau` >= target.

    Ties at tau count as positive decisions (`p >= tau`). Because tau is restricted to
    the observed OOF probabilities, tau = min(probs) always yields sensitivity 1.0, so
    every target in (0, 1] is attainable as long as at least one positive exists.

    Raises:
        ValueError: empty input, length mismatch, non-finite probabilities, labels
            outside {0, 1}, a target outside (0, 1] (unattainable), or no positive
            label (sensitivity is undefined).
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=np.float64)

    if labels.shape != probs.shape:
        raise ValueError(
            f"labels and probs must have the same shape, got {labels.shape} and {probs.shape}"
        )
    if labels.size == 0:
        raise ValueError("cannot compute an OOF threshold from an empty array")
    if not np.isfinite(probs).all():
        raise ValueError("probabilities must be finite")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be binary {0, 1}")
    if not 0.0 < float(target_sensitivity) <= 1.0:
        raise ValueError(
            f"target_sensitivity must be in (0, 1], got {target_sensitivity}"
        )

    positive = labels == 1
    n_pos = int(positive.sum())
    if n_pos == 0:
        raise ValueError("sensitivity is undefined: no positive label in the OOF set")

    taus = np.unique(probs)  # ascending, only observed probabilities
    # Sensitivity is non-increasing in tau, so the last qualifying tau is the highest one.
    true_positives = np.array([int(np.count_nonzero(positive & (probs >= t))) for t in taus])
    sensitivity = true_positives / n_pos
    qualifying = np.flatnonzero(sensitivity >= float(target_sensitivity))
    if qualifying.size == 0:
        # Unreachable for target <= 1 (tau = min(probs) gives sensitivity 1); kept as a
        # guard so a future change to the candidate set cannot silently return nothing.
        raise ValueError(
            f"no observed probability reaches sensitivity {target_sensitivity}"
        )
    return float(taus[qualifying[-1]])


def verify_tau(
    expected: Any, actual: Any, *, tolerance: float = 0.0
) -> float:
    """Return the FD/consumer τ only when it equals the locked CV τ.

    `expected` is the winner's CV-record `tau`; `actual` is the value carried by the
    FD record, prediction record or downstream metric row. Both are the same computed
    JSON float, so the default is exact equality; a non-negative `tolerance` is
    available for a caller that has an explicit reason to allow drift. Pure
    comparison: writes nothing. Raises `RuntimeError` naming both values on mismatch.
    """
    try:
        expected_float = float(expected)
        actual_float = float(actual)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"tau comparison needs numeric values, got expected={expected!r}, "
            f"actual={actual!r}"
        ) from error
    if not np.isfinite(expected_float) or not np.isfinite(actual_float):
        raise RuntimeError(
            f"tau comparison needs finite values, got expected={expected!r}, "
            f"actual={actual!r}"
        )
    if float(tolerance) < 0.0 or not np.isfinite(float(tolerance)):
        raise RuntimeError(f"tau tolerance must be finite and >= 0, got {tolerance!r}")
    if abs(expected_float - actual_float) > float(tolerance):
        raise RuntimeError(
            f"tau drift: expected the locked CV tau {expected_float!r}, got "
            f"{actual_float!r} (tolerance {float(tolerance)!r}); the consumer must use "
            "the winner's OOF threshold"
        )
    return actual_float


def _validated_binary(labels: ArrayLike, probs: ArrayLike):
    """Flatten and validate binary labels and finite probabilities."""
    labels = np.asarray(labels).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    if labels.shape != probs.shape:
        raise ValueError(
            "labels and probs must have the same shape, got "
            f"{labels.shape} and {probs.shape}"
        )
    if labels.size == 0:
        raise ValueError("cannot compute a threshold trace from an empty array")
    if not np.isfinite(probs).all():
        raise ValueError("probabilities must be finite")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be binary {0, 1}")
    return labels.astype(int), probs


def tau_grid_rows(labels: ArrayLike, probs: ArrayLike) -> List[Dict[str, Any]]:
    """Every unique observed OOF threshold with TP/FP/FN/TN, sensitivity, specificity.

    M §15.2 "Eşik ızgarası (CSV)": one row per unique OOF score, in ascending order,
    no undersampling. The decision is the locked rule `p >= threshold`, so a rate
    whose denominator is empty (no positive or no negative label) is `None`, never a
    fabricated number. Rows keep raw counts as integers; the rates are exact ratios.
    """
    labels, probs = _validated_binary(labels, probs)
    positives = np.sort(probs[labels == 1])
    negatives = np.sort(probs[labels == 0])
    n_pos = int(positives.size)
    n_neg = int(negatives.size)
    rows: List[Dict[str, Any]] = []
    for threshold in np.unique(probs):
        # `p >= threshold` means every probability below it is a negative decision.
        tp = n_pos - int(np.searchsorted(positives, threshold, side="left"))
        fp = n_neg - int(np.searchsorted(negatives, threshold, side="left"))
        rows.append(
            {
                "threshold": float(threshold),
                "tp": tp,
                "fp": fp,
                "fn": n_pos - tp,
                "tn": n_neg - fp,
                "sensitivity": (tp / n_pos) if n_pos else None,
                "specificity": ((n_neg - fp) / n_neg) if n_neg else None,
            }
        )
    return rows


def tau_record(
    labels: ArrayLike, probs: ArrayLike, tau: float
) -> Dict[str, Any]:
    """Locked-τ OOF row: raw confusion counts, sensitivity/specificity and exact CIs.

    M §15.2 "Seçim özeti (JSON)": the selected τ's OOF sensitivity with its 95%
    Clopper-Pearson interval, specificity, and `n_pos`/`n_neg`. Counts come from the
    same `p >= tau` rule as `oof_threshold`; a rate with an empty denominator (and its
    CI) is `None`. The interval implementation is the shared
    `classification_eval.threshold_metrics`, not a second formula.
    """
    point = threshold_metrics(labels, probs, float(tau))
    return {
        "threshold": point["threshold"],
        "tp": point["tp"],
        "fp": point["fp"],
        "fn": point["fn"],
        "tn": point["tn"],
        "sensitivity": point["sensitivity"],
        "sensitivity_ci": point["sensitivity_ci"],
        "specificity": point["specificity"],
        "specificity_ci": point["specificity_ci"],
        "n_pos": point["tp"] + point["fn"],
        "n_neg": point["tn"] + point["fp"],
    }


def _seeded_auroc_ci(
    labels: np.ndarray, probs: np.ndarray, seed: int = BOOTSTRAP_SEED
) -> Optional[List[float]]:
    """Percentile AUROC interval from the shared bootstrap, seeded but non-disruptive.

    `auroc_confidence_interval` draws from the global NumPy RNG, so the record would
    change between identical runs. The state is saved and restored around a fixed
    seed; no caller-visible RNG state changes.
    """
    state = np.random.get_state()
    try:
        np.random.seed(int(seed))
        lower, upper = auroc_confidence_interval(labels, probs)
    finally:
        np.random.set_state(state)
    if lower is None or upper is None:
        return None
    return [float(lower), float(upper)]


def threshold_block(point: Dict[str, Any]) -> Dict[str, Any]:
    """Thresholded cells of M §15.6.1 at one operating point (counts and intervals).

    Public so `ptx3.predict`/`evaluate_kfold` can build the fixed-0.5 row from the
    shared `classification_eval.threshold_metrics` instead of duplicating the cells.
    The key set is frozen.
    """
    return {
        key: point[key]
        for key in (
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
            "acc_always_negative",
        )
    }


def _iso_utc(now: Optional[datetime] = None) -> str:
    moment = datetime.now(timezone.utc) if now is None else now
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _code_commit() -> Optional[str]:
    """HEAD commit of the checkout, or `None` when it cannot be established."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()
    return commit or None


def oof_metrics_record(
    record: Dict[str, Any],
    oof_df: pd.DataFrame,
    *,
    tau_grid: Optional[List[Dict[str, Any]]] = None,
    tau_grid_sha256: Optional[str] = None,
    oof_sha256: Optional[str] = None,
    now: Optional[datetime] = None,
    code_commit: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the OOF metric summary of M §15.6.3 (stage = OOF) in memory.

    Top-level keys are the cells at the run's locked τ (M §15.6.3), and
    `threshold_0_5` holds the same cells at the standard 0.5 threshold. Threshold-free
    cells (`auc`, `auroc_ci`, `auprc`, `auprc_ci`, `brier`, `brier_reference`) appear
    once. `tau_selection` is the M §15.2 "Seçim özeti (JSON)": model identity, OOF
    file and hash, the selection rule and target, the selected τ, the achieved OOF
    sensitivity with its 95% CI, OOF specificity, `n_pos`, `n_neg`, date and code
    commit. `fold_summary`/`fold_table` are the M §15.1.1 per-fold values already
    written by `train_kfold`/`cv_record` (reused, not recomputed). Undefined cells are
    `None`; no value is rounded (M §15.6.3).

    Raises:
        RuntimeError: the passed τ does not reproduce `oof_threshold` on this OOF
            frame, i.e. the record and the probabilities disagree.
        ValueError: malformed OOF frame or no positive label (τ undefined).
    """
    labels, probs = _validated_binary(
        oof_df["label"].to_numpy(), oof_df["prob"].to_numpy()
    )
    tau = float(record["tau"])
    target = record.get("target_sensitivity")
    n_pos = int(np.count_nonzero(labels == 1))
    n_neg = int(labels.size - n_pos)
    if target is not None:
        expected_tau = oof_threshold(labels, probs, float(target))
        if expected_tau != tau:
            raise RuntimeError(
                f"cv record tau {tau} does not reproduce oof_threshold "
                f"{expected_tau} on this OOF frame; refusing to record a threshold "
                "that is not the one the selection rule yields"
            )
    if tau_grid is None:
        tau_grid = tau_grid_rows(labels, probs)

    locked = threshold_metrics(labels, probs, tau)
    standard = threshold_metrics(labels, probs, 0.5)
    brier = brier_metrics(labels, probs)
    both_classes = n_pos > 0 and n_neg > 0
    auc = float(roc_auc_score(labels, probs)) if both_classes else None
    auprc = float(average_precision_score(labels, probs)) if both_classes else None
    auroc_ci = _seeded_auroc_ci(labels, probs) if both_classes else None
    auprc_ci = (
        bootstrap_metric_ci(labels, probs, "auprc", seed=BOOTSTRAP_SEED)["ci"]
        if both_classes
        else None
    )
    if auprc_ci is not None:
        auprc_ci = [float(auprc_ci[0]), float(auprc_ci[1])]

    payload: Dict[str, Any] = {
        "stage": "oof",
        "cohort": "oof",
        "model_name": record["model_name"],
        "img_size": int(record["img_size"]),
        "k_folds": int(record["k_folds"]),
        "n": int(labels.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": (float(n_pos) / float(labels.size)) if labels.size else None,
        "tau": tau,
        "target_sensitivity": target,
        "threshold_selection_rule": THRESHOLD_SELECTION_RULE,
        "auc": auc,
        "auroc_ci": auroc_ci,
        "auprc": auprc,
        "auprc_ci": auprc_ci,
        "brier": brier["brier"],
        "brier_reference": brier["brier_reference"],
        "tau_selection": {
            "model_name": record["model_name"],
            "img_size": int(record["img_size"]),
            "k_folds": int(record["k_folds"]),
            "oof_csv": OOF_CSV_NAME,
            "oof_sha256": oof_sha256,
            "selection_rule": THRESHOLD_SELECTION_RULE,
            "target_sensitivity": target,
            "tau": tau,
            "sensitivity": locked["sensitivity"],
            "sensitivity_ci": locked["sensitivity_ci"],
            "specificity": locked["specificity"],
            "n_pos": n_pos,
            "n_neg": n_neg,
            "date": _iso_utc(now),
            "code_commit": _code_commit() if code_commit is None else code_commit,
        },
        "tau_trace": tau_record(labels, probs, tau),
        "tau_grid": {
            "file": TAU_GRID_NAME,
            "sha256": tau_grid_sha256,
            "columns": list(TAU_GRID_COLUMNS),
            "n_rows": len(tau_grid),
        },
        "fold_summary": record.get("fold_summary"),
        "fold_table": [
            {
                key: entry.get(key)
                for key in (
                    "fold",
                    "n_val",
                    "n_pos",
                    "n_neg",
                    "prevalence",
                    "val_auroc",
                    "val_auprc",
                )
            }
            for entry in sorted(record.get("folds", []), key=lambda e: int(e["fold"]))
        ],
        "threshold_0_5": threshold_block(standard),
    }
    payload.update(threshold_block(locked))
    return payload


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _hash_path(path: Path) -> Path:
    """`<file>.sha256`, the stage-2 locking convention (contract 1)."""
    return Path(str(path) + ".sha256")


def _recorded_digest(hash_file: Path) -> Optional[str]:
    if not hash_file.is_file():
        return None
    tokens = hash_file.read_text(encoding="utf-8").split()
    if not tokens:
        raise RuntimeError(
            f"{hash_file}: the lock file is empty, so it records no digest; refusing "
            "to guess whether the artifact was ever completed"
        )
    return tokens[0]


def _verify_or_write_lock(path: Path, digest: str) -> None:
    """Adopt a matching `.sha256` or write a missing one; a different digest raises."""
    hash_file = _hash_path(path)
    recorded = _recorded_digest(hash_file)
    if recorded is None:
        hash_file.write_text(digest + "\n", encoding="utf-8")
        return
    if recorded != digest:
        raise RuntimeError(
            f"{path}: locked hash {recorded} does not match the file ({digest}); "
            "the completed OOF artifact changed after it was written"
        )


def _publish_locked(path: Path, write: Callable[[Any], None]) -> Path:
    """Publish a deterministic artifact without replacing a different locked one.

    The bytes are staged in a same-directory temp file and hashed *before* the
    destination is touched. An existing `.sha256` sidecar is compared with the staged
    digest first: a different payload raises and leaves the published bytes and its
    sidecar unchanged; an identical payload keeps the published file (and completes a
    missing sidecar after an interrupted publish). A per-target flock serialises the
    read/replace/write sequence so two writers cannot both see "no sidecar".
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        digest = file_sha256(temporary_path)
        try:
            import fcntl
        except ImportError:  # non-POSIX: single-writer semantics only
            guard = None
        else:
            guard = open(str(path) + ".publish-lock", "a")
            fcntl.flock(guard, fcntl.LOCK_EX)
        try:
            recorded = _recorded_digest(_hash_path(path))
            if recorded is not None:
                if recorded != digest:
                    raise RuntimeError(
                        f"{path}: locked hash {recorded} does not match the new "
                        f"payload ({digest}); the published artifact was left "
                        "unchanged (write-once)"
                    )
                if path.is_file():
                    actual = file_sha256(path)
                    if actual != recorded:
                        raise RuntimeError(
                            f"{path}: hash {actual} no longer matches its locked "
                            f"sidecar {recorded}; the published artifact was changed "
                            "after completion and is not replaced"
                        )
                    temporary_path.unlink()
                    return path
            elif _hash_path(path).exists() and not path.is_file():
                raise RuntimeError(
                    f"{path}: {_hash_path(path).name} exists but the artifact is "
                    "missing; refusing to write a new payload over an old lock"
                )
            os.replace(temporary_path, path)
            _hash_path(path).write_text(digest + "\n", encoding="utf-8")
            return path
        finally:
            if guard is not None:
                guard.close()
    except BaseException:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _write_once_locked_json(path: Path, payload: Dict[str, Any]) -> Path:
    """Write canonical JSON once and lock it; a different content raises.

    Same content is a no-op (a missing sidecar is completed); the completion record is
    never replaced by a different one, and a sidecar without its record is refused.
    """
    text = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
        )
        + "\n"
    )
    hash_file = _hash_path(path)
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(
                f"{path}: already written with different content; the OOF "
                "completion record is write-once (delete nothing, rerun under a new "
                "run directory)"
            )
        _verify_or_write_lock(path, file_sha256(path))
        return path
    if hash_file.exists():
        raise RuntimeError(
            f"{path}: {hash_file.name} exists but the record is missing; refusing "
            "to write a new completion record over an old lock"
        )
    _publish_locked(path, lambda handle: handle.write(text))
    return path


def _load_existing_summary(
    path: Path,
    record: Dict[str, Any],
    labels: np.ndarray,
    probs: np.ndarray,
    grid_digest: str,
    oof_digest: str,
) -> Dict[str, Any]:
    """Validate an already published OOF summary instead of rewriting its date.

    The summary embeds the write date, so a rerun must not regenerate it: the
    existing bytes are kept once they are proven to belong to this OOF frame, grid
    and locked τ. An unlocked summary is adopted only after the τ is recomputed from
    the frame; a locked one is checked against its sidecar.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"{path}: cannot read the OOF summary: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{path}: the OOF summary is not a JSON object")
    for key, expected in (
        ("stage", "oof"),
        ("model_name", record["model_name"]),
        ("img_size", int(record["img_size"])),
        ("k_folds", int(record["k_folds"])),
    ):
        actual = payload.get(key)
        if key in ("img_size", "k_folds") and actual is not None:
            try:
                actual = int(actual)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"{path}: {key} is not an integer: {payload.get(key)!r}"
                ) from error
        if actual != expected:
            raise RuntimeError(
                f"{path}: {key} is {payload.get(key)!r}, expected {expected!r}; the "
                "summary belongs to another run"
            )
    tau = float(record["tau"])
    try:
        summary_tau = float(payload["tau"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"{path}: no usable tau: {error}") from error
    if summary_tau != tau:
        raise RuntimeError(
            f"{path}: tau is {summary_tau}, but the cv record locks {tau}; the "
            "summary was written for another threshold"
        )
    target = record.get("target_sensitivity")
    if target is not None:
        try:
            summary_target = float(payload.get("target_sensitivity"))
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"{path}: target_sensitivity is {payload.get('target_sensitivity')!r}, "
                f"expected {target!r}"
            ) from error
        if summary_target != float(target):
            raise RuntimeError(
                f"{path}: target_sensitivity is {payload.get('target_sensitivity')!r}, "
                f"expected {target!r}"
            )
    selection = payload.get("tau_selection")
    if not isinstance(selection, dict):
        raise RuntimeError(f"{path}: tau_selection is missing")
    try:
        selection_tau = float(selection.get("tau"))
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"{path}: tau_selection.tau is not a number: {selection.get('tau')!r}"
        ) from error
    if selection_tau != tau:
        raise RuntimeError(f"{path}: tau_selection.tau disagrees with the locked tau")
    if selection.get("oof_csv") != OOF_CSV_NAME:
        raise RuntimeError(
            f"{path}: tau_selection.oof_csv is {selection.get('oof_csv')!r}, "
            f"expected {OOF_CSV_NAME!r}"
        )
    if selection.get("oof_sha256") != oof_digest:
        raise RuntimeError(
            f"{path}: tau_selection.oof_sha256 does not match {OOF_CSV_NAME}; the "
            "OOF csv changed after the summary was written"
        )
    grid = payload.get("tau_grid")
    if not isinstance(grid, dict):
        raise RuntimeError(f"{path}: tau_grid is missing")
    if grid.get("file") != TAU_GRID_NAME or grid.get("sha256") != grid_digest:
        raise RuntimeError(
            f"{path}: tau_grid does not bind the published {TAU_GRID_NAME}; the grid "
            "changed after the summary was written"
        )
    trace = payload.get("tau_trace")
    if not isinstance(trace, dict) or float(trace.get("threshold")) != tau:
        raise RuntimeError(f"{path}: tau_trace does not repeat the locked tau")
    if _recorded_digest(_hash_path(path)) is None and target is not None:
        reproduced = oof_threshold(labels, probs, float(target))
        if reproduced != tau:
            raise RuntimeError(
                f"{path}: tau {tau} does not reproduce oof_threshold {reproduced} on "
                "this OOF frame; refusing to adopt an unlocked summary"
            )
    _verify_or_write_lock(path, file_sha256(path))
    return payload


def verify_oof_artifacts(
    record: Dict[str, Any], *, directory: Optional[Path] = None
) -> Dict[str, Any]:
    """Verify the locked write-once completion record and every bound artifact.

    Returns the completion payload. Raises when the completion record is missing,
    unlocked or modified, when any of the three artifacts is missing/changed, or when
    the completion record's identity, τ or target sensitivity disagrees with the cv
    record. Read-only: it never writes or repairs. `selection` calls this before a
    candidate can enter a ranking.
    """
    directory = (
        Path(directory)
        if directory is not None
        else run_dir(record["model_name"], record["img_size"])
    )
    completion_path = directory / OOF_COMPLETION_NAME
    if not completion_path.is_file():
        raise RuntimeError(
            f"{completion_path}: the OOF completion record is missing; the run did "
            "not finish writing the OOF csv/grid/summary, so its τ cannot be used"
        )
    digest = file_sha256(completion_path)
    recorded = _recorded_digest(_hash_path(completion_path))
    if recorded is None:
        raise RuntimeError(
            f"{completion_path}: not locked ({_hash_path(completion_path).name} is "
            "missing); the completion record is not write-once evidence"
        )
    if recorded != digest:
        raise RuntimeError(
            f"{completion_path}: hash mismatch (locked {recorded}, file {digest}); "
            "the completion record changed after it was written"
        )
    try:
        payload = json.loads(completion_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"{completion_path}: cannot read the completion record: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise RuntimeError(f"{completion_path}: the completion record is not an object")
    if payload.get("version") != OOF_COMPLETION_VERSION:
        raise RuntimeError(
            f"{completion_path}: version is {payload.get('version')!r}, expected "
            f"{OOF_COMPLETION_VERSION}"
        )
    for key, expected, cast in (
        ("model_name", record["model_name"], str),
        ("img_size", int(record["img_size"]), int),
        ("k_folds", int(record["k_folds"]), int),
        ("tau", float(record["tau"]), float),
    ):
        try:
            actual = cast(payload[key])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"{completion_path}: no usable {key}: {error}"
            ) from error
        if actual != expected:
            raise RuntimeError(
                f"{completion_path}: {key} is {payload.get(key)!r}, expected "
                f"{expected!r}; the completion record belongs to another run"
            )
    target = record.get("target_sensitivity")
    if target is not None:
        try:
            completion_target = float(payload.get("target_sensitivity"))
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"{completion_path}: target_sensitivity is "
                f"{payload.get('target_sensitivity')!r}, expected {target!r}"
            ) from error
        if completion_target != float(target):
            raise RuntimeError(
                f"{completion_path}: target_sensitivity is "
                f"{payload.get('target_sensitivity')!r}, expected {target!r}"
            )
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        raise RuntimeError(f"{completion_path}: artifacts is missing")
    expected_files = {
        "oof_csv": OOF_CSV_NAME,
        "tau_grid": TAU_GRID_NAME,
        "oof_metrics": OOF_METRICS_NAME,
    }
    actual_digests: Dict[str, str] = {}
    for key, filename in expected_files.items():
        entry = artifacts.get(key)
        if not isinstance(entry, dict) or entry.get("file") != filename:
            raise RuntimeError(
                f"{completion_path}: artifacts.{key} does not name {filename!r}"
            )
        bound = entry.get("sha256")
        if not isinstance(bound, str) or len(bound.strip()) != 64:
            raise RuntimeError(
                f"{completion_path}: artifacts.{key}.sha256 is missing or invalid"
            )
        artifact_path = directory / filename
        if not artifact_path.is_file():
            raise RuntimeError(
                f"{artifact_path}: bound by the OOF completion record but missing"
            )
        actual = file_sha256(artifact_path)
        if actual != bound.strip().lower():
            raise RuntimeError(
                f"{artifact_path}: hash {actual} does not match the completion "
                f"record's {bound}; the artifact changed after completion"
            )
        if key in ("tau_grid", "oof_metrics"):
            sidecar = _recorded_digest(_hash_path(artifact_path))
            if sidecar is None:
                raise RuntimeError(
                    f"{artifact_path}: not locked; the completed artifact has no "
                    ".sha256 sidecar"
                )
            if sidecar != actual:
                raise RuntimeError(
                    f"{artifact_path}: sidecar {sidecar} disagrees with the file "
                    f"({actual})"
                )
        actual_digests[key] = actual
    try:
        summary = json.loads(
            (directory / OOF_METRICS_NAME).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"{directory / OOF_METRICS_NAME}: cannot read the OOF summary: {error}"
        ) from error
    if not isinstance(summary, dict):
        raise RuntimeError(
            f"{directory / OOF_METRICS_NAME}: the OOF summary is not an object"
        )
    try:
        summary_tau = float(summary["tau"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"{directory / OOF_METRICS_NAME}: no usable tau: {error}"
        ) from error
    if summary_tau != float(record["tau"]):
        raise RuntimeError(
            f"{directory / OOF_METRICS_NAME}: tau is {summary_tau}, but the cv "
            f"record locks {record['tau']}"
        )
    selection = summary.get("tau_selection")
    if not isinstance(selection, dict) or (
        selection.get("oof_sha256") != actual_digests["oof_csv"]
    ):
        raise RuntimeError(
            f"{directory / OOF_METRICS_NAME}: tau_selection.oof_sha256 does not bind "
            f"{OOF_CSV_NAME}"
        )
    grid = summary.get("tau_grid")
    if not isinstance(grid, dict) or grid.get("sha256") != actual_digests["tau_grid"]:
        raise RuntimeError(
            f"{directory / OOF_METRICS_NAME}: tau_grid.sha256 does not bind "
            f"{TAU_GRID_NAME}"
        )
    return payload


def write_oof_metrics(
    record: Dict[str, Any], oof_df: pd.DataFrame, *, now: Optional[datetime] = None
) -> Path:
    """Publish the τ grid, the OOF summary and the write-once completion record.

    M §15.2/§15.6.3: the grid CSV and the summary JSON live next to
    `cv_record.json` and `oof_predictions.csv` in `cv_record.run_dir`, and
    `oof_completion.json` is written last as the proof that all three exist and
    belong to the same run/τ. Every artifact is staged, hashed and published without
    clobbering a different locked payload, so an interruption can be retried: a
    completed grid/summary is kept, a missing completion record is written, and a
    changed artifact raises instead of being replaced. JSON is sorted and
    `allow_nan=False`; undefined cells are `null`.
    """
    directory = run_dir(record["model_name"], record["img_size"])
    # A completion record means the artifact set is complete: verify it before any
    # write, so a deleted/changed artifact fails without being regenerated.
    if (directory / OOF_COMPLETION_NAME).is_file():
        verify_oof_artifacts(record, directory=directory)
    labels, probs = _validated_binary(
        oof_df["label"].to_numpy(), oof_df["prob"].to_numpy()
    )
    grid = tau_grid_rows(labels, probs)
    grid_path = directory / TAU_GRID_NAME
    frame = pd.DataFrame(grid, columns=TAU_GRID_COLUMNS)
    _publish_locked(
        grid_path,
        lambda handle: frame.to_csv(handle, index=False, columns=TAU_GRID_COLUMNS),
    )
    grid_digest = file_sha256(grid_path)
    oof_path = directory / OOF_CSV_NAME
    if not oof_path.is_file():
        raise RuntimeError(
            f"{oof_path}: the OOF predictions csv is missing; write it before the "
            "OOF metric summary"
        )
    oof_digest = file_sha256(oof_path)
    summary_path = directory / OOF_METRICS_NAME
    if summary_path.is_file():
        _load_existing_summary(
            summary_path, record, labels, probs, grid_digest, oof_digest
        )
    else:
        payload = oof_metrics_record(
            record,
            oof_df,
            tau_grid=grid,
            tau_grid_sha256=grid_digest,
            oof_sha256=oof_digest,
            now=now,
        )
        _publish_locked(
            summary_path,
            lambda handle: json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                allow_nan=False,
                default=_json_default,
            ),
        )
    completion = {
        "version": OOF_COMPLETION_VERSION,
        "stage": "oof",
        "model_name": record["model_name"],
        "img_size": int(record["img_size"]),
        "k_folds": int(record["k_folds"]),
        "tau": float(record["tau"]),
        "target_sensitivity": record.get("target_sensitivity"),
        "artifacts": {
            "oof_csv": {"file": OOF_CSV_NAME, "sha256": file_sha256(oof_path)},
            "tau_grid": {"file": TAU_GRID_NAME, "sha256": file_sha256(grid_path)},
            "oof_metrics": {
                "file": OOF_METRICS_NAME,
                "sha256": file_sha256(summary_path),
            },
        },
    }
    _write_once_locked_json(directory / OOF_COMPLETION_NAME, completion)
    return summary_path
