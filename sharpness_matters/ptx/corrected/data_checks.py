"""Pre-run data checks (baseline_correction.md Section 9) — read-only.

# B (Section 9.4, approved 23 Nov 2026): the reference baseline assumed the datasets
#   were correct (PTX-498 mask value range, SIIM DICOM polarity, VinDr bit-depth
#   handling, SIIM ImageId -> file mapping, PTX-498 orientation) and stage A never
#   checked any of them. New: one script that inspects the data ONCE, after the
#   datasets are mounted and before stage A, and writes a dated report
#   (`reports/data_checks_<YYYY-MM-DD>.md` + `.json`).
#   The script only reads: it never writes into a dataset root, never moves or
#   renames data, never trains and never loads a model. Every check closes with
#   exactly one status:
#     "ISSUE -> B item <no>" | "NO CHANGE NEEDED (evidence: ...)" |
#     "OPEN (reason: ...)"   | "NOT RUN (path missing)"
#   An ambiguous result is OPEN, never "no change needed".
#   check: tests/corrected/test_data_checks.py

Checks and their B items (Section 9 rows):

* 9.2  PTX-498 mask unique values over ``Site*/<n>.5.mask.nii.gz`` -> B item 9.2
* 9.3a PhotometricInterpretation per dataset (MONOCHROME1 count + IDs) -> B item 9.3a
* 9.3b VinDr metadata distribution + unmodified vs ``BitsStored=16`` decode -> B 9.3b
* 9.4  SIIM ImageId -> file map, labelled-ID count and the author's 90/10 split
* GT-EMPTY positives whose GT mask has no foreground pixel (PTX-498 masks and
  SIIM positives) -> B item 7.4, because K1 saliency scoring raises on them
* 9.1  PTX-498 orientation vs SIIM overlays (human decision, always OPEN)

Known limit, recorded instead of hidden: with the installed decoders (pydicom
2.4.0, numpy handler and python-gdcm 3.0.25) ``BitsStored`` is not used when
decoding *uncompressed* pixel data, so forcing it cannot change those values. The
9.3b comparison still runs and reports pixel-level equality/difference; whether a
difference found on real files is meaningful stays a human decision (OPEN).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import tempfile
import unicodedata
import warnings
from collections import Counter
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import click
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import sklearn
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from sharpness_matters.config.load_config import cfg
from sharpness_matters.ptx.corrected.frozen import repo_root, sha256_file

# --------------------------------------------------------------------------- paths

REPORT_PREFIX = "data_checks"
OVERLAY_SUFFIX = "_overlays"
SIIM_TRAIN_DIRNAME = "dicom-images-train"
SIIM_RLE_NAME = "train-rle.csv"
# The author globs ``dicom-images-train/*/*/*.dcm``; the flatter layouts are listed
# so a differently unpacked copy of the same dataset still resolves. The pattern
# that matched is recorded in the report, never swapped silently.
SIIM_DICOM_PATTERNS: Tuple[str, ...] = (
    f"{SIIM_TRAIN_DIRNAME}/*/*/*.dcm",
    f"{SIIM_TRAIN_DIRNAME}/*/*.dcm",
    f"{SIIM_TRAIN_DIRNAME}/*.dcm",
    "stage_2_train_images/*.dcm",
    "*.dcm",
)
VINDR_DICOM_PATTERNS: Tuple[str, ...] = ("*.dicom",)

# The author's SIIM split (siim_acr_classification_dataset.py): stratified 10%
# hold-out over ``label_df["ImageId"].unique()`` order with seed 42.
SIIM_TEST_SIZE = 0.1
SIIM_SPLIT_SEED = 42
# Protocol Section 4.7 / Section 9.4 table.
EXPECTED_SIIM: Dict[str, int] = {
    "labelled_ids": 10675,
    "dev_ids": 9607,
    "test_ids": 1068,
    "test_pos": 238,
    "test_neg": 830,
}

# ------------------------------------------------------------------------ statuses

ST_ISSUE = "ISSUE"
ST_NO_CHANGE = "NO CHANGE NEEDED"
ST_OPEN = "OPEN"
ST_NOT_RUN = "NOT RUN"
STATUS_CODES: Tuple[str, ...] = (ST_ISSUE, ST_NO_CHANGE, ST_OPEN, ST_NOT_RUN)

B_ITEM_CONSTANTS_NOTE = (
    "B items are the Section 9 rows of baseline_correction.md; '9.4-SIIM' is the "
    "SIIM ImageId -> file mapping row of the Section 9.4 table."
)


def status_issue(item: str) -> str:
    """``ISSUE -> B item <no>`` (the problem enters B as that item)."""
    return f"{ST_ISSUE} → B item {item}"


def status_no_change(evidence: str) -> str:
    """``NO CHANGE NEEDED (evidence: ...)`` — only with concrete evidence."""
    return f"{ST_NO_CHANGE} (evidence: {evidence})"


def status_open(reason: str) -> str:
    """``OPEN (reason)`` — ambiguous or undecidable results stay open."""
    return f"{ST_OPEN} ({reason})"


def status_not_run(reason: str = "path missing") -> str:
    """``NOT RUN (path missing)`` — a missing root is never reported as passing."""
    return f"{ST_NOT_RUN} ({reason})"


def status_code(status: str) -> str:
    """Status code of a status string (used for the report counts)."""
    for code in STATUS_CODES:
        if status.startswith(code):
            return code
    return "UNKNOWN"


# ------------------------------------------------------------------------- helpers


def _jsonable(value: Any) -> Any:
    """JSON-safe copy (numpy scalars, Paths, NaN)."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, bytes):
        return value.decode("latin-1", errors="replace")
    return value


def _result(
    check_id: str,
    title: str,
    status: str,
    summary: Sequence[str],
    data: Dict[str, Any],
) -> Dict[str, Any]:
    """One check record: id, title, single status, human summary, structured data."""
    return {
        "id": check_id,
        "title": title,
        "status": status,
        "code": status_code(status),
        "summary": [str(line) for line in summary],
        "data": _jsonable(data),
    }


def find_files(root: Path, patterns: Sequence[str]) -> Tuple[List[Path], str]:
    """Files matching the first non-empty pattern, sorted; also returns the pattern."""
    root = Path(root)
    for pattern in patterns:
        if not root.is_dir():
            return [], ""
        matches = sorted(path for path in root.glob(pattern) if path.is_file())
        if matches:
            return matches, pattern
    return [], ""


def _as_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _evenly_spaced(items: Sequence[Any], count: int) -> List[Any]:
    """Deterministic, evenly spread sample of ``count`` items (``count >= 1``)."""
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    stride = len(items) / float(count)
    return [items[int(index * stride)] for index in range(count)]


def _value_label(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return f"{float(value):.10g}"


def _warning_summary(messages: Sequence[str]) -> Dict[str, Any]:
    """Warnings text + count, unique messages capped so the report stays readable."""
    unique = sorted(set(messages))
    return {
        "n": len(messages),
        "messages": unique[:5],
        "n_distinct": len(unique),
    }


def _array_stats(values: np.ndarray) -> Dict[str, Any]:
    """min/max in pixel units and the bit count actually used (max magnitude)."""
    if values.size == 0:
        return {"min": None, "max": None, "bits_used": 0}
    low, high = int(values.min()), int(values.max())
    peak = max(abs(low), abs(high))
    return {"min": low, "max": high, "bits_used": int(peak).bit_length()}


def _nifti_array(path: Path) -> np.ndarray:
    """Load a NIfTI volume as a 2D float array (native grid, no resize)."""
    data = np.squeeze(np.asanyarray(nib.load(str(path)).get_fdata()))
    if data.ndim != 2:
        raise RuntimeError(
            f"{path} is not a 2D grid after squeeze: shape {data.shape}"
        )
    return data


# ------------------------------------------------------------- 9.2 PTX-498 masks

PTX498_MASK_TITLE = "PTX-498 mask values (row 9.2)"


def check_ptx498_masks(root: Path) -> Dict[str, Any]:
    """Unique mask values and counts over every PTX-498 mask (Section 9.2 / PTX-02).

    The stage-2 loader binarises with ``mask > 0`` (contract module 6), so a
    {0, 255} or multi-label mask still yields a {0, 1} GT; this check records the
    actual value range because the scorer's old ``* 255 -> uint8`` path assumed
    {0, 1} (Y7).
    """
    root = Path(root)
    files = sorted(path for path in root.glob("Site*/*.5.mask.nii.gz") if path.is_file())
    base: Dict[str, Any] = {
        "root": str(root),
        "n_mask_files": len(files),
        "binarisation": "stage-2 loaders use `mask > 0` (contract module 6)",
    }
    if not files:
        return _result(
            "9.2",
            PTX498_MASK_TITLE,
            status_open("reason: no Site*/<n>.5.mask.nii.gz under the PTX-498 root"),
            ["no PTX-498 mask file found"],
            base,
        )

    totals: Counter = Counter()
    non_binary: List[Dict[str, Any]] = []
    unreadable: List[Dict[str, Any]] = []
    for path in tqdm(files, desc="9.2 PTX-498 masks", leave=False):
        try:
            data = _nifti_array(path)
        except Exception as exc:  # unreadable mask -> the check cannot pass
            unreadable.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        values, counts = np.unique(data, return_counts=True)
        extra = []
        for value, count in zip(values, counts):
            label = _value_label(float(value))
            totals[label] += int(count)
            if label not in ("0", "1"):
                extra.append({"value": label, "pixels": int(count)})
        if extra:
            non_binary.append({"file": f"{path.parent.name}/{path.name}", "values": extra})

    top_values = [
        {"value": label, "pixels": count}
        for label, count in sorted(totals.items(), key=lambda item: -item[1])[:20]
    ]
    data = dict(base)
    data.update(
        {
            "n_non_binary_files": len(non_binary),
            "non_binary_files": non_binary[:20],
            "n_unreadable_files": len(unreadable),
            "unreadable_files": unreadable[:10],
            "value_counts": top_values,
            "total_pixels": int(sum(totals.values())),
        }
    )
    summary = [
        f"mask files: {len(files)}; distinct values: {len(totals)}",
        "top values: "
        + ", ".join(f"{item['value']} x {item['pixels']}" for item in top_values[:5]),
    ]
    if unreadable:
        summary.append(f"unreadable masks: {len(unreadable)}")
    if non_binary:
        examples = ", ".join(
            f"{item['file']} -> {[v['value'] for v in item['values']]}"
            for item in non_binary[:3]
        )
        summary.append(
            f"values outside {{0, 1}} in {len(non_binary)} mask file(s): {examples}"
        )
        return _result("9.2", PTX498_MASK_TITLE, status_issue("9.2"), summary, data)
    if unreadable:
        return _result(
            "9.2",
            PTX498_MASK_TITLE,
            status_open(f"reason: {len(unreadable)} mask file(s) could not be read"),
            summary,
            data,
        )
    summary.append("every mask value is 0 or 1")
    return _result(
        "9.2",
        PTX498_MASK_TITLE,
        status_no_change(f"all {len(files)} mask files hold only values 0 and 1"),
        summary,
        data,
    )


# ------------------------------------------------------- 9.3a PhotometricInterpretation

PHOTOMETRIC_TITLE = "{dataset} PhotometricInterpretation (row 9.3a)"


def check_photometric(
    root: Path, dataset: str, patterns: Sequence[str]
) -> Dict[str, Any]:
    """PhotometricInterpretation distribution + MONOCHROME1 IDs (Section 9.3a / Y8a).

    The author's SIIM loader reads ``pixel_array`` without looking at the tag, so a
    MONOCHROME1 image would enter the pipeline with inverted polarity.
    """
    root = Path(root)
    title = PHOTOMETRIC_TITLE.format(dataset=dataset)
    files, pattern = find_files(root, patterns)
    base: Dict[str, Any] = {
        "root": str(root),
        "dataset": dataset,
        "pattern": pattern,
        "n_dicom_files": len(files),
    }
    if not files:
        return _result(
            "9.3a",
            title,
            status_open("reason: no DICOM file under the dataset root"),
            ["no DICOM file found"],
            base,
        )

    counts: Counter = Counter()
    monochrome1: List[str] = []
    missing: List[str] = []
    unreadable: List[Dict[str, Any]] = []
    for path in tqdm(files, desc=f"9.3a {dataset} headers", leave=False):
        try:
            header = pydicom.dcmread(str(path), stop_before_pixels=True)
        except Exception as exc:
            unreadable.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        value = header.get("PhotometricInterpretation", None)
        label = str(value).strip() if value is not None else ""
        if not label:
            # Absent or zero-length: the polarity is unknown, never assumed.
            label = "MISSING"
            missing.append(path.stem)
        elif label == "MONOCHROME1":
            monochrome1.append(path.stem)
        counts[label] += 1

    data = dict(base)
    data.update(
        {
            "distribution": [
                {"photometric_interpretation": label, "n_files": count}
                for label, count in sorted(counts.items(), key=lambda item: -item[1])
            ],
            "monochrome1_count": len(monochrome1),
            "monochrome1_ids": sorted(monochrome1)[:500],
            "monochrome1_ids_truncated": max(0, len(monochrome1) - 500),
            "missing_tag_count": len(missing),
            "missing_tag_ids": sorted(missing)[:50],
            "n_unreadable": len(unreadable),
            "unreadable_files": unreadable[:10],
        }
    )
    summary = [
        "distribution: "
        + ", ".join(f"{label} x {count}" for label, count in counts.most_common())
    ]
    if monochrome1:
        summary.append(
            f"MONOCHROME1: {len(monochrome1)} file(s), e.g. {sorted(monochrome1)[:5]}"
        )
        return _result("9.3a", title, status_issue("9.3a"), summary, data)
    if missing:
        summary.append(f"tag missing on {len(missing)} file(s), e.g. {sorted(missing)[:5]}")
        return _result(
            "9.3a",
            title,
            status_open(
                f"reason: PhotometricInterpretation missing on {len(missing)} of "
                f"{len(files)} file(s)"
            ),
            summary,
            data,
        )
    if unreadable:
        summary.append(f"unreadable headers: {len(unreadable)}")
        return _result(
            "9.3a",
            title,
            status_open(f"reason: {len(unreadable)} header(s) could not be read"),
            summary,
            data,
        )
    summary.append("no MONOCHROME1 image")
    return _result(
        "9.3a",
        title,
        status_no_change(f"0 of {len(files)} file(s) are MONOCHROME1"),
        summary,
        data,
    )


# ------------------------------------------------------------ 9.3b VinDr bit depth

VINDR_BITS_TITLE = "VinDr bit depth: unmodified vs forced BitsStored=16 (row 9.3b)"
VINDR_FORCED_BITS_STORED = 16


def _pixel_meta(header: Any) -> Dict[str, Any]:
    """The metadata tuple the 9.3b grouping uses."""
    meta = getattr(header, "file_meta", None)
    transfer_syntax = getattr(meta, "TransferSyntaxUID", None) if meta is not None else None
    return {
        "BitsStored": _as_int(header.get("BitsStored")),
        "BitsAllocated": _as_int(header.get("BitsAllocated")),
        "HighBit": _as_int(header.get("HighBit")),
        "PixelRepresentation": _as_int(header.get("PixelRepresentation")),
        "TransferSyntax": str(transfer_syntax) if transfer_syntax is not None else "MISSING",
    }


def _meta_key(meta: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        meta["BitsStored"],
        meta["BitsAllocated"],
        meta["HighBit"],
        meta["PixelRepresentation"],
        meta["TransferSyntax"],
    )


def decode_unmodified(path: Path) -> Tuple[np.ndarray, List[str]]:
    """Decode with the file's own metadata (``pixel_array``) and capture warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dataset = pydicom.dcmread(str(path))
        array = np.asarray(dataset.pixel_array)
    return array, [f"{type(item.message).__name__}: {item.message}" for item in caught]


def decode_forced_bits_stored(
    path: Path, bits: int = VINDR_FORCED_BITS_STORED
) -> Tuple[np.ndarray, List[str]]:
    """Decode the author's way: set ``BitsStored`` before touching ``pixel_array``.

    Replicates ``VinDataset.load_dicom`` (vin_dataset.py L137-145): ``dcmread``,
    ``dicom.BitsStored = 16``, then ``pixel_array``.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dataset = pydicom.dcmread(str(path))
        dataset.BitsStored = bits
        array = np.asarray(dataset.pixel_array)
    return array, [f"{type(item.message).__name__}: {item.message}" for item in caught]


def compare_decodes(
    original: np.ndarray, forced: np.ndarray, bits_stored: Optional[int]
) -> Dict[str, Any]:
    """Pixel-level comparison of the two decodes (Section 9.3b evidence)."""
    row: Dict[str, Any] = {
        "shape_original": list(np.shape(original)),
        "shape_forced": list(np.shape(forced)),
        "comparable": bool(np.shape(original) == np.shape(forced)),
        "exact_equal": bool(
            np.shape(original) == np.shape(forced) and np.array_equal(original, forced)
        ),
    }
    if not row["comparable"]:
        return row
    left = np.asarray(original).astype(np.int64, copy=False)
    right = np.asarray(forced).astype(np.int64, copy=False)
    difference = np.abs(left - right)
    total = int(difference.size)
    changed = int(np.count_nonzero(difference))
    limit = 2 ** int(bits_stored) - 1 if bits_stored is not None else None
    row.update(
        {
            "n_pixels": total,
            "n_changed": changed,
            "fraction_changed": (changed / total) if total else 0.0,
            "max_abs_diff": int(difference.max()) if total else 0,
            "original": _array_stats(left),
            "forced": _array_stats(right),
            "bits_stored_limit": limit,
            "original_exceeds_bits_stored": (
                None if limit is None else bool(total and int(left.max()) > limit)
            ),
            "forced_exceeds_bits_stored": (
                None if limit is None else bool(total and int(right.max()) > limit)
            ),
        }
    )
    return row


def _is_compressed(transfer_syntax: str) -> Optional[bool]:
    if transfer_syntax in ("MISSING", "", "None"):
        return None
    try:
        return bool(pydicom.uid.UID(transfer_syntax).is_compressed)
    except Exception:
        return None


def check_vindr_bit_depth(root: Path, samples_per_group: int = 5) -> Dict[str, Any]:
    """VinDr metadata distribution + decode comparison (Section 9.3b / Y8b).

    For every metadata group, up to ``samples_per_group`` files are decoded twice
    (unmodified, then with ``BitsStored = 16``). Equality is evidence that the
    author's intervention changes nothing; a difference only shows that it changes
    the result, never which decode is right, so a difference stays OPEN.
    """
    root = Path(root)
    files, pattern = find_files(root, VINDR_DICOM_PATTERNS)
    base: Dict[str, Any] = {
        "root": str(root),
        "pattern": pattern,
        "n_dicom_files": len(files),
        "samples_per_group": samples_per_group,
        "forced_bits_stored": VINDR_FORCED_BITS_STORED,
    }
    if not files:
        return _result(
            "9.3b",
            VINDR_BITS_TITLE,
            status_open("reason: no *.dicom under the VinDr root"),
            ["no VinDr DICOM file found"],
            base,
        )

    groups: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    unreadable: List[Dict[str, Any]] = []
    for path in tqdm(files, desc="9.3b VinDr metadata", leave=False):
        try:
            header = pydicom.dcmread(str(path), stop_before_pixels=True)
        except Exception as exc:
            unreadable.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        meta = _pixel_meta(header)
        key = _meta_key(meta)
        slot = groups.setdefault(key, {"meta": meta, "files": []})
        slot["files"].append(path)

    distribution = [
        dict(slot["meta"], n_files=len(slot["files"]))
        for _, slot in sorted(groups.items(), key=lambda item: -len(item[1]["files"]))
    ]

    samples: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []
    n_equal = 0
    n_differing = 0
    n_failed = 0
    for key, slot in sorted(groups.items(), key=lambda item: -len(item[1]["files"])):
        for path in _evenly_spaced(slot["files"], samples_per_group):
            try:
                original, warnings_original = decode_unmodified(path)
                forced, warnings_forced = decode_forced_bits_stored(
                    path, VINDR_FORCED_BITS_STORED
                )
            except Exception as exc:
                n_failed += 1
                samples.append(
                    {"file": path.name, "error": f"{type(exc).__name__}: {exc}"}
                )
                details.append(
                    {
                        "file": path.name,
                        "group": slot["meta"],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            comparison = compare_decodes(original, forced, slot["meta"]["BitsStored"])
            if comparison["exact_equal"]:
                n_equal += 1
            else:
                n_differing += 1
            warnings_unmodified = _warning_summary(warnings_original)
            warnings_forced_summary = _warning_summary(warnings_forced)
            row: Dict[str, Any] = {
                "file": path.name,
                "BitsStored": slot["meta"]["BitsStored"],
                "BitsAllocated": slot["meta"]["BitsAllocated"],
                "HighBit": slot["meta"]["HighBit"],
                "PixelRepresentation": slot["meta"]["PixelRepresentation"],
                "TransferSyntax": slot["meta"]["TransferSyntax"],
                "exact_equal": comparison["exact_equal"],
                "n_changed": comparison.get("n_changed"),
                "fraction_changed": comparison.get("fraction_changed"),
                "max_abs_diff": comparison.get("max_abs_diff"),
                "warnings_unmodified_n": warnings_unmodified["n"],
                "warnings_forced_n": warnings_forced_summary["n"],
                "warnings_unmodified": warnings_unmodified["messages"],
                "warnings_forced": warnings_forced_summary["messages"],
            }
            for side, stats in (
                ("original", comparison.get("original", {})),
                ("forced", comparison.get("forced", {})),
            ):
                row[f"{side}_min"] = stats.get("min")
                row[f"{side}_max"] = stats.get("max")
                row[f"{side}_bits_used"] = stats.get("bits_used")
                row[f"{side}_exceeds_bits_stored"] = comparison.get(
                    f"{side}_exceeds_bits_stored"
                )
            samples.append(row)
            details.append(
                {
                    "file": path.name,
                    "group": slot["meta"],
                    "warnings_unmodified": warnings_unmodified,
                    "warnings_forced": warnings_forced_summary,
                    "comparison": comparison,
                }
            )

    compressed = {_is_compressed(slot["meta"]["TransferSyntax"]) for slot in groups.values()}
    n_sampled = n_equal + n_differing + n_failed
    unreadable_examples = [row["file"] for row in unreadable[:5]]
    failed_examples = [
        row["file"] for row in samples if row.get("error") is not None
    ][:5]
    data = dict(base)
    data.update(
        {
            "n_groups": len(groups),
            "distribution": distribution,
            "n_unreadable": len(unreadable),
            "unreadable_files": unreadable[:10],
            "n_sampled": n_sampled,
            "n_equal": n_equal,
            "n_differing": n_differing,
            "n_failed": n_failed,
            "samples": samples,
            "samples_detail": details,
            "any_compressed": compressed,
        }
    )
    summary = [
        f"metadata groups: {len(groups)}; sampled files: {n_sampled}",
        f"pixel-identical: {n_equal}; differing: {n_differing}; failed: {n_failed}",
        "groups: "
        + "; ".join(
            f"(BS={row['BitsStored']}, BA={row['BitsAllocated']}, HB={row['HighBit']}, "
            f"PR={row['PixelRepresentation']}, {row['TransferSyntax']}) x {row['n_files']}"
            for row in distribution[:5]
        ),
    ]
    if unreadable:
        summary.append(
            f"unreadable headers: {len(unreadable)} (e.g. {unreadable_examples})"
        )
    if n_failed:
        summary.append(
            f"{n_failed} sampled file(s) could not be decoded (e.g. {failed_examples})"
        )
    if n_sampled == 0:
        summary.append(
            f"nothing was compared: 0 of {len(files)} DICOM file(s) yielded a pixel array"
        )
        return _result(
            "9.3b",
            VINDR_BITS_TITLE,
            status_open(
                f"reason: 0 of {len(files)} DICOM file(s) could be decoded, so no pixel "
                "comparison was possible"
            ),
            summary,
            data,
        )
    if unreadable or n_failed:
        problems = []
        if unreadable:
            problems.append(f"{len(unreadable)} unreadable header(s)")
        if n_failed:
            problems.append(f"{n_failed} decode failure(s)")
        summary.append(
            f"only {n_sampled} of {len(files)} file(s) were compared; equality on the "
            "readable subset is not evidence for the whole dataset"
        )
        return _result(
            "9.3b",
            VINDR_BITS_TITLE,
            status_open(
                f"reason: {' and '.join(problems)} among {len(files)} file(s); only "
                f"{n_sampled} file(s) were compared"
            ),
            summary,
            data,
        )
    if n_differing:
        summary.append(
            "same min-max range is not proof; which decode is correct is not decided "
            "here (human review of the warning cause and the real bit encoding)"
        )
        return _result(
            "9.3b",
            VINDR_BITS_TITLE,
            status_open(
                f"reason: forced and unmodified decode differ on {n_differing} of "
                f"{n_sampled} sampled file(s); which decode is correct "
                "requires human review"
            ),
            summary,
            data,
        )
    if compressed == {False}:
        summary.append(
            "all sampled files are uncompressed, so BitsStored does not enter the "
            "decode; equality shows the intervention is a no-op for these files"
        )
    summary.append("no pixel value changed between the two decodes")
    return _result(
        "9.3b",
        VINDR_BITS_TITLE,
        status_no_change(
            f"pixel-identical on {n_equal} of {n_equal} sampled file(s) across "
            f"{len(groups)} metadata group(s)"
        ),
        summary,
        data,
    )


# ----------------------------------------------------- SIIM ImageId -> file mapping

SIIM_MAPPING_TITLE = "SIIM-ACR ImageId -> DICOM mapping and author split (row 9.4)"


def _label_columns(label_df: pd.DataFrame) -> Tuple[str, str]:
    """The ImageId / EncodedPixels columns (the author's CSV keeps a leading space)."""
    stripped = {str(column).strip(): column for column in label_df.columns}
    missing = [name for name in ("ImageId", "EncodedPixels") if name not in stripped]
    if missing:
        raise KeyError(f"train-rle.csv is missing columns {missing}")
    return stripped["ImageId"], stripped["EncodedPixels"]


def author_label_frame(
    label_df: pd.DataFrame,
) -> Tuple[List[Any], Dict[Any, int], int]:
    """Replicate the author's label rule without importing the dataset class.

    ``process_labels`` sets label 1 when *any* row of an ImageId has
    ``row[" EncodedPixels"] != " -1"`` and iterates ``label_df["ImageId"].unique()``.
    The literal rule is kept next to a whitespace-normalised one
    (``strip() != "-1"``); any ImageId where the two disagree is counted and
    reported, because the literal rule would label a bare ``-1`` as positive.
    """
    id_col, encoded_col = _label_columns(label_df)
    encoded = label_df[encoded_col].astype(str)
    normalised = encoded.str.strip() != "-1"
    literal = encoded != " -1"
    grouped = normalised.groupby(label_df[id_col], sort=False).any()
    grouped_literal = literal.groupby(label_df[id_col], sort=False).any()
    image_ids = list(label_df[id_col].unique())
    labels = {image_id: int(bool(grouped[image_id])) for image_id in image_ids}
    labels_literal = {image_id: int(bool(grouped_literal[image_id])) for image_id in image_ids}
    disagreements = sum(1 for image_id in image_ids if labels[image_id] != labels_literal[image_id])
    return image_ids, labels, disagreements


def author_split(
    image_ids: Sequence[Any], labels: Dict[Any, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """The author's ``train_test_split(stratify, test_size=0.1, random_state=42)``."""
    split_labels = [labels[image_id] for image_id in image_ids]
    indices = np.arange(len(image_ids))
    return train_test_split(
        indices,
        stratify=split_labels,
        test_size=SIIM_TEST_SIZE,
        random_state=SIIM_SPLIT_SEED,
    )


def check_siim_mapping(
    root: Path, expected: Optional[Dict[str, int]] = None
) -> Dict[str, Any]:
    """ImageId -> file uniqueness, labelled-ID count and the author's 90/10 split."""
    root = Path(root)
    rle_path = root / SIIM_RLE_NAME
    files, pattern = find_files(root, SIIM_DICOM_PATTERNS)
    file_map: Dict[str, List[Path]] = {}
    for path in files:
        file_map.setdefault(path.stem, []).append(path)
    expected_counts = dict(EXPECTED_SIIM if expected is None else expected)
    base: Dict[str, Any] = {
        "root": str(root),
        "dicom_pattern": pattern,
        "n_dicom_files": len(files),
        "rle_csv": str(rle_path),
        "expected": expected_counts,
    }
    if not rle_path.is_file():
        return _result(
            "9.4-SIIM",
            SIIM_MAPPING_TITLE,
            status_open(f"reason: {SIIM_RLE_NAME} not found under the SIIM root"),
            [f"{SIIM_RLE_NAME} not found"],
            base,
        )

    label_df = pd.read_csv(str(rle_path))
    image_ids, labels, disagreements = author_label_frame(label_df)
    try:
        train_idx, test_idx = author_split(image_ids, labels)
    except ValueError as exc:
        # The author's stratified split is undefined for a tiny label set (fewer than
        # two members in a class). Reported, never swallowed: no split, no pass.
        error_data = dict(base)
        error_data.update(
            {
                "n_labelled_ids": len(image_ids),
                "n_positive_ids": int(sum(labels.values())),
                "split_error": f"{type(exc).__name__}: {exc}",
            }
        )
        return _result(
            "9.4-SIIM",
            SIIM_MAPPING_TITLE,
            status_open(
                "reason: the author's stratified split is undefined for this label "
                f"set ({type(exc).__name__})"
            ),
            [f"{len(image_ids)} labelled ImageId(s) in the csv", str(exc)],
            error_data,
        )
    test_pos = int(sum(labels[image_ids[index]] for index in test_idx))
    observed = {
        "labelled_ids": len(image_ids),
        "dev_ids": int(len(train_idx)),
        "test_ids": int(len(test_idx)),
        "test_pos": test_pos,
        "test_neg": int(len(test_idx)) - test_pos,
    }

    labelled_ids = {str(image_id) for image_id in image_ids}
    missing = sorted(str(image_id) for image_id in image_ids if str(image_id) not in file_map)
    duplicates = sorted(
        stem
        for stem, paths in file_map.items()
        if len(paths) > 1 and stem in labelled_ids
    )
    mismatches = [
        {"field": field, "observed": observed[field], "expected": expected_counts[field]}
        for field in expected_counts
        if field in observed and observed[field] != expected_counts[field]
    ]

    data = dict(base)
    data.update(
        {
            "observed": observed,
            "mismatches": mismatches,
            "n_missing_files": len(missing),
            "missing_examples": missing[:5],
            "n_duplicate_image_ids": len(duplicates),
            "duplicate_examples": duplicates[:5],
            "n_unique_file_stems": len(file_map),
            "label_rule_disagreements": disagreements,
            "split": (
                f"train_test_split(test_size={SIIM_TEST_SIZE}, "
                f"random_state={SIIM_SPLIT_SEED})"
            ),
        }
    )
    summary = [
        "observed: "
        + ", ".join(f"{field}={value}" for field, value in observed.items()),
        "expected: "
        + ", ".join(f"{field}={value}" for field, value in expected_counts.items()),
        f"DICOM files: {len(files)} (pattern {pattern!r}); unique stems: {len(file_map)}",
    ]
    if disagreements:
        summary.append(
            f"{disagreements} ImageId(s) where the literal rule `!= \" -1\"` disagrees "
            "with `strip() != \"-1\"`"
        )
        return _result(
            "9.4-SIIM",
            SIIM_MAPPING_TITLE,
            status_open(
                f"reason: {disagreements} ImageId(s) depend on the whitespace of "
                "the EncodedPixels sentinel"
            ),
            summary,
            data,
        )
    if duplicates:
        summary.append(
            f"{len(duplicates)} ImageId(s) map to more than one file: "
            f"{duplicates[:5]}"
        )
        return _result(
            "9.4-SIIM", SIIM_MAPPING_TITLE, status_issue("9.4-SIIM"), summary, data
        )
    if missing:
        summary.append(f"{len(missing)} ImageId(s) have no DICOM file: {missing[:5]}")
        return _result(
            "9.4-SIIM",
            SIIM_MAPPING_TITLE,
            status_open(
                f"reason: {len(missing)} of {len(image_ids)} labelled ImageId(s) have "
                "no DICOM file with that filename stem"
            ),
            summary,
            data,
        )
    if mismatches:
        summary.append(
            "mismatches: "
            + ", ".join(
                f"{item['field']} {item['observed']} != {item['expected']}"
                for item in mismatches
            )
        )
        return _result(
            "9.4-SIIM",
            SIIM_MAPPING_TITLE,
            status_open(
                f"reason: {len(mismatches)} observed count(s) differ from the protocol "
                "expectation"
            ),
            summary,
            data,
        )
    summary.append("every labelled ImageId maps to exactly one file; counts match")
    return _result(
        "9.4-SIIM",
        SIIM_MAPPING_TITLE,
        status_no_change(
            f"{observed['labelled_ids']} labelled ImageIds, one file each; split "
            f"{observed['dev_ids']}/{observed['test_ids']} and test "
            f"{observed['test_pos']}/{observed['test_neg']} match"
        ),
        summary,
        data,
    )


# ---------------------------------------------------- 9.1 orientation overlays

ORIENTATION_TITLE = "PTX-498 orientation vs SIIM (row 9.1, human decision)"


def _ptx498_pairs(root: Path, count: int) -> List[Tuple[Path, Path]]:
    """First ``count`` PTX-498 image/mask pairs (image ``.4.img``, mask ``.5.mask``)."""
    pairs: List[Tuple[Path, Path]] = []
    if count <= 0:
        return pairs
    for image_path in sorted(Path(root).glob("Site*/*.4.img.nii.gz")):
        mask_path = image_path.with_name(
            image_path.name.replace(".4.img.nii.gz", ".5.mask.nii.gz")
        )
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
        if len(pairs) >= count:
            break
    return pairs


def _rle_decode(encoded: Any, size: int = 1024) -> np.ndarray:
    """Author's RLE decode: 1024x1024 grid, ``rle2mask(...).T`` (siim_acr_dataset.py)."""
    flat = np.zeros(size * size, dtype=np.uint8)
    tokens = np.asarray([int(token) for token in str(encoded).split()], dtype=np.int64)
    if tokens.size:
        starts = tokens[0::2]
        lengths = tokens[1::2]
        position = 0
        for start, length in zip(starts, lengths):
            position += int(start)
            flat[position:position + int(length)] = 1
            position += int(length)
    return flat.reshape(size, size).T


def _siim_positive_pairs(
    root: Path, count: int
) -> List[Tuple[str, Path, np.ndarray]]:
    """First ``count`` SIIM positive images that exist, with path and GT mask."""
    root = Path(root)
    pairs: List[Tuple[str, Path, np.ndarray]] = []
    rle_path = root / SIIM_RLE_NAME
    if count <= 0 or not rle_path.is_file():
        return pairs
    label_df = pd.read_csv(str(rle_path))
    image_ids, labels, _ = author_label_frame(label_df)
    files, _ = find_files(root, SIIM_DICOM_PATTERNS)
    file_map: Dict[str, List[Path]] = {}
    for path in files:
        file_map.setdefault(path.stem, []).append(path)
    id_col, encoded_col = _label_columns(label_df)
    for image_id in image_ids:
        if len(pairs) >= count:
            break
        matches = file_map.get(str(image_id), [])
        if labels[image_id] != 1 or len(matches) != 1:
            continue
        rows = label_df[label_df[id_col] == image_id]
        mask = np.zeros((1024, 1024), dtype=np.uint8)
        for encoded in rows[encoded_col].astype(str):
            if str(encoded).strip() != "-1":
                mask[_rle_decode(encoded) > 0] = 1
        pairs.append((str(image_id), matches[0], mask))
    return pairs


def _overlay_rgb(image: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[np.ndarray, bool]:
    """Grey image in [0, 1] with mask foreground in red; returns (rgb, mask_resized)."""
    image = np.asarray(image, dtype=np.float64)
    low, high = float(image.min()), float(image.max())
    span = high - low
    scaled = (image - low) / span if span > 0 else np.zeros_like(image)
    rgb = np.stack([scaled] * 3, axis=-1)
    resized = False
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != image.shape:
            from PIL import Image

            mask = np.asarray(
                Image.fromarray((mask > 0).astype(np.uint8) * 255).resize(
                    (image.shape[1], image.shape[0]), resample=Image.NEAREST
                )
            )
            resized = True
        fore = mask > 0
        rgb[fore] = 0.4 * rgb[fore] + 0.6 * np.array([1.0, 0.0, 0.0])
    return rgb, resized


def write_orientation_overlays(
    siim_root: Path, ptx498_root: Path, out_dir: Path, samples: int = 5
) -> Dict[str, Any]:
    """Side-by-side PTX-498 / SIIM overlays; the human decides, the script does not."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ptx_pairs = _ptx498_pairs(Path(ptx498_root), samples)
    siim_pairs = _siim_positive_pairs(Path(siim_root), samples)

    items: List[Dict[str, Any]] = []
    files: List[str] = []
    if ptx_pairs and siim_pairs:
        total = min(len(ptx_pairs), len(siim_pairs))
    else:
        total = max(len(ptx_pairs), len(siim_pairs))
    for index in range(total):
        figure, axes = plt.subplots(1, 2, figsize=(10.0, 5.0), squeeze=False)
        left, right = axes[0][0], axes[0][1]
        item: Dict[str, Any] = {
            "file": str(out_dir / f"overlay_{index + 1:02d}.png"),
            "ptx498_id": None,
            "ptx498_image": None,
            "ptx498_mask": None,
            "ptx_mask_resized": None,
            "siim_id": None,
            "siim_image": None,
            "siim_mask_resized": None,
            "error": None,
        }
        if index < len(ptx_pairs):
            image_path, mask_path = ptx_pairs[index]
            image = np.rot90(_nifti_array(image_path), k=1)
            mask = np.rot90(_nifti_array(mask_path), k=1)
            rgb, resized = _overlay_rgb(image, mask)
            left.imshow(rgb)
            left.set_title(
                f"PTX-498 {image_path.parent.name}/{image_path.name.split('.')[0]} "
                "(author rot90 k=1)",
                fontsize=9,
            )
            item["ptx498_id"] = f"{image_path.parent.name}/{image_path.name.split('.')[0]}"
            item["ptx498_image"] = str(image_path)
            item["ptx498_mask"] = str(mask_path)
            item["ptx_mask_resized"] = resized
        else:
            left.text(0.5, 0.5, "PTX-498 not available", ha="center", va="center")
        left.axis("off")
        if index < len(siim_pairs):
            image_id, image_path, mask = siim_pairs[index]
            item["siim_id"] = image_id
            item["siim_image"] = str(image_path)
            try:
                image = np.asarray(pydicom.dcmread(str(image_path)).pixel_array)
            except Exception as exc:
                item["error"] = f"{type(exc).__name__}: {exc}"
                right.text(
                    0.5,
                    0.5,
                    f"SIIM {image_id} unreadable\n{type(exc).__name__}",
                    ha="center",
                    va="center",
                )
                right.axis("off")
                figure.savefig(item["file"], dpi=110, bbox_inches="tight")
                plt.close(figure)
                items.append(item)
                files.append(item["file"])
                continue
            rgb, resized = _overlay_rgb(image, mask)
            right.imshow(rgb)
            right.set_title(f"SIIM {image_id} (positive GT)", fontsize=9)
            item["siim_mask_resized"] = resized
        else:
            right.text(0.5, 0.5, "SIIM not available", ha="center", va="center")
        right.axis("off")
        figure.suptitle(
            "Row 9.1 — PTX-498 vs SIIM orientation (human visual decision)", fontsize=10
        )
        figure.tight_layout()
        figure.savefig(item["file"], dpi=110, bbox_inches="tight")
        plt.close(figure)
        items.append(item)
        files.append(item["file"])

    return {
        "dir": str(out_dir),
        "n_ptx498": len(ptx_pairs),
        "n_siim": len(siim_pairs),
        "files": files,
        "items": items,
    }


def _orientation_check(overlay: Dict[str, Any]) -> Dict[str, Any]:
    summary = [
        f"overlay files: {len(overlay['files'])} "
        f"({overlay['n_ptx498']} PTX-498, {overlay['n_siim']} SIIM)",
        "the human compares the two columns and records the decision in the report",
        "no automatic orientation/mirroring decision is made",
    ]
    if not overlay["files"]:
        return _result(
            "9.1",
            ORIENTATION_TITLE,
            status_open(
                "reason: no PTX-498 image/mask pair and no SIIM positive image found"
            ),
            summary,
            overlay,
        )
    return _result(
        "9.1",
        ORIENTATION_TITLE,
        status_open("human visual decision required"),
        summary,
        overlay,
    )


# ------------------------------------ positives with an empty GT mask (K1 guard)

EMPTY_GT_TITLE = "Positive images with an empty GT mask (saliency K1 guard)"
EMPTY_GT_B_ITEM = "7.4"


def _empty_ptx498_masks(root: Path) -> Dict[str, Any]:
    """PTX-498 masks without a single foreground pixel."""
    files = sorted(path for path in Path(root).glob("Site*/*.5.mask.nii.gz") if path.is_file())
    empty: List[str] = []
    unreadable: List[Dict[str, Any]] = []
    for path in tqdm(files, desc="GT-EMPTY PTX-498", leave=False):
        try:
            data = _nifti_array(path)
        except Exception as exc:
            unreadable.append(
                {
                    "file": f"{path.parent.name}/{path.name}",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        if not bool(np.any(data > 0)):
            empty.append(f"{path.parent.name}/{path.name.split('.')[0]}")
    return {
        "root": str(root),
        "available": True,
        "n_masks": len(files),
        "n_empty": len(empty),
        "empty_ids": empty[:500],
        "empty_ids_truncated": max(0, len(empty) - 500),
        "n_unreadable": len(unreadable),
        "unreadable_files": unreadable[:10],
    }


def _empty_siim_positives(root: Path) -> Dict[str, Any]:
    """SIIM ImageIds labelled positive whose decoded RLE mask has no foreground."""
    root = Path(root)
    rle_path = root / SIIM_RLE_NAME
    if not rle_path.is_file():
        return {
            "root": str(root),
            "available": False,
            "reason": f"{SIIM_RLE_NAME} not found",
        }
    label_df = pd.read_csv(str(rle_path))
    id_col, encoded_col = _label_columns(label_df)
    image_ids, labels, _ = author_label_frame(label_df)
    encodings: Dict[Any, List[str]] = {}
    for image_id, encoded in zip(label_df[id_col], label_df[encoded_col]):
        encodings.setdefault(image_id, []).append(str(encoded))
    positives = [image_id for image_id in image_ids if labels[image_id] == 1]
    empty: List[str] = []
    malformed: List[Dict[str, Any]] = []
    for image_id in tqdm(positives, desc="GT-EMPTY SIIM", leave=False):
        has_foreground = False
        for encoded in encodings.get(image_id, []):
            if encoded.strip() == "-1":
                continue
            try:
                decoded = _rle_decode(encoded)
            except Exception as exc:
                # A mask that cannot be decoded is neither empty nor verified.
                malformed.append(
                    {
                        "image_id": str(image_id),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                has_foreground = True
                break
            if bool(np.any(decoded > 0)):
                has_foreground = True
                break
        if not has_foreground:
            empty.append(str(image_id))
    return {
        "root": str(root),
        "available": True,
        "rle_csv": str(rle_path),
        "n_positive_ids": len(positives),
        "n_empty": len(empty),
        "empty_ids": empty[:500],
        "empty_ids_truncated": max(0, len(empty) - 500),
        "n_malformed": len(malformed),
        "malformed_masks": malformed[:10],
    }


def check_empty_gt_masks(
    siim_root: Optional[Path] = None, ptx498_root: Optional[Path] = None
) -> Dict[str, Any]:
    """Count positives whose GT mask is empty (B item 7.4 / K1 saliency scoring).

    ``score_saliency`` raises ``RuntimeError`` listing the ImageId(s) of a GT-positive
    image whose reference-grid mask is empty (saliency_eval.py, PTX-04 / Section 7.4),
    so such an image cannot be scored or dropped silently. A dataset root that is
    missing is not inspected; the check never reports zero from missing data.
    """
    runners = (
        ("ptx498", ptx498_root, _empty_ptx498_masks),
        ("siim", siim_root, _empty_siim_positives),
    )
    blocks: Dict[str, Any] = {}
    for name, root, runner in runners:
        if root is not None and Path(root).is_dir():
            blocks[name] = runner(Path(root))
        else:
            blocks[name] = {
                "root": None if root is None else str(root),
                "available": False,
                "reason": "root missing",
            }

    inspected = [name for name, block in blocks.items() if block.get("available")]
    empty_total = sum(int(block.get("n_empty", 0)) for block in blocks.values())
    data: Dict[str, Any] = {
        "datasets": blocks,
        "n_empty_total": empty_total,
        "b_item": EMPTY_GT_B_ITEM,
        "scoring_effect": (
            "score_saliency raises RuntimeError when a GT-positive image has an empty "
            "reference-grid mask (saliency_eval.py, PTX-04 / Section 7.4)"
        ),
    }
    summary = [
        f"inspected datasets: {', '.join(inspected) if inspected else 'none'}",
    ]
    for name, block in blocks.items():
        if block.get("available"):
            summary.append(
                f"{name}: {block['n_empty']} empty GT mask(s) of "
                + (
                    f"{block['n_masks']} mask(s)"
                    if "n_masks" in block
                    else f"{block['n_positive_ids']} positive ImageId(s)"
                )
            )
        else:
            summary.append(f"{name}: not inspected ({block.get('reason')})")
    if blocks["ptx498"].get("available"):
        summary.append(
            f"PTX-498 example ids: {blocks['ptx498']['empty_ids'][:5] or 'none'}"
        )
    if blocks["siim"].get("available"):
        summary.append(
            f"SIIM example ids: {blocks['siim']['empty_ids'][:5] or 'none'}"
        )
    unreadable = int(blocks["ptx498"].get("n_unreadable", 0))
    malformed = int(blocks["siim"].get("n_malformed", 0))
    zero_evaluated: List[str] = []
    if blocks["ptx498"].get("available") and int(blocks["ptx498"].get("n_masks", 0)) == 0:
        zero_evaluated.append("ptx498: 0 mask file")
    if (
        blocks["siim"].get("available")
        and int(blocks["siim"].get("n_positive_ids", 0)) == 0
    ):
        zero_evaluated.append("siim: 0 positive ImageId in train-rle.csv")
    if unreadable:
        summary.append(f"unreadable PTX-498 masks: {unreadable}")
    if malformed:
        summary.append(f"malformed SIIM masks: {malformed}")
    if zero_evaluated:
        summary.append("nothing to evaluate: " + "; ".join(zero_evaluated))

    if empty_total:
        return _result(
            "GT-EMPTY", EMPTY_GT_TITLE, status_issue(EMPTY_GT_B_ITEM), summary, data
        )
    if not inspected:
        return _result(
            "GT-EMPTY", EMPTY_GT_TITLE, status_not_run("path missing"), summary, data
        )
    if len(inspected) != len(blocks):
        missing = [name for name, block in blocks.items() if not block.get("available")]
        reason = "; ".join(
            f"{name}: {blocks[name].get('reason')}" for name in missing
        )
        return _result(
            "GT-EMPTY",
            EMPTY_GT_TITLE,
            status_open(f"reason: {reason}, completeness unproven"),
            summary,
            data,
        )
    if zero_evaluated or malformed or unreadable:
        reasons: List[str] = []
        if zero_evaluated:
            reasons.append("; ".join(zero_evaluated))
        if malformed:
            reasons.append(f"{malformed} malformed SIIM mask(s)")
        if unreadable:
            reasons.append(f"{unreadable} unreadable PTX-498 mask(s)")
        summary.append(
            "a clean count of 0 empty masks cannot be claimed from this state"
        )
        return _result(
            "GT-EMPTY",
            EMPTY_GT_TITLE,
            status_open("reason: " + "; ".join(reasons)),
            summary,
            data,
        )
    evidence = (
        f"0 empty GT masks in {blocks['ptx498']['n_masks']} PTX-498 mask(s) and "
        f"{blocks['siim']['n_positive_ids']} SIIM positive ImageId(s)"
    )
    summary.append("no positive image has an empty GT mask")
    return _result(
        "GT-EMPTY", EMPTY_GT_TITLE, status_no_change(evidence), summary, data
    )


# ------------------------------------------- per-cohort audit record (P 4.7 / M 15.18)

# Protocol Section 4.7 ("Veri denetimi kaydı") and metric document Section 15.18
# ("Kayıt içeriği (kohort başına bir kayıt)") require one versioned audit record per
# cohort, written before any test prediction:
#   identity source; image/patient counts; label counts; duplicate and cross-split
#   overlap results; missing fields; the manifest hash used. M 15.18 fixes the field
#   table (identity, counts, development<->E1 overlap, image copy, pretraining
#   overlap, per-check result, provenance) and says a result is recorded only from a
#   check that was actually run: "no overlap" is never written for a check that did
#   not run. Patient identity, image copy and pretraining overlap are labelled
#   separately; without a patient identifier no patient-level check may be claimed.
# M 17 leaves the artifact file name/location open ("Örtüşme kontrolü çıktısı:
# karar verildi; burada yalnız dosya adı ve konumu kararlaştırılır"), so the file
# name below is *provisional until M 17 is fixed*.
#
# The manifest-derived counts are computed once here; every dataset-level outcome is
# taken from the existing checks above (passed in through ``source_checks``,
# ``image_copy`` and ``pretraining_overlap``) and is never re-run or re-inferred.

AUDIT_RECORD_VERSION = 1
AUDIT_RESULT_NONE = "örtüşme yok"
AUDIT_RESULT_FOUND = "örtüşme bulundu"
AUDIT_RESULT_UNVERIFIED = "doğrulanamadı"
AUDIT_RESULT_STATES: Tuple[str, ...] = (
    AUDIT_RESULT_NONE,
    AUDIT_RESULT_FOUND,
    AUDIT_RESULT_UNVERIFIED,
)
AUDIT_FILE_PREFIX = "cohort_audit"
AUDIT_FILE_NAME_NOTE = (
    "provisional until M 17 is fixed; M 15.18 keeps the record next to the "
    "reproducible files and requires a new dated record (never replacement) when "
    "the result changes"
)
# Turkish letters have no ASCII compatibility decomposition (notably dotless i).
_TURKISH_FOLD = str.maketrans(
    {"ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
     "ö": "o", "Ö": "O", "ş": "s", "Ş": "S", "ü": "u", "Ü": "U"}
)


def _audit_id(value: Any) -> str:
    """Canonical comparison form of one identifier.

    A CSV read with ``pd.read_csv`` turns an integer ID column with one missing
    value into float64, so ``12`` becomes ``12.0`` and the same patient stops
    matching the peer list. Integral numeric values are therefore rendered as
    integers; string values are kept verbatim so zero-padded IDs (``0012``) never
    collapse onto ``12``. Authoritative reads still use ``frozen``'s ``*_id``
    string dtypes (or ``dtype=str``); this only removes numeric-dtype flips.
    """
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        if float(value).is_integer():
            return str(int(value))
        return str(float(value))
    return str(value)


def _audit_result(
    n: Optional[int] = None,
    ids: Optional[Iterable[Any]] = None,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """One M 15.18 check result: none / found(n) / unverified + reason.

    ``reason`` wins and yields ``doğrulanamadı``; a check that did not run is never
    reported as "no overlap" (M 15.18 implementation rule).
    """
    if reason is not None:
        return {"status": AUDIT_RESULT_UNVERIFIED, "reason": str(reason)}
    count = 0 if n is None else int(n)
    result: Dict[str, Any] = {
        "status": AUDIT_RESULT_NONE if count == 0 else AUDIT_RESULT_FOUND,
        "n": count,
    }
    if ids is not None:
        result["ids"] = sorted({_audit_id(item) for item in ids})
    return result


def _audit_supplied(
    value: Optional[Mapping[str, Any]], label: str, source: str
) -> Dict[str, Any]:
    """Validate a result produced by an existing check; never invent one here."""
    if value is None:
        return _audit_result(
            reason=f"{label} was not supplied to this record builder ({source}); "
            "M 15.18 forbids writing 'no overlap' for a check that did not run"
        )
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping with a 'status' key")
    result = dict(value)
    status = result.get("status")
    if status not in AUDIT_RESULT_STATES:
        raise ValueError(
            f"{label} status {status!r} is not one of {AUDIT_RESULT_STATES}"
        )
    if status == AUDIT_RESULT_UNVERIFIED and not result.get("reason"):
        raise ValueError(f"{label} is unverified but carries no reason (M 15.18)")
    if status == AUDIT_RESULT_FOUND:
        try:
            int(result["n"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"{label} reports an overlap but carries no integer 'n' (M 15.18)"
            ) from None
    if status == AUDIT_RESULT_NONE and result.get("n") not in (None, 0):
        raise ValueError(
            f"{label} reports no overlap but carries n={result.get('n')!r}"
        )
    return _jsonable(result)


def _cohort_slug(name: str) -> str:
    """ASCII file-name stem for a cohort label (``E4-sınıflandırma`` -> e4-siniflandirma)."""
    text = str(name).translate(_TURKISH_FOLD)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return slug or "cohort"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a same-directory temp file and ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    )
    temp_path = Path(handle.name)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temp_path), str(path))
    except BaseException:
        if temp_path.exists():
            temp_path.unlink()
        raise


AUDIT_SPEC_VERSION = 1
AUDIT_DEFAULT_DIR = "reports/cohort_audit"
AUDIT_EVIDENCE_KEYS: Tuple[str, ...] = (
    "image_copy",
    "pretraining_overlap",
    "source_checks",
    "patient_overlap_with",
    "patient_overlap_cohort",
    "patient_overlap_complete",
)
_AUDIT_SPEC_KEYS: Tuple[str, ...] = (
    "version",
    "as_of",
    "code_commit",
    "out_dir",
    "cohorts",
)
_AUDIT_COHORT_SPEC_KEYS: Tuple[str, ...] = (
    "cohort",
    "manifest",
    "manifest_sha256",
    "image_id_column",
    "label_column",
    "patient_id_column",
    "split_column",
    "id_source",
    "evidence",
)


def _resolve_out_dir(out_dir: Any) -> Path:
    """Absolute output directory; relative paths resolve against the repo root."""
    path = Path(out_dir)
    return path if path.is_absolute() else repo_root() / path


def _resolve_input_path(value: Any, base_dir: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(base_dir) / path


def _sidecar_sha(path: Path) -> Optional[str]:
    """First token of ``<path>.sha256`` when that sidecar exists, else ``None``."""
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.is_file():
        return None
    parts = sidecar.read_text(encoding="utf-8").split()
    return parts[0] if parts else None


def verify_manifest_hash(
    path: Any, expected_sha256: Optional[str] = None, *, sidecar: bool = True
) -> Dict[str, Any]:
    """Hash the manifest *file bytes* and compare with a trusted expected digest.

    The digest is always ``sha256(file bytes)`` — never a digest of logical IDs or
    of a re-serialized frame. ``expected_sha256`` wins; otherwise (``sidecar=True``)
    the sibling ``<path>.sha256`` is used. A mismatch is reported as
    ``verified=False`` (callers that gate on it must refuse); only a missing file
    raises. When no expected digest is available the computed digest is returned with
    ``verified=False`` and a ``reason`` so the record can still bind the bytes.
    """
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest to hash does not exist: {manifest_path}")
    actual = sha256_file(manifest_path)
    expected: Optional[str] = expected_sha256
    source: Optional[str] = "argument" if expected is not None else None
    if expected is None and sidecar:
        expected = _sidecar_sha(manifest_path)
        source = "sidecar" if expected is not None else None
    result: Dict[str, Any] = {
        "path": str(manifest_path),
        "sha256": actual,
        "expected_sha256": expected,
        "source": source,
        "verified": expected is not None
        and str(expected).strip().lower() == actual.lower(),
    }
    if expected is not None and not result["verified"]:
        result["reason"] = (
            f"manifest hash mismatch for {manifest_path}: expected {expected}, "
            f"file is {actual}"
        )
    elif expected is None:
        result["reason"] = (
            "no expected manifest hash supplied and no .sha256 sidecar; the "
            "computed sha256 is recorded but not verified"
        )
    return result


def read_cohort_manifest_with_digest(path: Any) -> Tuple[pd.DataFrame, str]:
    """Parse a manifest and hash the *same* byte snapshot (no re-serialize window).

    ID columns (``id``/``*_id``) are read as strings, matching ``frozen``'s
    convention so zero-padded identifiers never collapse onto integers.
    """
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest does not exist: {manifest_path}")
    data = manifest_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    header = pd.read_csv(BytesIO(data), nrows=0)
    dtypes = {
        column: str
        for column in header.columns
        if column == "id" or column.endswith("_id")
    }
    frame = pd.read_csv(BytesIO(data), dtype=dtypes)
    return frame, digest


def read_cohort_manifest(path: Any) -> pd.DataFrame:
    """Read a cohort manifest with string ID columns (no digest returned)."""
    return read_cohort_manifest_with_digest(path)[0]


def read_patient_ids(path: Any, *, column: str = "patient_id") -> List[Any]:
    """Patient IDs from a CSV/TSV column or a one-ID-per-line text file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"patient ID source does not exist: {source}")
    if source.suffix.lower() in (".csv", ".tsv"):
        separator = "\t" if source.suffix.lower() == ".tsv" else ","
        frame = pd.read_csv(source, sep=separator)
        frame.columns = [str(name).strip() for name in frame.columns]
        if column not in frame.columns:
            raise KeyError(
                f"patient ID source {source} has no {column!r} column; "
                f"columns: {list(frame.columns)}"
            )
        return frame[column].dropna().tolist()
    return [
        line.strip()
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def find_cohort_audit_records(
    cohort: str, audit_dir: Any = AUDIT_DEFAULT_DIR
) -> List[Path]:
    """Existing provisional audit records for ``cohort``, oldest first."""
    out_dir = _resolve_out_dir(audit_dir)
    pattern = f"{AUDIT_FILE_PREFIX}_{_cohort_slug(cohort)}_*.json"
    return sorted(out_dir.glob(pattern))


def load_cohort_audit_record(path: Any) -> Dict[str, Any]:
    """Load and structurally validate one previously written audit record."""
    record_path = Path(path)
    if not record_path.is_file():
        raise FileNotFoundError(f"audit record does not exist: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or "cohort" not in record or "manifest" not in record:
        raise ValueError(
            f"audit record {record_path} is not a cohort audit record "
            "(missing 'cohort' or 'manifest')"
        )
    version = record.get("record_version")
    if version != AUDIT_RECORD_VERSION:
        raise ValueError(
            f"audit record {record_path} has record_version {version!r}; "
            f"this reader expects {AUDIT_RECORD_VERSION}"
        )
    if not isinstance(record.get("manifest"), Mapping):
        raise ValueError(
            f"audit record {record_path} has no 'manifest' mapping"
        )
    return record


def cohort_audit_record(
    cohort: str,
    manifest: pd.DataFrame,
    *,
    manifest_path: Optional[Any] = None,
    expected_manifest_sha256: Optional[str] = None,
    manifest_hash: Optional[Mapping[str, Any]] = None,
    image_id_column: str = "image_id",
    label_column: str = "label",
    patient_id_column: str = "patient_id",
    split_column: str = "fold",
    id_source: Optional[str] = None,
    patient_overlap_with: Optional[Iterable[Any]] = None,
    patient_overlap_cohort: Optional[str] = None,
    patient_overlap_complete: bool = True,
    image_copy: Optional[Mapping[str, Any]] = None,
    pretraining_overlap: Optional[Mapping[str, Any]] = None,
    source_checks: Sequence[Mapping[str, Any]] = (),
    code_commit: Optional[str] = None,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """One cohort's audit record (protocol 4.7, metric document 15.18) — pure.

    Required content follows P 4.7 ("kimlik kaynağı, görüntü/hasta sayıları, tekrar
    ve ayrımlar arası örtüşme sonuçları, eksik alanlar ve kullanılan manifest
    hash'i") and the M 15.18 table:

    * ``cohort`` — cohort label (Geliştirme, E1, E2, E3, E4-classification, E4-XAI).
    * ``identity`` — patient identifier present/absent, the field it came from and
      (when absent) that the image = patient assumption applies. Identifiers are
      compared through :func:`_audit_id`, so an integral numeric dtype read as
      float (``12.0`` from a CSV with a missing value) still matches ``"12"``;
      string IDs are never reinterpreted, so zero-padded IDs stay distinct.
      ``patient_id_complete``/``patient_id_missing_rows`` expose partial coverage:
      a patient-level check over a partial identifier is never reported as
      ``örtüşme yok`` unless a concrete shared ID was actually found.
    * ``counts`` — rows, unique images, unique patients, max images per patient,
      label counts (positive/negative/missing/other) and split counts.
    * ``checks`` — ``duplicate_image_ids`` and ``cross_split_patient_overlap`` are
      computed from the manifest; ``dev_e1_patient_overlap`` only when
      ``patient_overlap_with`` is given (M 15.18: only the development and E1
      records carry it); ``image_copy`` and ``pretraining_overlap`` are the results
      of their own existing checks, supplied by the caller. When the identifier or
      the counterpart scope is only partially known, an empty intersection is
      ``doğrulanamadı``; a non-empty intersection stays ``örtüşme bulundu``.
    * ``missing`` — absent manifest columns and rows with a missing ID/label/split.
    * ``manifest`` — path and SHA-256 of the manifest *file bytes*
      (``frozen.sha256_file``, the same hash used by every other manifest binding
      in this package), plus the expected digest and whether it was verified.
      ``manifest_hash`` (a :func:`verify_manifest_hash` result) is embedded as-is;
      otherwise ``expected_manifest_sha256`` is checked and a mismatch raises.
    * ``provenance`` — date, code commit, script.
    * ``source_checks`` — the existing ``data_checks`` records used for this cohort,
      embedded (id/status/code/data) instead of being re-run.

    Nothing is asserted for a check that was not run: absent evidence yields
    ``doğrulanamadı`` with a reason, never ``örtüşme yok``. Pixel-level image-copy
    and pretraining-overlap evidence is *not* recomputed here; it must come from the
    checks that own it.

    The record file name/location is not fixed yet (M 17); see
    :func:`write_cohort_audit_records` for the provisional choice.
    """
    if not isinstance(manifest, pd.DataFrame):
        raise TypeError("manifest must be a pandas DataFrame")
    columns = list(manifest.columns)
    if image_id_column not in columns:
        raise KeyError(
            f"audit record for {cohort!r} needs the image ID column "
            f"{image_id_column!r}; manifest has {columns}"
        )

    rows = int(len(manifest))
    image_values = manifest[image_id_column]
    image_ids = image_values.dropna().map(_audit_id)
    images = int(image_ids.nunique())
    missing_image_ids = int(image_values.isna().sum())
    image_counts = image_ids.value_counts()
    duplicate_ids = sorted(
        str(value) for value in image_counts[image_counts > 1].index
    )

    missing_patients = (
        int(manifest[patient_id_column].isna().sum())
        if patient_id_column in columns
        else 0
    )
    patient_present = patient_id_column in columns and bool(
        manifest[patient_id_column].notna().any()
    )
    patient_complete = patient_present and missing_patients == 0
    patients: Optional[int] = None
    max_images_per_patient: Optional[int] = None
    if patient_present:
        paired = manifest[[image_id_column, patient_id_column]].dropna()
        if len(paired):
            per_patient = paired.assign(
                _image=paired[image_id_column].map(_audit_id),
                _patient=paired[patient_id_column].map(_audit_id),
            ).groupby("_patient")["_image"].nunique()
            patients = int(per_patient.size)
            max_images_per_patient = int(per_patient.max())

    labels: Optional[Dict[str, int]] = None
    missing_labels = 0
    if label_column in columns:
        raw = manifest[label_column]
        missing_mask = raw.isna()
        missing_labels = int(missing_mask.sum())
        try:
            numeric = pd.to_numeric(raw, errors="coerce")
        except (TypeError, ValueError):
            numeric = pd.Series(float("nan"), index=raw.index)
        positive = int((numeric == 1).sum())
        negative = int((numeric == 0).sum())
        other = int(((~missing_mask) & ~numeric.isin([0, 1])).sum())
        labels = {
            "positive": positive,
            "negative": negative,
            "missing": missing_labels,
            "other": other,
        }

    splits: Optional[Dict[str, int]] = None
    missing_splits = 0
    if split_column in columns:
        raw_split = manifest[split_column]
        missing_splits = int(raw_split.isna().sum())
        splits = {
            _audit_id(value): int(count)
            for value, count in raw_split.value_counts(dropna=True).items()
        }
        if missing_splits:
            splits["<missing>"] = missing_splits

    missing_fields = [
        column
        for column in (patient_id_column, label_column, split_column)
        if column not in columns
    ]

    if not patient_present:
        cross_split = _audit_result(
            reason=f"patient identifier column {patient_id_column!r} is absent or "
            "empty; M 15.18: no patient-level check may be claimed"
        )
    elif splits is None:
        cross_split = _audit_result(
            reason=f"split column {split_column!r} is absent; cross-split overlap "
            "cannot be computed"
        )
    else:
        paired = manifest[[patient_id_column, split_column]].dropna()
        distinct_splits = paired.assign(
            _patient=paired[patient_id_column].map(_audit_id)
        ).groupby("_patient")[split_column].nunique()
        cross_split_ids = sorted(
            patient for patient, count in distinct_splits.items() if int(count) > 1
        )
        if cross_split_ids:
            # A concrete shared patient ID is positive evidence even when other
            # rows lack an identifier; never downgrade it to "unverified".
            cross_split = _audit_result(
                n=len(cross_split_ids), ids=cross_split_ids
            )
        elif missing_patients > 0:
            cross_split = _audit_result(
                reason=f"{missing_patients} manifest row(s) have no "
                f"{patient_id_column!r}; a clean cross-split result cannot be "
                "claimed from a partial patient identity"
            )
        elif missing_splits > 0:
            cross_split = _audit_result(
                reason=f"{missing_splits} manifest row(s) have no "
                f"{split_column!r}; a clean cross-split result cannot be claimed"
            )
        else:
            cross_split = _audit_result(n=0, ids=[])

    checks: Dict[str, Any] = {
        "duplicate_image_ids": _audit_result(
            n=len(duplicate_ids), ids=duplicate_ids
        ),
        "cross_split_patient_overlap": cross_split,
        "image_copy": _audit_supplied(
            image_copy, "image copy check", "pixel/ID-level duplicate audit"
        ),
        "pretraining_overlap": _audit_supplied(
            pretraining_overlap,
            "pretraining overlap check",
            "pretraining-source record",
        ),
    }

    if patient_overlap_with is not None:
        if not patient_present:
            checks["dev_e1_patient_overlap"] = _audit_result(
                reason=f"patient identifier column {patient_id_column!r} is absent "
                "or empty; the development<->E1 overlap cannot be checked"
            )
        else:
            own = {_audit_id(item) for item in manifest[patient_id_column].dropna()}
            other = {_audit_id(item) for item in patient_overlap_with}
            shared = sorted(own & other)
            if shared:
                overlap_result = _audit_result(n=len(shared), ids=shared)
            elif missing_patients > 0:
                overlap_result = _audit_result(
                    reason=f"{missing_patients} manifest row(s) have no "
                    f"{patient_id_column!r}; a clean development<->E1 overlap "
                    "cannot be claimed from a partial patient identity"
                )
            elif not patient_overlap_complete:
                overlap_result = _audit_result(
                    reason="the counterpart cohort's patient scope was declared "
                    "incomplete (patient_overlap_complete=False); a clean overlap "
                    "cannot be claimed"
                )
            else:
                overlap_result = _audit_result(n=0, ids=[])
            if patient_overlap_cohort is not None:
                overlap_result["cohort"] = str(patient_overlap_cohort)
            checks["dev_e1_patient_overlap"] = overlap_result

    manifest_info: Dict[str, Any] = {
        "path": str(manifest_path) if manifest_path is not None else None,
        "sha256": None,
        "hash_kind": "sha256(file bytes)",
        "expected_sha256": None,
        "hash_source": None,
        "verified": False,
        "file_name_note": AUDIT_FILE_NAME_NOTE,
    }
    if manifest_hash is not None:
        info = dict(manifest_hash)
        if info.get("path") is not None:
            manifest_info["path"] = str(info["path"])
        manifest_info["sha256"] = info.get("sha256")
        manifest_info["expected_sha256"] = info.get("expected_sha256")
        manifest_info["hash_source"] = info.get("source")
        manifest_info["verified"] = bool(info.get("verified"))
        if info.get("reason") is not None:
            manifest_info["reason"] = str(info["reason"])
    elif manifest_path is not None:
        path = Path(manifest_path)
        if not path.is_file():
            raise FileNotFoundError(f"manifest to hash does not exist: {path}")
        actual = sha256_file(path)
        manifest_info["sha256"] = actual
        if expected_manifest_sha256 is not None:
            expected = str(expected_manifest_sha256).strip().lower()
            if expected != actual.lower():
                raise ValueError(
                    f"manifest hash mismatch for {path}: expected {expected}, "
                    f"file is {actual}"
                )
            manifest_info["expected_sha256"] = expected
            manifest_info["hash_source"] = "argument"
            manifest_info["verified"] = True
        else:
            manifest_info["reason"] = (
                "no expected manifest hash supplied; the computed sha256 is "
                "recorded but not verified"
            )

    record: Dict[str, Any] = {
        "record_version": AUDIT_RECORD_VERSION,
        "cohort": str(cohort),
        "identity": {
            "patient_id_present": patient_present,
            "patient_id_complete": patient_complete,
            "patient_id_missing_rows": missing_patients,
            "source": id_source
            if id_source is not None
            else (f"manifest column {patient_id_column!r}" if patient_present else None),
            "column": patient_id_column,
            # M 15.18: without a patient identifier no patient-level check is
            # claimed, and the image = patient assumption is stated in reporting.
            "image_equals_patient_assumption": not patient_present,
        },
        "counts": {
            "rows": rows,
            "images": images,
            "patients": patients,
            "max_images_per_patient": max_images_per_patient,
            "labels": labels,
            "splits": splits,
        },
        "checks": checks,
        "missing": {
            "fields": missing_fields,
            "rows_without_image_id": missing_image_ids,
            "rows_without_patient_id": missing_patients,
            "rows_without_label": missing_labels,
            "rows_without_split": missing_splits,
        },
        "manifest": manifest_info,
        "provenance": {
            "date": as_of or date.today().isoformat(),
            "code_commit": code_commit,
            "script": "sharpness_matters/ptx/corrected/data_checks.py",
        },
        "source_checks": [
            {
                key: _jsonable(check[key])
                for key in ("id", "status", "code", "data")
                if key in check
            }
            for check in source_checks
        ],
        "result_vocabulary": list(AUDIT_RESULT_STATES),
    }
    return _jsonable(record)


def write_cohort_audit_records(
    records: Sequence[Mapping[str, Any]],
    out_dir: Any,
    *,
    as_of: Optional[str] = None,
    code_commit: Optional[str] = None,
) -> List[Path]:
    """Write one JSON audit record per cohort, atomically and with sorted keys.

    Provisional location (M 17 leaves it open): ``<out_dir>/cohort_audit_<cohort>_
    <date>.json``. ``as_of`` fills a missing/provenance date and is used in the file
    name; ``code_commit`` fills a missing commit. Records are written with sorted
    keys and a trailing newline through a same-directory temp file + ``os.replace``
    (never a partially written JSON). Per M 15.18 an existing record is never
    replaced by a different result: that needs a new date/commit entry, so a
    mismatch raises instead of overwriting.
    """
    out_path = Path(out_dir)
    written: List[Path] = []
    for record in records:
        if "cohort" not in record:
            raise KeyError("every audit record needs a 'cohort' key")
        payload = json.loads(json.dumps(_jsonable(record), ensure_ascii=False))
        provenance = payload.setdefault("provenance", {})
        record_date = as_of or provenance.get("date") or date.today().isoformat()
        provenance["date"] = record_date
        if code_commit is not None:
            provenance["code_commit"] = code_commit
        path = out_path / (
            f"{AUDIT_FILE_PREFIX}_{_cohort_slug(payload['cohort'])}_{record_date}.json"
        )
        text = (
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
        )
        if path.exists():
            existing = path.read_text(encoding="utf-8")
            if existing != text:
                raise RuntimeError(
                    f"audit record {path} already exists with a different result; "
                    "M 15.18 requires a new dated/commit record instead of replacing "
                    "the old one"
                )
            written.append(path)
            continue
        _atomic_write_text(path, text)
        written.append(path)
    return written


def _resolve_patient_overlap(
    value: Any, base_dir: Optional[Path] = None
) -> Optional[List[Any]]:
    """Normalize a patient-overlap input to a list of IDs.

    Accepts an inline sequence, a CSV/TSV/text path, or ``{"path": ..., "column":
    ...}``. A bare string/``Path`` is treated as a path (inline single IDs must be
    wrapped in a list) so a missing file cannot silently become a one-element cohort.
    Relative paths resolve against ``base_dir`` (the spec file's directory).
    """
    if value is None:
        return None
    root = Path(base_dir) if base_dir is not None else repo_root()
    if isinstance(value, Mapping):
        unknown = set(value) - {"path", "column"}
        if unknown:
            raise ValueError(f"unknown patient_overlap_with keys: {sorted(unknown)}")
        if "path" not in value:
            raise ValueError("patient_overlap_with mapping needs a 'path'")
        return read_patient_ids(
            _resolve_input_path(value["path"], root),
            column=str(value.get("column", "patient_id")),
        )
    if isinstance(value, (str, Path)):
        return read_patient_ids(_resolve_input_path(value, root))
    return list(value)


def _cohort_record_from_spec(
    entry: Mapping[str, Any],
    base_dir: Path,
    *,
    as_of: str,
    code_commit: Optional[str],
) -> Dict[str, Any]:
    """Build one audit record from a spec entry, hashing the bytes it parsed."""
    if not isinstance(entry, Mapping):
        raise TypeError("every CohortSpec must be a mapping")
    unknown = set(entry) - set(_AUDIT_COHORT_SPEC_KEYS)
    if unknown:
        raise ValueError(f"unknown cohort spec keys: {sorted(unknown)}")
    for required in ("cohort", "manifest"):
        if required not in entry:
            raise KeyError(f"cohort spec needs {required!r}")

    manifest_path = _resolve_input_path(entry["manifest"], base_dir)
    frame, digest = read_cohort_manifest_with_digest(manifest_path)
    expected = entry.get("manifest_sha256")
    source = "argument" if expected is not None else None
    if expected is None:
        expected = _sidecar_sha(manifest_path)
        source = "sidecar" if expected is not None else None
    if expected is not None and str(expected).strip().lower() != digest.lower():
        raise ValueError(
            f"manifest hash mismatch for {manifest_path}: expected {expected}, "
            f"file is {digest}"
        )
    manifest_hash: Dict[str, Any] = {
        "path": str(manifest_path),
        "sha256": digest,
        "expected_sha256": expected,
        "source": source,
        "verified": expected is not None,
    }
    if expected is None:
        manifest_hash["reason"] = (
            "no expected manifest hash supplied and no .sha256 sidecar; the "
            "computed sha256 is recorded but not verified"
        )

    evidence = entry.get("evidence") or {}
    if not isinstance(evidence, Mapping):
        raise TypeError("cohort spec 'evidence' must be a mapping")
    unknown_evidence = set(evidence) - set(AUDIT_EVIDENCE_KEYS)
    if unknown_evidence:
        raise ValueError(f"unknown evidence keys: {sorted(unknown_evidence)}")
    evidence = dict(evidence)
    for key in ("source_checks", "patient_overlap_complete"):
        if evidence.get(key) is None:
            evidence.pop(key, None)
    if "patient_overlap_with" in evidence:
        evidence["patient_overlap_with"] = _resolve_patient_overlap(
            evidence["patient_overlap_with"], base_dir
        )

    return cohort_audit_record(
        entry["cohort"],
        frame,
        manifest_path=manifest_path,
        manifest_hash=manifest_hash,
        image_id_column=str(entry.get("image_id_column", "image_id")),
        label_column=str(entry.get("label_column", "label")),
        patient_id_column=str(entry.get("patient_id_column", "patient_id")),
        split_column=str(entry.get("split_column", "fold")),
        id_source=entry.get("id_source"),
        as_of=as_of,
        code_commit=code_commit,
        **evidence,
    )


def _unverified_checks(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    unverified: List[Dict[str, Any]] = []
    for record in records:
        for name, check in (record.get("checks") or {}).items():
            if (
                isinstance(check, Mapping)
                and check.get("status") == AUDIT_RESULT_UNVERIFIED
            ):
                unverified.append(
                    {
                        "cohort": record.get("cohort"),
                        "check": name,
                        "reason": check.get("reason"),
                    }
                )
    return unverified


def run_cohort_audit(
    spec: Any,
    out_dir: Any = None,
    *,
    as_of: Optional[str] = None,
    code_commit: Optional[str] = None,
    write: bool = True,
) -> Dict[str, Any]:
    """Build (and by default write) one audit record per cohort from a spec.

    ``spec`` is a mapping or a JSON path:

    ``{"version": 1, "as_of": "...", "code_commit": "...", "out_dir": "...",
    "cohorts": [{"cohort": "E2", "manifest": "manifests/e2.csv",
    "manifest_sha256": "...", "evidence": {"image_copy": {...}, ...}}]}``

    Relative manifest paths resolve against the spec file's directory (or the repo
    root for a mapping). Every manifest is parsed and hashed from the same byte
    snapshot; a supplied/sidecar digest that disagrees raises instead of writing.
    A missing expected digest does not block: the computed file digest is recorded
    and later checked against the same bytes by :func:`verify_existing_cohort_audit`.
    Unverified overlap checks are reported but never block by default.
    """
    base_dir = repo_root()
    if isinstance(spec, (str, Path)):
        spec_path = Path(spec)
        if not spec_path.is_file():
            raise FileNotFoundError(f"cohort audit spec does not exist: {spec_path}")
        base_dir = spec_path.resolve().parent
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(spec, Mapping):
        raise TypeError("cohort audit spec must be a mapping or a JSON path")
    unknown = set(spec) - set(_AUDIT_SPEC_KEYS)
    if unknown:
        raise ValueError(f"unknown cohort audit spec keys: {sorted(unknown)}")
    version = spec.get("version", AUDIT_SPEC_VERSION)
    if version != AUDIT_SPEC_VERSION:
        raise ValueError(
            f"cohort audit spec version {version!r} is not {AUDIT_SPEC_VERSION}"
        )
    entries = spec.get("cohorts")
    if (
        not isinstance(entries, Sequence)
        or isinstance(entries, (str, bytes))
        or not entries
    ):
        raise ValueError("cohort audit spec needs a non-empty 'cohorts' list")

    record_date = as_of or spec.get("as_of") or date.today().isoformat()
    record_commit = code_commit if code_commit is not None else spec.get("code_commit")
    records = [
        _cohort_record_from_spec(
            entry, base_dir, as_of=record_date, code_commit=record_commit
        )
        for entry in entries
    ]

    labels = [record["cohort"] for record in records]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"duplicate cohort labels in spec: {duplicates}")

    blocking: List[Dict[str, Any]] = []
    for record in records:
        digest = (record.get("manifest") or {}).get("sha256")
        if not digest:
            blocking.append(
                {
                    "cohort": record.get("cohort"),
                    "kind": "manifest_hash_missing",
                    "reason": "record carries no manifest sha256",
                }
            )

    destination = _resolve_out_dir(
        out_dir if out_dir is not None else spec.get("out_dir") or AUDIT_DEFAULT_DIR
    )
    written = (
        write_cohort_audit_records(
            records, destination, as_of=record_date, code_commit=record_commit
        )
        if write
        else []
    )
    return {
        "version": AUDIT_SPEC_VERSION,
        "records": records,
        "outputs": [str(path) for path in written],
        "ready": not blocking,
        "blocking": blocking,
        "unverified": _unverified_checks(records),
    }


def preflight_cohort_audit(
    cohort: str,
    manifest_path: Any,
    *,
    out_dir: Any = AUDIT_DEFAULT_DIR,
    expected_sha256: Optional[str] = None,
    evidence: Optional[Mapping[str, Any]] = None,
    as_of: Optional[str] = None,
    code_commit: Optional[str] = None,
    image_id_column: str = "image_id",
    label_column: str = "label",
    patient_id_column: str = "patient_id",
    split_column: str = "fold",
    id_source: Optional[str] = None,
    write: bool = True,
) -> Dict[str, Any]:
    """Produce one cohort audit record before test prediction (writes by default).

    This is the producer, not the prediction gate: an auto-created record is not
    evidence that a preflight happened earlier. Prediction code must call
    :func:`verify_existing_cohort_audit` against the already written record.
    """
    entry: Dict[str, Any] = {
        "cohort": cohort,
        "manifest": str(manifest_path),
        "manifest_sha256": expected_sha256,
        "image_id_column": image_id_column,
        "label_column": label_column,
        "patient_id_column": patient_id_column,
        "split_column": split_column,
        "id_source": id_source,
    }
    if evidence is not None:
        entry["evidence"] = dict(evidence)
    payload = run_cohort_audit(
        {"version": AUDIT_SPEC_VERSION, "cohorts": [entry]},
        out_dir=out_dir,
        as_of=as_of,
        code_commit=code_commit,
        write=write,
    )
    return {
        "record": payload["records"][0],
        "outputs": payload["outputs"],
        "ready": payload["ready"],
        "blocking": payload["blocking"],
        "unverified": payload["unverified"],
    }


def verify_existing_cohort_audit(
    cohort: str,
    manifest_path: Any,
    *,
    audit_dir: Any = AUDIT_DEFAULT_DIR,
    record_path: Optional[Any] = None,
    expected_sha256: Optional[str] = None,
    require_checks: Sequence[str] = (),
) -> Dict[str, Any]:
    """Verify a pre-existing audit record against the current manifest bytes.

    Read-only: never creates or rewrites a record. Fails closed with
    ``FileNotFoundError`` when the manifest or the record is missing. ``ready`` is
    ``False`` (with ``blocking`` entries) when the record's recorded
    ``manifest.sha256`` or a supplied ``expected_sha256`` disagrees with the digest
    of the manifest file bytes. Unverified checks are reported in ``unverified`` and
    only block if explicitly named in ``require_checks`` (no protocol basis to block
    on unknowns by default). The record convention is
    ``<audit_dir>/cohort_audit_<cohort_slug>_<YYYY-MM-DD>.json``; the newest date for
    that slug is used when ``record_path`` is not given.
    """
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise FileNotFoundError(
            f"manifest for cohort {cohort!r} does not exist: {manifest}"
        )
    if record_path is not None:
        selected = _resolve_input_path(record_path, repo_root())
    else:
        candidates = find_cohort_audit_records(cohort, audit_dir)
        if not candidates:
            raise FileNotFoundError(
                f"no audit record for cohort {cohort!r} under "
                f"{_resolve_out_dir(audit_dir)}; run the preflight first"
            )
        selected = candidates[-1]
    record = load_cohort_audit_record(selected)

    blocking: List[Dict[str, Any]] = []
    if _cohort_slug(str(record.get("cohort", ""))) != _cohort_slug(cohort):
        blocking.append(
            {
                "cohort": cohort,
                "kind": "cohort_mismatch",
                "reason": f"record {selected} is for cohort "
                f"{record.get('cohort')!r}, not {cohort!r}",
            }
        )

    actual = sha256_file(manifest)
    recorded = (record.get("manifest") or {}).get("sha256")
    if recorded is None:
        blocking.append(
            {
                "cohort": cohort,
                "kind": "manifest_hash_missing",
                "reason": "the audit record carries no manifest sha256",
            }
        )
    elif str(recorded).strip().lower() != actual.lower():
        blocking.append(
            {
                "cohort": cohort,
                "kind": "manifest_hash_mismatch",
                "reason": f"record sha256 {recorded} does not match the current "
                f"manifest bytes {actual}; the record predates or postdates a "
                "manifest change",
            }
        )
    if expected_sha256 is not None:
        expected = str(expected_sha256).strip().lower()
        if expected != actual.lower():
            blocking.append(
                {
                    "cohort": cohort,
                    "kind": "expected_hash_mismatch",
                    "reason": f"expected sha256 {expected} does not match the "
                    f"current manifest bytes {actual}",
                }
            )
        if recorded is None or str(recorded).strip().lower() != expected:
            blocking.append(
                {
                    "cohort": cohort,
                    "kind": "record_hash_mismatch",
                    "reason": f"expected sha256 {expected} does not match the "
                    f"record sha256 {recorded!r}",
                }
            )

    checks = record.get("checks") or {}
    for name in require_checks:
        check = checks.get(name)
        if check is None:
            blocking.append(
                {
                    "cohort": cohort,
                    "kind": "required_check_missing",
                    "check": name,
                    "reason": f"required check {name!r} is absent from the record",
                }
            )
        elif check.get("status") == AUDIT_RESULT_UNVERIFIED:
            blocking.append(
                {
                    "cohort": cohort,
                    "kind": "required_check_unverified",
                    "check": name,
                    "reason": check.get("reason"),
                }
            )

    return {
        "record": record,
        "path": str(selected),
        "manifest_sha256": actual,
        "ready": not blocking,
        "blocking": blocking,
        "unverified": _unverified_checks([record]),
    }


# ------------------------------------------------------------------- orchestration

ROOT_NAMES: Tuple[str, ...] = ("siim", "vindr", "ptx498")


def _resolve_roots(
    siim_root: Optional[str], vindr_root: Optional[str], ptx498_root: Optional[str]
) -> Dict[str, Path]:
    """Explicit roots win; otherwise the configured ones (never a hard-coded path)."""
    return {
        "siim": Path(siim_root) if siim_root else Path(str(cfg.ptx.siim_acr.root_dir)),
        "vindr": Path(vindr_root) if vindr_root else Path(str(cfg.ptx.vindr.root_dir)),
        "ptx498": Path(ptx498_root) if ptx498_root else Path(str(cfg.ptx.ptx498.root_dir)),
    }


def _not_run(check_id: str, title: str, root: Path, detail: str = "") -> Dict[str, Any]:
    summary = [f"root not found: {root}"]
    if detail:
        summary.append(detail)
    summary.append("nothing was inspected for this check; this is not a pass")
    return _result(check_id, title, status_not_run("path missing"), summary, {"root": str(root)})


def run_checks(
    out: Any = "reports",
    siim_root: Optional[str] = None,
    vindr_root: Optional[str] = None,
    ptx498_root: Optional[str] = None,
    samples_per_group: int = 5,
    as_of: Optional[str] = None,
) -> Dict[str, Any]:
    """Run every Section 9 check and write the dated markdown + JSON report."""
    repo = repo_root()
    out_dir = Path(out) if Path(out).is_absolute() else repo / Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_date = as_of or date.today().isoformat()
    roots = _resolve_roots(siim_root, vindr_root, ptx498_root)
    present = {name: path.is_dir() for name, path in roots.items()}
    overlay_dir = out_dir / f"{REPORT_PREFIX}_{report_date}{OVERLAY_SUFFIX}"

    checks: List[Dict[str, Any]] = []

    if present["ptx498"]:
        checks.append(check_ptx498_masks(roots["ptx498"]))
    else:
        checks.append(_not_run("9.2", PTX498_MASK_TITLE, roots["ptx498"]))

    if present["siim"]:
        checks.append(
            check_photometric(roots["siim"], "SIIM-ACR", SIIM_DICOM_PATTERNS)
        )
    else:
        checks.append(
            _not_run("9.3a", PHOTOMETRIC_TITLE.format(dataset="SIIM-ACR"), roots["siim"])
        )

    if present["vindr"]:
        checks.append(
            check_photometric(roots["vindr"], "VinDr", VINDR_DICOM_PATTERNS)
        )
    else:
        checks.append(
            _not_run("9.3a", PHOTOMETRIC_TITLE.format(dataset="VinDr"), roots["vindr"])
        )

    if present["vindr"]:
        checks.append(check_vindr_bit_depth(roots["vindr"], samples_per_group))
    else:
        checks.append(_not_run("9.3b", VINDR_BITS_TITLE, roots["vindr"]))

    if present["siim"]:
        checks.append(check_siim_mapping(roots["siim"]))
    else:
        checks.append(_not_run("9.4-SIIM", SIIM_MAPPING_TITLE, roots["siim"]))

    checks.append(
        check_empty_gt_masks(
            siim_root=roots["siim"] if present["siim"] else None,
            ptx498_root=roots["ptx498"] if present["ptx498"] else None,
        )
    )

    if present["siim"] and present["ptx498"]:
        overlay = write_orientation_overlays(
            roots["siim"], roots["ptx498"], overlay_dir, samples_per_group
        )
        checks.append(_orientation_check(overlay))
    else:
        missing = [name for name in ("siim", "ptx498") if not present[name]]
        checks.append(
            _not_run(
                "9.1",
                ORIENTATION_TITLE,
                roots["siim"] if not present["siim"] else roots["ptx498"],
                f"overlays need both roots; missing: {', '.join(missing)}",
            )
        )

    counts = Counter(check["code"] for check in checks)
    payload: Dict[str, Any] = {
        "date": report_date,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repo_root": str(repo),
        "script": "sharpness_matters/ptx/corrected/data_checks.py",
        "samples_per_group": samples_per_group,
        "roots": {name: str(path) for name, path in roots.items()},
        "roots_present": present,
        "checks": checks,
        "status_counts": {code: counts.get(code, 0) for code in STATUS_CODES},
        "b_item_note": B_ITEM_CONSTANTS_NOTE,
        "environment": {
            "python": platform.python_version(),
            "pydicom": pydicom.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "nibabel": nib.__version__,
        },
        "overlay_dir": str(overlay_dir),
    }
    return write_report(payload, out_dir)


# ------------------------------------------------------------------------- report


def _md_cell(value: Any) -> str:
    text = _md_value(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _md_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "—"
        items = [_md_value(item) for item in value]
        if len(items) > 12:
            items = items[:12] + [f"… (+{len(value) - 12} more)"]
        return ", ".join(items)
    if isinstance(value, dict):
        return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True) if value else "—"
    if value is None:
        return "—"
    if value == "":
        return "—"
    return str(value)


def _md_table(rows: Sequence[Dict[str, Any]], indent: str = "") -> List[str]:
    columns: List[str] = []
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(column)
    lines = [
        f"{indent}| " + " | ".join(str(column) for column in columns) + " |",
        f"{indent}|" + "|".join("---" for _ in columns) + "|",
    ]
    shown = list(rows)[:200]
    for row in shown:
        lines.append(
            f"{indent}| "
            + " | ".join(_md_cell(row.get(column)) for column in columns)
            + " |"
        )
    if len(rows) > len(shown):
        lines.append(f"{indent}| … | {len(rows) - len(shown)} more row(s) in the JSON |")
    return lines


# Keys that are kept in the JSON only: they repeat a table already rendered in the
# markdown report (per-sample deep comparison) and would only bloat it.
JSON_ONLY_KEYS: Tuple[str, ...] = ("samples_detail",)


def _md_block(
    data: Dict[str, Any], indent: str = "", skip: Sequence[str] = ()
) -> List[str]:
    lines: List[str] = []
    for key, value in data.items():
        if str(key) in skip:
            continue
        label = str(key).replace("_", " ")
        if isinstance(value, dict):
            lines.append(f"{indent}- **{label}**")
            lines.extend(_md_block(value, indent + "  ", skip))
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            lines.append(f"{indent}- **{label}** ({len(value)} row(s))")
            lines.append("")
            lines.extend(_md_table(value, indent + "  "))
            lines.append("")
        else:
            lines.append(f"{indent}- **{label}**: {_md_value(value)}")
    return lines


def write_report(payload: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Write ``data_checks_<date>.md`` and ``data_checks_<date>.json`` under out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{REPORT_PREFIX}_{payload['date']}.md"
    json_path = out_dir / f"{REPORT_PREFIX}_{payload['date']}.json"
    payload["outputs"] = {
        "markdown": str(md_path),
        "json": str(json_path),
        "overlay_dir": payload.get("overlay_dir"),
    }

    lines: List[str] = [
        "# Pre-run data checks — SIIM-ACR / VinDr / PTX-498",
        "",
        f"- Date: {payload['date']}",
        f"- Generated (UTC): {payload['generated_at_utc']}",
        f"- Script: `{payload['script']}`",
        f"- Repo: `{payload['repo_root']}`",
        "- Read-only: no training, no model load, no write/move inside a dataset root",
        f"- Report: `{md_path}` / `{json_path}`",
        "",
        "## Roots",
        "",
        "| Dataset | Root | Present |",
        "|---|---|---|",
    ]
    for name in ROOT_NAMES:
        lines.append(
            f"| {name} | `{payload['roots'][name]}` | "
            f"{'yes' if payload['roots_present'][name] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Status summary",
            "",
            "| Check | Title | Status |",
            "|---|---|---|",
        ]
    )
    for check in payload["checks"]:
        lines.append(
            f"| {check['id']} | {_md_cell(check['title'])} | {_md_cell(check['status'])} |"
        )
    lines.extend(
        [
            "",
            "Counts: "
            + ", ".join(
                f"{code}={count}" for code, count in payload["status_counts"].items()
            ),
            "",
            "Status vocabulary: `ISSUE → B item <no>` / `NO CHANGE NEEDED (evidence: …)` / "
            "`OPEN (reason: …)` / `NOT RUN (path missing)`. An ambiguous result is OPEN.",
            "",
        ]
    )
    for check in payload["checks"]:
        lines.append(f"## {check['id']} — {check['title']}")
        lines.append("")
        lines.append(f"**Status:** {check['status']}")
        lines.append("")
        for item in check["summary"]:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("### Evidence")
        lines.append("")
        lines.extend(_md_block(check["data"], skip=JSON_ONLY_KEYS))
        hidden = [key for key in JSON_ONLY_KEYS if key in check["data"]]
        if hidden:
            lines.append("")
            lines.append(
                "- deeper per-sample detail: "
                + ", ".join(f"`{key}`" for key in hidden)
                + " in the JSON report"
            )
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(f"- {payload['b_item_note']}")
    lines.append("- 9.1 is a human decision: the PNG overlays are inputs, the status stays OPEN.")
    lines.append("- This report never asserts that a decode is correct; it records equality.")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False),
        encoding="utf-8",
    )
    return payload


# ---------------------------------------------------------------------------- CLI


@click.group(invoke_without_command=True)
@click.option(
    "--out",
    default="reports",
    show_default=True,
    help="Report directory; relative paths resolve against the repository root.",
)
@click.option(
    "--siim-root",
    default=None,
    type=click.Path(file_okay=False),
    help="SIIM-ACR root (default: cfg.ptx.siim_acr.root_dir).",
)
@click.option(
    "--vindr-root",
    default=None,
    type=click.Path(file_okay=False),
    help="VinDr root (default: cfg.ptx.vindr.root_dir).",
)
@click.option(
    "--ptx498-root",
    default=None,
    type=click.Path(file_okay=False),
    help="PTX-498 root (default: cfg.ptx.ptx498.root_dir).",
)
@click.option(
    "--samples-per-group",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
    help="Files decoded per VinDr metadata group, and overlays per dataset.",
)
@click.pass_context
def cli(
    ctx: click.Context,
    out: str,
    siim_root: Optional[str],
    vindr_root: Optional[str],
    ptx498_root: Optional[str],
    samples_per_group: int,
) -> None:
    """Run the Section 9 pre-run data checks, or a cohort-audit subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    payload = run_checks(
        out=out,
        siim_root=siim_root,
        vindr_root=vindr_root,
        ptx498_root=ptx498_root,
        samples_per_group=samples_per_group,
    )
    for check in payload["checks"]:
        click.echo(f"{check['id']}: {check['status']}")
    click.echo(f"markdown: {payload['outputs']['markdown']}")
    click.echo(f"json:     {payload['outputs']['json']}")


@cli.command("cohort-audit")
@click.option(
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Cohort audit spec JSON (version 1).",
)
@click.option(
    "--out",
    default=AUDIT_DEFAULT_DIR,
    show_default=True,
    help="Audit record directory; relative paths resolve against the repo root.",
)
@click.option("--as-of", default=None, help="Record date (YYYY-MM-DD).")
@click.option("--code-commit", default=None, help="Code commit recorded in provenance.")
@click.option("--no-write", is_flag=True, help="Build records without writing files.")
@click.option(
    "--require-ready",
    is_flag=True,
    help="Exit non-zero when the payload is not ready (e.g. a manifest hash issue).",
)
def cohort_audit_command(
    input_path: str,
    out: str,
    as_of: Optional[str],
    code_commit: Optional[str],
    no_write: bool,
    require_ready: bool,
) -> None:
    """Build one P 4.7 / M 15.18 audit record per cohort from a spec file."""
    payload = run_cohort_audit(
        input_path,
        out_dir=out,
        as_of=as_of,
        code_commit=code_commit,
        write=not no_write,
    )
    for record in payload["records"]:
        manifest = record.get("manifest") or {}
        click.echo(
            f"{record['cohort']}: manifest sha256={manifest.get('sha256')} "
            f"verified={manifest.get('verified')}"
        )
        for name, check in (record.get("checks") or {}).items():
            click.echo(f"  {name}: {check.get('status')}")
    for path in payload["outputs"]:
        click.echo(f"record: {path}")
    for item in payload["blocking"]:
        click.echo(f"BLOCKING {item.get('cohort')}: {item.get('reason')}")
    if require_ready and not payload["ready"]:
        raise click.ClickException("cohort audit is not ready; see BLOCKING lines")


@cli.command("verify-cohort-audit")
@click.option("--cohort", required=True, help="Cohort label as recorded.")
@click.option(
    "--manifest",
    "manifest_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Current cohort manifest whose bytes must match the record.",
)
@click.option(
    "--audit-dir",
    default=AUDIT_DEFAULT_DIR,
    show_default=True,
    help="Directory holding the audit records.",
)
@click.option("--record", "record_path", default=None, help="Explicit record path.")
@click.option(
    "--expected-sha256", default=None, help="Expected manifest file digest (hex)."
)
@click.option(
    "--require-check",
    "require_checks",
    multiple=True,
    help="Check name that must exist and be verified (repeatable).",
)
def verify_cohort_audit_command(
    cohort: str,
    manifest_path: str,
    audit_dir: str,
    record_path: Optional[str],
    expected_sha256: Optional[str],
    require_checks: Tuple[str, ...],
) -> None:
    """Verify a pre-existing audit record against the current manifest bytes."""
    result = verify_existing_cohort_audit(
        cohort,
        manifest_path,
        audit_dir=audit_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        require_checks=require_checks,
    )
    click.echo(f"record: {result['path']}")
    click.echo(f"manifest_sha256: {result['manifest_sha256']}")
    click.echo(f"ready: {result['ready']}")
    for item in result["unverified"]:
        click.echo(f"unverified {item.get('check')}: {item.get('reason')}")
    if not result["ready"]:
        for item in result["blocking"]:
            click.echo(f"BLOCKING {item.get('kind')}: {item.get('reason')}")
        raise click.ClickException("cohort audit verification failed")


if __name__ == "__main__":
    cli()
