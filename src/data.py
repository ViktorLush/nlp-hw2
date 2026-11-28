"""Loading, validation, parallel alignment and grouped folds.

Test valence and arousal are discarded while the file is read. They are not
stored on the row and cannot be turned into a feature later.
"""

import hashlib
import json
import math
import os
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import create_run_dir, file_sha256, package_versions, save_json

VA_LOW, VA_HIGH = 1.0, 9.0
DATASET_SPECS = [
    ("eng", "restaurant"),
    ("eng", "laptop"),
    ("jpn", "hotel"),
    ("jpn", "finance"),
    ("rus", "restaurant"),
    ("tat", "restaurant"),
    ("ukr", "restaurant"),
    ("zho", "restaurant"),
    ("zho", "laptop"),
    ("zho", "finance"),
]
DATASET_ORDER = [f"{language}_{domain}" for language, domain in DATASET_SPECS]
LANGUAGE_ORDER = ("eng", "jpn", "zho", "rus", "ukr", "tat")
PARALLEL_LANGS = ("rus", "tat", "ukr")
WHITESPACE_WORD_LANGUAGES = {"eng", "rus", "tat", "ukr"}
PINNED_DATA_COMMIT = "bdc93be1224106ae7d3eb95739c02a76ed4ae8a1"
DATA_FINGERPRINT = "5ebdb948f75e833935618617819342c2e85e78e95f8e2b398b92c87e269ed66c"
EVALUATOR_SHA256 = "75eee32e50c5ebbd0000ed810b818954abedb9899f56987227c813667e3f9dbe"
REFERENCE_COUNTS = {"train": 36432, "dev": 3267, "test": 16186}
EXPECTED_NULL_SKIPPED = 2634
EXPECTED_QUARANTINE = 3
EXPECTED_DEV_REPEATED_ASPECT_RECORDS = 114
EXPECTED_TEST_CASEFOLD_RECORDS = 6
EXPECTED_TEXT_DUPLICATE_ROWS = 33
EXPECTED_TEST_RECORDS = 9658
EXPECTED_TEST_ASPECTS = 16186


class DataContractError(RuntimeError):
    pass


def dataset_key(language, domain):
    return f"{language}_{domain}"


def read_jsonl(path):
    rows = []
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DataContractError(f"{source}:{line_number}: invalid JSON ({exc})") from exc
                if not isinstance(obj, dict):
                    raise DataContractError(f"{source}:{line_number}: each row must be an object")
                rows.append(obj)
    except UnicodeDecodeError as exc:
        raise DataContractError(f"{source} is not valid UTF-8: {exc}") from exc
    if not rows:
        raise DataContractError(f"{source} contains no JSON objects")
    return rows


def _is_subtask_dir(path):
    path = Path(path)
    return path.is_dir() and (path / "eng" / "eng_restaurant_dev_task1.jsonl").is_file()


def resolve_subtask_root(root):
    root = Path(root)
    candidates = [
        root,
        root / "track_a" / "subtask_1",
        root / "task-dataset" / "track_a" / "subtask_1",
        root / "DimABSA2026" / "task-dataset" / "track_a" / "subtask_1",
    ]
    for candidate in candidates:
        if _is_subtask_dir(candidate):
            return candidate
    searched = "\n".join(str(path) for path in candidates)
    raise DataContractError(f"Could not find Subtask 1 JSONL files under {root}. Looked at:\n{searched}")


def find_split_file(root, language, domain, split):
    folder = Path(root) / language
    if split == "train":
        candidates = [
            folder / f"{language}_{domain}_train_task1.jsonl",
            folder / f"{language}_{domain}_train_alltasks.jsonl",
        ]
    elif split in {"dev", "test"}:
        candidates = [folder / f"{language}_{domain}_{split}_task1.jsonl"]
    else:
        raise DataContractError(f"Unknown split: {split}")
    found = [path for path in candidates if path.is_file()]
    if not found:
        names = ", ".join(path.name for path in candidates)
        raise DataContractError(f"Missing {split} file for {language}/{domain}. Expected one of: {names}")
    task_specific = [path for path in found if path.name.endswith("_task1.jsonl")]
    if len(task_specific) == 1:
        return task_specific[0]
    if len(found) == 1:
        return found[0]
    names = ", ".join(path.name for path in found)
    raise DataContractError(f"Ambiguous {split} files for {language}/{domain}: {names}")


def parse_va(value, context):
    if not isinstance(value, str) or value.count("#") != 1:
        raise DataContractError(f"{context}: VA must be a string 'V#A', got {value!r}")
    left, right = value.split("#")
    try:
        valence = float(left)
        arousal = float(right)
    except ValueError as exc:
        raise DataContractError(f"{context}: cannot parse VA {value!r}") from exc
    if not math.isfinite(valence) or not math.isfinite(arousal):
        raise DataContractError(f"{context}: non-finite VA {value!r}")
    return valence, arousal


def annotation_field(record, split, source_name):
    if split == "train" and source_name.endswith("_train_alltasks.jsonl"):
        if "Quadruplet" not in record:
            raise DataContractError(f"{source_name} ID {record.get('ID')}: train_alltasks row has no Quadruplet")
        return "Quadruplet"
    if "Aspect_VA" in record:
        return "Aspect_VA"
    if "Quadruplet" in record:
        return "Quadruplet"
    raise DataContractError(f"{source_name} ID {record.get('ID')}: no Aspect_VA or Quadruplet field")


def load_split_file(path, language, domain, split):
    raw_rows = read_jsonl(path)
    records = []
    instances = []
    seen_ids = set()
    null_skipped = 0
    quarantined = []
    source_annotations = 0
    duplicate_aspect_records = 0
    conflicting_va_records = 0
    casefold_collision_records = 0
    empty_records = 0
    schema_keys = set()
    annotation_keys = set()

    for record_index, raw in enumerate(raw_rows):
        context = f"{path.name} ID {raw.get('ID', '?')}"
        schema_keys.update(raw.keys())
        if not isinstance(raw.get("ID"), str) or raw["ID"] == "":
            raise DataContractError(f"{context}: ID must be a non-empty string")
        if raw["ID"] in seen_ids:
            raise DataContractError(f"{context}: duplicate ID")
        seen_ids.add(raw["ID"])
        if not isinstance(raw.get("Text"), str) or raw["Text"] == "":
            raise DataContractError(f"{context}: Text must be a non-empty string")
        field = annotation_field(raw, split, path.name)
        annotations = raw[field]
        if not isinstance(annotations, list) or not annotations:
            raise DataContractError(f"{context}: {field} must be a non-empty list")
        source_annotations += len(annotations)
        kept_aspects = []
        values_by_aspect = defaultdict(set)
        for source_index, annotation in enumerate(annotations):
            if not isinstance(annotation, dict):
                raise DataContractError(f"{context}: {field}[{source_index}] is not an object")
            annotation_keys.update(annotation.keys())
            aspect = annotation.get("Aspect")
            if not isinstance(aspect, str) or aspect == "":
                raise DataContractError(f"{context}: aspect at position {source_index} is missing")
            valence = None
            arousal = None
            if split == "test":
                # The public test release contains gold VA. It is not stored.
                pass
            else:
                if "VA" not in annotation:
                    raise DataContractError(f"{context}: aspect {aspect!r} has no VA")
                valence, arousal = parse_va(annotation["VA"], f"{context} aspect {aspect!r}")
                if not (VA_LOW <= valence <= VA_HIGH and VA_LOW <= arousal <= VA_HIGH):
                    detail = {
                        "dataset": dataset_key(language, domain),
                        "split": split,
                        "sample_id": raw["ID"],
                        "aspect": aspect,
                        "valence": valence,
                        "arousal": arousal,
                        "source_path": str(path),
                        "reason": "outside_1_9",
                    }
                    if split != "train":
                        raise DataContractError(
                            f"{context}: VA {valence}#{arousal} is outside [1, 9] for aspect {aspect!r}"
                        )
                    quarantined.append(detail)
                    continue
            if aspect == "NULL" and split == "train":
                null_skipped += 1
                continue
            kept_aspects.append(aspect)
            if split != "test":
                values_by_aspect[aspect].add((round(valence, 6), round(arousal, 6)))
            opinion = annotation.get("Opinion") if split == "train" else None
            category = annotation.get("Category") if split == "train" else None
            dataset_name = dataset_key(language, domain)
            instances.append(
                {
                    "sample_id": raw["ID"],
                    "language": language,
                    "domain": domain,
                    "dataset": dataset_name,
                    "dataset_id": DATASET_ORDER.index(dataset_name),
                    "split": split,
                    "text": raw["Text"],
                    "aspect": aspect,
                    "valence": valence,
                    "arousal": arousal,
                    "opinion": opinion if isinstance(opinion, str) else None,
                    "category": category if isinstance(category, str) else None,
                    "record_index": record_index,
                    "aspect_index": len(kept_aspects) - 1,
                    "source_index": source_index,
                    "source_path": str(path),
                    "annotation_field": field,
                    "row_key": f"{dataset_name}|{raw['ID']}|{source_index}",
                }
            )
        if not kept_aspects:
            empty_records += 1
        if len(kept_aspects) != len(set(kept_aspects)):
            duplicate_aspect_records += 1
        if any(len(values) > 1 for values in values_by_aspect.values()):
            conflicting_va_records += 1
        if len({aspect.casefold() for aspect in kept_aspects}) != len(kept_aspects):
            casefold_collision_records += 1
        records.append(
            {
                "sample_id": raw["ID"],
                "text": raw["Text"],
                "aspects": kept_aspects,
                "record_index": record_index,
            }
        )

    accounted = len(instances) + null_skipped + len(quarantined)
    if accounted != source_annotations:
        raise DataContractError(
            f"{path}: accounted annotations {accounted} != source annotations {source_annotations}"
        )
    if split == "test":
        for instance in instances:
            if instance["valence"] is not None or instance["arousal"] is not None:
                raise DataContractError(f"{path}: test instance kept a gold label")
    if split in {"dev", "test"} and (null_skipped or quarantined or empty_records):
        raise DataContractError(
            f"{path}: dev/test coverage changed "
            f"(null={null_skipped}, quarantined={len(quarantined)}, empty={empty_records})"
        )
    return {
        "language": language,
        "domain": domain,
        "dataset": dataset_key(language, domain),
        "split": split,
        "source_path": str(path),
        "records": records,
        "instances": instances,
        "diagnostics": {
            "source_records": len(raw_rows),
            "source_annotations": source_annotations,
            "instances": len(instances),
            "null_skipped": null_skipped,
            "quarantined": quarantined,
            "empty_records": empty_records,
            "duplicate_aspect_records": duplicate_aspect_records,
            "conflicting_va_records": conflicting_va_records,
            "casefold_collision_records": casefold_collision_records,
            "schema_keys": sorted(schema_keys),
            "annotation_keys": sorted(annotation_keys),
        },
    }


def load_all_splits(subtask_root):
    bundles = {"train": {}, "dev": {}, "test": {}}
    for language, domain in DATASET_SPECS:
        key = dataset_key(language, domain)
        for split in ("train", "dev", "test"):
            path = find_split_file(subtask_root, language, domain, split)
            bundles[split][key] = load_split_file(path, language, domain, split)
    for split, group in bundles.items():
        if list(group) != DATASET_ORDER:
            raise DataContractError(f"{split} datasets {list(group)} != {DATASET_ORDER}")
    return bundles


def population_std(values):
    count = len(values)
    if count == 0:
        raise DataContractError("Cannot summarize an empty label list.")
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    return mean, math.sqrt(variance)


def normalize_text(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def cross_split_text_duplicates(bundles):
    rows = []
    for key in DATASET_ORDER:
        exact = defaultdict(list)
        normalized = defaultdict(list)
        for split in ("train", "dev", "test"):
            for record in bundles[split][key]["records"]:
                exact[record["text"]].append((split, record["sample_id"], record["text"]))
                normalized[normalize_text(record["text"])].append((split, record["sample_id"], record["text"]))
        seen = set()
        for match_type, groups in (("exact", exact), ("normalized", normalized)):
            for items in groups.values():
                for left_index, left in enumerate(items):
                    for right in items[left_index + 1 :]:
                        if left[0] == right[0]:
                            continue
                        if match_type == "normalized" and left[2] == right[2]:
                            continue
                        marker = (key, match_type, left[0], left[1], right[0], right[1])
                        if marker in seen:
                            continue
                        seen.add(marker)
                        rows.append(
                            {
                                "dataset": key,
                                "match_type": match_type,
                                "split_a": left[0],
                                "id_a": left[1],
                                "split_b": right[0],
                                "id_b": right[1],
                            }
                        )
    return rows


def validate_bundles(bundles):
    summary = []
    quarantine = []
    id_overlaps = []
    for key in DATASET_ORDER:
        ids = {}
        for split in ("train", "dev", "test"):
            bundle = bundles[split][key]
            ids[split] = {record["sample_id"] for record in bundle["records"]}
            diagnostics = bundle["diagnostics"]
            if diagnostics["source_annotations"] != (
                diagnostics["instances"] + diagnostics["null_skipped"] + len(diagnostics["quarantined"])
            ):
                raise DataContractError(f"{key} {split}: annotation accounting failed")
            if split == "test":
                for instance in bundle["instances"]:
                    if instance["valence"] is not None or instance["arousal"] is not None:
                        raise DataContractError(f"{key}: test gold leaked into an instance")
            else:
                for instance in bundle["instances"]:
                    if instance["valence"] is None or instance["arousal"] is None:
                        raise DataContractError(f"{key} {split}: labeled instance is missing VA")
                    if not (VA_LOW <= instance["valence"] <= VA_HIGH and VA_LOW <= instance["arousal"] <= VA_HIGH):
                        raise DataContractError(f"{key} {split}: kept label is outside [1, 9]")
        for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
            overlap = sorted(ids[left] & ids[right])
            if overlap:
                id_overlaps.append({"dataset": key, "splits": [left, right], "count": len(overlap)})
        if id_overlaps and id_overlaps[-1]["dataset"] == key:
            raise DataContractError(f"{key}: record IDs overlap across splits: {id_overlaps[-1]}")
        train_v = [row["valence"] for row in bundles["train"][key]["instances"]]
        train_a = [row["arousal"] for row in bundles["train"][key]["instances"]]
        dev_v = [row["valence"] for row in bundles["dev"][key]["instances"]]
        dev_a = [row["arousal"] for row in bundles["dev"][key]["instances"]]
        mean_v, std_v = population_std(train_v)
        mean_a, std_a = population_std(train_a)
        dev_mean_v, dev_std_v = population_std(dev_v)
        dev_mean_a, dev_std_a = population_std(dev_a)
        train_diag = bundles["train"][key]["diagnostics"]
        dev_diag = bundles["dev"][key]["diagnostics"]
        test_diag = bundles["test"][key]["diagnostics"]
        quarantine.extend(train_diag["quarantined"])
        summary.append(
            {
                "dataset": key,
                "language": bundles["train"][key]["language"],
                "domain": bundles["train"][key]["domain"],
                "train_sentences": train_diag["source_records"],
                "dev_sentences": dev_diag["source_records"],
                "test_sentences": test_diag["source_records"],
                "train_instances": train_diag["instances"],
                "dev_instances": dev_diag["instances"],
                "test_instances": test_diag["instances"],
                "train_mean_v": mean_v,
                "train_std_v": std_v,
                "train_mean_a": mean_a,
                "train_std_a": std_a,
                "dev_mean_v": dev_mean_v,
                "dev_std_v": dev_std_v,
                "dev_mean_a": dev_mean_a,
                "dev_std_a": dev_std_a,
                "train_null_skipped": train_diag["null_skipped"],
                "train_quarantined": len(train_diag["quarantined"]),
                "train_duplicate_aspect_records": train_diag["duplicate_aspect_records"],
                "train_conflicting_va_records": train_diag["conflicting_va_records"],
                "dev_duplicate_aspect_records": dev_diag["duplicate_aspect_records"],
                "dev_casefold_collisions": dev_diag["casefold_collision_records"],
                "test_casefold_collisions": test_diag["casefold_collision_records"],
                "train_file": Path(bundles["train"][key]["source_path"]).name,
                "dev_file": Path(bundles["dev"][key]["source_path"]).name,
                "test_file": Path(bundles["test"][key]["source_path"]).name,
                "train_schema": ",".join(train_diag["schema_keys"]),
                "dev_schema": ",".join(dev_diag["schema_keys"]),
                "test_schema": ",".join(test_diag["schema_keys"]),
            }
        )
    text_duplicates = cross_split_text_duplicates(bundles)
    totals = {
        split: sum(bundles[split][key]["diagnostics"]["instances"] for key in DATASET_ORDER)
        for split in ("train", "dev", "test")
    }
    warnings = []
    if totals != REFERENCE_COUNTS:
        warnings.append(
            f"Instance totals {totals} differ from the inspected release {REFERENCE_COUNTS}. "
            "The loader did not change the rows to force those counts."
        )
    if quarantine:
        warnings.append(f"{len(quarantine)} train annotations have VA outside [1, 9] and were quarantined.")
    null_count = sum(row["train_null_skipped"] for row in summary)
    if null_count:
        warnings.append(f"{null_count} train NULL aspects were skipped and counted.")
    if text_duplicates:
        warnings.append(f"{len(text_duplicates)} cross-split text duplicates were logged and kept.")
    dev_repeats = sum(row["dev_duplicate_aspect_records"] for row in summary)
    if dev_repeats:
        warnings.append(
            f"{dev_repeats} dev records repeat an aspect string. "
            "The official scorer keeps the last prediction for each lowercased aspect."
        )
    test_casefold = sum(row["test_casefold_collisions"] for row in summary)
    if test_casefold:
        warnings.append(
            f"{test_casefold} test records have aspects that collide after case folding. Original spelling is written."
        )
    report = {
        "datasets": 10,
        "summary": summary,
        "quarantine": quarantine,
        "text_duplicate_count": len(text_duplicates),
        "text_duplicates_preview": text_duplicates[:50],
        "id_overlaps": id_overlaps,
        "test_gold_loaded": False,
        "totals": totals,
        "warnings": warnings,
    }
    return report, text_duplicates


def _run_git(args, cwd):
    completed = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise DataContractError(f"git {' '.join(args)} failed:\n{completed.stdout}\n{completed.stderr}")
    return completed.stdout.strip()


def ensure_official_checkout(destination, commit=PINNED_DATA_COMMIT, repo_url=None):
    destination = Path(destination)
    pinned_root = destination / "task-dataset" / "track_a" / "subtask_1"
    if (destination / ".git").is_dir() and _is_subtask_dir(pinned_root):
        found = _run_git(["rev-parse", "HEAD"], destination)
        if found != commit:
            raise DataContractError(
                f"Existing data checkout is {found}, while this experiment is pinned to {commit}. "
                "A different dataset revision will not be selected automatically."
            )
        return destination, found
    if destination.exists():
        raise DataContractError(f"Incomplete checkout {destination}; choose a fresh cache path or inspect it manually.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True)
    _run_git(["init"], destination)
    _run_git(["remote", "add", "origin", repo_url], destination)
    _run_git(["sparse-checkout", "init", "--cone"], destination)
    _run_git(["sparse-checkout", "set", "task-dataset/track_a/subtask_1", "evaluation_script"], destination)
    try:
        _run_git(["fetch", "--depth", "1", "origin", commit], destination)
        _run_git(["checkout", "--detach", "FETCH_HEAD"], destination)
    except DataContractError as exc:
        raise DataContractError(
            f"Could not fetch pinned data commit {commit}. This experiment does not fall back to another revision."
        ) from exc
    found = _run_git(["rev-parse", "HEAD"], destination)
    if found != commit:
        raise DataContractError(f"Checkout resolved to {found}, not pinned commit {commit}.")
    if not _is_subtask_dir(pinned_root):
        raise DataContractError(f"Checkout at {destination} does not contain Subtask 1.")
    return destination, found


def find_kaggle_subtask_root():
    input_root = Path("/kaggle/input")
    if not input_root.is_dir():
        return None
    for candidate in input_root.rglob("eng_restaurant_dev_task1.jsonl"):
        root = candidate.parent.parent
        if _is_subtask_dir(root):
            return root
    return None


def dataset_fingerprint(subtask_root):
    lines = []
    root = Path(subtask_root)
    for path in sorted(root.rglob("*.jsonl")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{path.relative_to(root).as_posix()} {digest}")
    if len(lines) != 30:
        raise DataContractError(f"{root} has {len(lines)} JSONL files; the pinned release has 30.")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def git_commit_or_blank(path):
    current = Path(path)
    for _ in range(8):
        if (current / ".git").exists():
            try:
                return _run_git(["rev-parse", "HEAD"], current)
            except (DataContractError, OSError):
                return ""
        if current.parent == current:
            break
        current = current.parent
    return ""


def assert_dataset_revision(subtask_root, commit):
    if commit:
        if commit != PINNED_DATA_COMMIT:
            raise DataContractError(f"Data revision {commit} does not match pinned commit {PINNED_DATA_COMMIT}.")
        return {"commit": commit, "fingerprint": dataset_fingerprint(subtask_root)}
    fingerprint = dataset_fingerprint(subtask_root)
    if fingerprint != DATA_FINGERPRINT:
        raise DataContractError(
            f"DATA_ROOT has no git commit and its JSONL fingerprint is {fingerprint}. "
            f"The pinned release {PINNED_DATA_COMMIT} has fingerprint {DATA_FINGERPRINT}."
        )
    return {"commit": "", "fingerprint": fingerprint}


def require_pinned_evaluator(path):
    digest = file_sha256(path)
    if digest != EVALUATOR_SHA256:
        raise DataContractError(
            f"Evaluator {path} has sha256 {digest}, not the pinned evaluator {EVALUATOR_SHA256}."
        )
    return Path(path)


def ensure_evaluator(subtask_root, repo_dir, download_dir):
    candidates = []
    if repo_dir is not None:
        candidates.append(Path(repo_dir) / "evaluation_script" / "metrics_subtask_1_2_3.py")
    for parent in list(Path(subtask_root).resolve().parents)[:6]:
        candidates.append(parent / "evaluation_script" / "metrics_subtask_1_2_3.py")
    for candidate in candidates:
        if candidate.is_file():
            return require_pinned_evaluator(candidate)
    destination = Path(download_dir) / "official_evaluator" / "metrics_subtask_1_2_3.py"
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://raw.githubusercontent.com/DimABSA/DimABSA2026/"
        f"{PINNED_DATA_COMMIT}/evaluation_script/metrics_subtask_1_2_3.py"
    )
    try:
        subprocess.check_call(["curl", "-fsSL", "-o", str(destination), url])
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DataContractError(
            "The official evaluator is not on disk and could not be downloaded from the pinned commit."
        ) from exc
    return require_pinned_evaluator(destination)


def assert_known_release(report, text_duplicates):
    if report["totals"] != REFERENCE_COUNTS:
        raise DataContractError(f"Instance totals {report['totals']} differ from the pinned release {REFERENCE_COUNTS}.")
    nulls = sum(row["train_null_skipped"] for row in report["summary"])
    if nulls != EXPECTED_NULL_SKIPPED:
        raise DataContractError(f"NULL aspects skipped: {nulls}, expected {EXPECTED_NULL_SKIPPED}.")
    if len(report["quarantine"]) != EXPECTED_QUARANTINE:
        raise DataContractError(f"Quarantined labels: {len(report['quarantine'])}, expected {EXPECTED_QUARANTINE}.")
    dev_repeats = sum(row["dev_duplicate_aspect_records"] for row in report["summary"])
    if dev_repeats != EXPECTED_DEV_REPEATED_ASPECT_RECORDS:
        raise DataContractError(
            f"Dev repeated-aspect records: {dev_repeats}, expected {EXPECTED_DEV_REPEATED_ASPECT_RECORDS}."
        )
    test_casefold = sum(row["test_casefold_collisions"] for row in report["summary"])
    if test_casefold != EXPECTED_TEST_CASEFOLD_RECORDS:
        raise DataContractError(
            f"Test case-fold collisions: {test_casefold}, expected {EXPECTED_TEST_CASEFOLD_RECORDS}."
        )
    if len(text_duplicates) != EXPECTED_TEXT_DUPLICATE_ROWS:
        raise DataContractError(
            f"Cross-split text-duplicate rows: {len(text_duplicates)}, expected {EXPECTED_TEXT_DUPLICATE_ROWS}."
        )
    if report["test_gold_loaded"]:
        raise DataContractError("Test gold was loaded into a modeling object.")


def concat_instances(bundles, split):
    rows = []
    for key in DATASET_ORDER:
        rows.extend(bundles[split][key]["instances"])
    return rows


def _instances_by_id(bundle):
    grouped = defaultdict(list)
    for row in bundle["instances"]:
        grouped[row["sample_id"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: (row["source_index"], row["aspect_index"]))
    return grouped


def _sequence_signature(rows, split):
    indices = tuple(row["source_index"] for row in rows)
    aspects = tuple(row["aspect"] for row in rows)
    if split == "test":
        return indices, aspects, None, None
    labels = tuple((round(row["valence"], 6), round(row["arousal"], 6)) for row in rows)
    categories = tuple(row.get("category") for row in rows) if split == "train" else None
    return indices, aspects, labels, categories


def parallel_alignment_report(bundles):
    """Align RU/TT/UK by record ID and source index. Test VA is not read."""
    report = {
        "method": (
            "Match rus_restaurant, tat_restaurant and ukr_restaurant on the original record ID. "
            "A group is aligned only when all three languages have the same source-index sequence. "
            "Training groups also need the same category sequence and the same VA sequence. "
            "Development groups need the same VA sequence. Test groups are index-aligned without reading VA. "
            "Equal VA by itself is not enough, and row order is not used as a match."
        ),
        "splits": {},
    }
    for split in ("train", "dev", "test"):
        grouped = {lang: _instances_by_id(bundles[split][f"{lang}_restaurant"]) for lang in PARALLEL_LANGS}
        record_ids = {
            lang: {record["sample_id"] for record in bundles[split][f"{lang}_restaurant"]["records"]}
            for lang in PARALLEL_LANGS
        }
        common_records = set.intersection(*record_ids.values())
        common_instances = set.intersection(*(set(grouped[lang]) for lang in PARALLEL_LANGS))
        aligned_records = 0
        aligned_aspects = 0
        repeated_records = 0
        skipped = Counter()
        for sample_id in sorted(common_instances):
            signatures = {lang: _sequence_signature(grouped[lang][sample_id], split) for lang in PARALLEL_LANGS}
            indices = {lang: signatures[lang][0] for lang in PARALLEL_LANGS}
            if len(set(indices.values())) != 1:
                skipped["source_index_mismatch"] += 1
                continue
            if split != "test":
                labels = {lang: signatures[lang][2] for lang in PARALLEL_LANGS}
                if len(set(labels.values())) != 1:
                    skipped["va_sequence_mismatch"] += 1
                    continue
            if split == "train":
                categories = {lang: signatures[lang][3] for lang in PARALLEL_LANGS}
                if len(set(categories.values())) != 1:
                    skipped["category_sequence_mismatch"] += 1
                    continue
            aspects = {lang: signatures[lang][1] for lang in PARALLEL_LANGS}
            if any(len(values) != len(set(values)) for values in aspects.values()):
                repeated_records += 1
            aligned_records += 1
            aligned_aspects += len(indices["rus"])
        report["splits"][split] = {
            "records_per_language": {lang: len(record_ids[lang]) for lang in PARALLEL_LANGS},
            "common_record_ids": len(common_records),
            "records_missing_from_a_language": {
                lang: len(record_ids[lang] - common_records) for lang in PARALLEL_LANGS
            },
            "common_instance_ids": len(common_instances),
            "aligned_records": aligned_records,
            "aligned_aspects": aligned_aspects,
            "skipped": int(sum(skipped.values())),
            "skip_reasons": dict(skipped),
            "repeated_aspect_records_included": repeated_records,
            "records_with_no_kept_aspects": {
                lang: len(record_ids[lang] - set(grouped[lang])) for lang in PARALLEL_LANGS
            },
        }
    train = report["splits"]["train"]
    train_grouped = {lang: _instances_by_id(bundles["train"][f"{lang}_restaurant"]) for lang in PARALLEL_LANGS}
    train_record_ids = {
        lang: {record["sample_id"] for record in bundles["train"][f"{lang}_restaurant"]["records"]}
        for lang in PARALLEL_LANGS
    }
    empty_ids = {lang: train_record_ids[lang] - set(train_grouped[lang]) for lang in PARALLEL_LANGS}
    empty_sets_match = len({frozenset(values) for values in empty_ids.values()}) == 1
    verified = (
        train["common_record_ids"] > 0
        and train["aligned_records"] == train["common_instance_ids"]
        and train["skipped"] == 0
        and empty_sets_match
        and all(value == 0 for value in train["records_missing_from_a_language"].values())
    )
    report["verified_for_consistency"] = verified
    if verified:
        report["verification_note"] = (
            "Every shared training ID has the same source-index, category and VA sequence "
            "after NULL skipping and quarantine."
        )
    else:
        report["verification_note"] = "Train alignment is not verified. The consistency penalty stays disabled."
    return report


def build_consistency_groups(bundles, train_rows):
    """Return aligned (rus, ukr, tat) positions into `train_rows`. Empty when unverified."""
    report = parallel_alignment_report(bundles)
    if not report["verified_for_consistency"]:
        return [], report
    index_of = {}
    for index, row in enumerate(train_rows):
        if row["dataset"] in {f"{lang}_restaurant" for lang in PARALLEL_LANGS}:
            index_of[(row["dataset"], row["sample_id"], row["source_index"])] = index
    grouped = {lang: _instances_by_id(bundles["train"][f"{lang}_restaurant"]) for lang in PARALLEL_LANGS}
    common = set.intersection(*(set(grouped[lang]) for lang in PARALLEL_LANGS))
    groups = []
    for sample_id in sorted(common):
        for row in grouped["rus"][sample_id]:
            try:
                groups.append(
                    (
                        index_of[("rus_restaurant", sample_id, row["source_index"])],
                        index_of[("ukr_restaurant", sample_id, row["source_index"])],
                        index_of[("tat_restaurant", sample_id, row["source_index"])],
                    )
                )
            except KeyError as exc:
                raise DataContractError(f"Aligned ID {sample_id} is missing from the training row index.") from exc
    if len(groups) != report["splits"]["train"]["aligned_aspects"]:
        raise DataContractError(
            f"Consistency groups {len(groups)} != aligned aspects {report['splits']['train']['aligned_aspects']}."
        )
    return groups, report


def remap_triplets(triplets, parent_rows, child_rows):
    position = {row["row_key"]: index for index, row in enumerate(child_rows)}
    mapped, missing = [], 0
    for rus, ukr, tat in triplets:
        keys = [parent_rows[index]["row_key"] for index in (rus, ukr, tat)]
        if all(key in position for key in keys):
            mapped.append(tuple(position[key] for key in keys))
        else:
            missing += 1
    return mapped, missing


def dataset_counts(rows):
    return Counter(row["dataset"] for row in rows)


def row_sampling_weights(rows, alpha):
    counts = dataset_counts(rows)
    weights = [float(counts[row["dataset"]]) ** (float(alpha) - 1.0) for row in rows]
    return weights, counts


def connected_groups(rows):
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen = {}
    for index, row in enumerate(rows):
        keys = [("record", row["dataset"], row["sample_id"])]
        text = normalize_text(row["text"])
        if text:
            keys.append(("text", text))
        if row["language"] in PARALLEL_LANGS and row["domain"] == "restaurant":
            keys.append(("parallel", row["sample_id"]))
        for key in keys:
            if key in seen:
                parent[root(index)] = root(seen[key])
            else:
                seen[key] = index
    return np.array([root(index) for index in range(len(rows))])


def grouped_folds(rows, n_splits=5, seed=42):
    """One fold id per row. A connected group never crosses a fold, and every fold contains all datasets."""
    groups = connected_groups(rows)
    strata = np.array([row["dataset"] for row in rows])
    folds = np.full(len(rows), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_index, valid_index) in enumerate(splitter.split(np.zeros(len(rows)), strata, groups)):
        if set(groups[train_index]) & set(groups[valid_index]):
            raise RuntimeError(f"Fold {fold} shares a connected group with its training rows.")
        if set(strata[valid_index]) != set(strata) or set(strata[train_index]) != set(strata):
            raise ValueError(f"Fold {fold} does not contain every dataset. Inspect the grouping before training.")
        if not (folds[valid_index] == -1).all():
            raise RuntimeError(f"Fold {fold} overwrites a row that already has a fold.")
        folds[valid_index] = fold
    if not (folds >= 0).all():
        raise RuntimeError("Grouped folds left a row without a fold.")
    return pd.DataFrame(
        {
            "row_key": [row["row_key"] for row in rows],
            "group": groups,
            "fold": folds,
            "dataset": strata,
        }
    )


def balanced_sampler(rows, alpha=0.5, seed=42, epoch=0):
    weights, _counts = row_sampling_weights(rows, alpha)
    generator = torch.Generator().manual_seed(int(seed) + int(epoch))
    return torch.utils.data.WeightedRandomSampler(
        weights, len(rows), replacement=True, generator=generator
    )


def ids_from_rows(rows):
    dataset_id = np.array([int(row["dataset_id"]) for row in rows], dtype=np.int64)
    language_id = np.array([LANGUAGE_ORDER.index(row["language"]) for row in rows], dtype=np.int64)
    return dataset_id, language_id


def gold_from_rows(rows):
    if any(row["valence"] is None or row["arousal"] is None for row in rows):
        raise DataContractError("A supervised row is missing valence or arousal.")
    return np.array([[float(row["valence"]), float(row["arousal"])] for row in rows], dtype=np.float32)


def leading_record_indexes(rows, max_records):
    """First `max_records` source records of every dataset, including all of their aspects."""
    chosen = defaultdict(set)
    indexes = []
    for index, row in enumerate(rows):
        seen = chosen[row["dataset"]]
        if row["sample_id"] not in seen:
            if max_records and len(seen) >= max_records:
                continue
            seen.add(row["sample_id"])
        indexes.append(index)
    return indexes


def slice_rows(rows, per_dataset):
    if not per_dataset:
        return list(rows)
    return [rows[index] for index in leading_record_indexes(rows, int(per_dataset))]


def surface_frame(rows, encodings=None):
    """Input-only features for residual correction. Gold labels are not read."""
    per_record = Counter((row["split"], row["dataset"], row["sample_id"]) for row in rows)
    aspect_counts = Counter(
        (row["split"], row["dataset"], row["sample_id"], row["aspect"].casefold()) for row in rows
    )
    table = []
    for index, row in enumerate(rows):
        text = row["text"]
        aspect = row["aspect"]
        words = text.split()
        encoding = None if encodings is None else encodings[index]
        token_count = None if encoding is None else len(encoding["input_ids"])
        aspect_tokens = None if encoding is None else int(sum(encoding["aspect_mask"]))
        sentence_tokens = None if encoding is None else int(sum(encoding["sentence_mask"]))
        word_len = len(words) if row["language"] in WHITESPACE_WORD_LANGUAGES else None
        fragmentation = None
        if word_len and sentence_tokens is not None:
            fragmentation = float(sentence_tokens) / float(word_len)
        table.append(
            {
                "row_key": row["row_key"],
                "char_len": len(text) + len(aspect),
                "word_len": word_len,
                "token_count": token_count,
                "aspect_token_count": aspect_tokens,
                "sentence_token_count": sentence_tokens,
                "fragmentation": fragmentation,
                "aspect_occurrences": text.casefold().count(aspect.casefold()) if aspect else 0,
                "punctuation": sum(character in ".,;:!?-—\"'()[]" for character in text),
                "aspects_in_record": int(per_record[(row["split"], row["dataset"], row["sample_id"])]),
                "repeated_aspect": int(
                    aspect_counts[(row["split"], row["dataset"], row["sample_id"], aspect.casefold())] > 1
                ),
                "truncated": int(bool(encoding and encoding.get("truncated"))),
            }
        )
    return pd.DataFrame(table)


def assert_config_pins(config):
    pins = config["pins"]
    checks = {
        "data_commit": PINNED_DATA_COMMIT,
        "data_fingerprint": DATA_FINGERPRINT,
        "evaluator_sha256": EVALUATOR_SHA256,
    }
    for key, expected in checks.items():
        if pins[key] != expected:
            raise DataContractError(f"configs/default.yaml {key}={pins[key]} does not match the pinned code constant.")
    contract = config["data_contract"]
    if {key: int(value) for key, value in contract["reference_counts"].items()} != REFERENCE_COUNTS:
        raise DataContractError("The configured release counts do not match the loader.")
    if int(contract["test_records"]) != EXPECTED_TEST_RECORDS or int(contract["test_aspects"]) != EXPECTED_TEST_ASPECTS:
        raise DataContractError("The configured test coverage does not match the loader.")


def resolve_data_root(config):
    if os.getenv("DIMASR_DATA_ROOT"):
        return resolve_subtask_root(os.environ["DIMASR_DATA_ROOT"]), Path(os.environ["DIMASR_DATA_ROOT"])
    if _is_subtask_dir(config["official_repo"]) or (config["official_repo"] / "task-dataset").is_dir():
        return resolve_subtask_root(config["official_repo"]), config["official_repo"]
    linked = config["project_root"] / "DimABSA2026"
    if linked.exists():
        return resolve_subtask_root(linked), linked
    kaggle = find_kaggle_subtask_root()
    if kaggle is not None:
        return kaggle, None
    destination = Path(config["work_root"]) / ("data_" + PINNED_DATA_COMMIT[:12])
    repo, _commit = ensure_official_checkout(
        destination, commit=PINNED_DATA_COMMIT, repo_url=config["pins"]["data_repo_url"]
    )
    return resolve_subtask_root(repo), repo


def write_synthetic_dataset(root):
    """A tiny ten-dataset corpus that goes through the same loader as the release.

    RU/UK/TT share record IDs, categories and valence/arousal. Test files contain
    a VA field on purpose; the loader must drop it. The two languages do not share
    test VA, so an alignment that peeks at test labels fails.
    """
    root = Path(root)
    valence = {"t0": (6.0, 6.5), "t1": (5.0, 7.0), "t2": (4.5, 5.5), "t3": (7.0, 6.0), "d0": (5.5, 6.0), "d1": (6.5, 5.0)}
    second = {"t3": (4.0, 5.0), "d1": (3.5, 4.5)}
    category = {"t0": "FOOD#QUALITY", "t1": "SERVICE#GENERAL", "t2": "AMBIENCE#GENERAL", "t3": "FOOD#QUALITY"}
    for language, domain in DATASET_SPECS:
        folder = root / language
        folder.mkdir(parents=True, exist_ok=True)
        for split, sample_ids in (("train", ("t0", "t1", "t2", "t3")), ("dev", ("d0", "d1")), ("test", ("e0", "e1"))):
            records = []
            for sample_id in sample_ids:
                aspects = []
                pairs = [(0, sample_id)]
                if sample_id in second:
                    pairs.append((1, sample_id))
                for position, key in pairs:
                    if split == "test":
                        # Different gold per language. The loader must ignore both.
                        shift = 0 if language == "rus" else 2
                        label = (1.0 + shift, 9.0 - shift)
                    else:
                        label = valence[key] if position == 0 else second[key]
                    aspect = "service" if position else "food"
                    item = {"Aspect": f"{aspect}-{language}", "VA": f"{label[0]:.2f}#{label[1]:.2f}"}
                    if split == "train":
                        item["Category"] = category[key] if position == 0 else "SERVICE#GENERAL"
                        item["Opinion"] = "noted"
                    aspects.append(item)
                records.append(
                    {
                        "ID": sample_id,
                        "Text": f"{language} {domain} {split} {sample_id} unique sentence " + " ".join(item["Aspect"] for item in aspects),
                        "Aspect_VA": aspects,
                    }
                )
            path = folder / f"{language}_{domain}_{split}_task1.jsonl"
            path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    return root


def prepare_data(config):
    """Validate the corpus, build folds and write the run directory. No model is loaded."""
    assert_config_pins(config)
    config = create_run_dir(config)
    run_dir = config["run_dir"]
    synthetic = config["mode"] == "synthetic"
    repo_dir = None
    if synthetic:
        subtask_root = write_synthetic_dataset(run_dir / "synthetic_data")
        bundles = load_all_splits(subtask_root)
        report, duplicates = validate_bundles(bundles)
        report["synthetic"] = True
        provenance = {"commit": "synthetic", "fingerprint": "synthetic"}
        evaluator = None
    else:
        subtask_root, repo_dir = resolve_data_root(config)
        provenance = assert_dataset_revision(subtask_root, git_commit_or_blank(subtask_root))
        if provenance["fingerprint"] != DATA_FINGERPRINT:
            raise DataContractError(
                f"JSONL fingerprint {provenance['fingerprint']} does not match the pinned release."
            )
        evaluator = ensure_evaluator(subtask_root, repo_dir, run_dir)
        bundles = load_all_splits(subtask_root)
        report, duplicates = validate_bundles(bundles)
        assert_known_release(report, duplicates)
        report["synthetic"] = False
    rows = {split: concat_instances(bundles, split) for split in ("train", "dev", "test")}
    for split, group in rows.items():
        keys = [row["row_key"] for row in group]
        if len(keys) != len(set(keys)):
            raise DataContractError(f"{split} row keys are not unique.")
    if any(row["valence"] is not None or row["arousal"] is not None for row in rows["test"]):
        raise DataContractError("Test gold was loaded into a modeling object.")
    for row in rows["test"]:
        row["opinion"] = None
        row["category"] = None
    alignment = parallel_alignment_report(bundles)
    triplets, _alignment = build_consistency_groups(bundles, rows["train"])
    active = {}
    per_dataset = None if synthetic else (config["records_per_dataset"] or {})
    for split in ("train", "dev", "test"):
        limit = None if not per_dataset else per_dataset.get(split)
        active[split] = slice_rows(rows[split], limit) if limit else list(rows[split])
    mapped_triplets, missing_triplets = remap_triplets(triplets, rows["train"], active["train"])
    if not alignment["verified_for_consistency"]:
        mapped_triplets = []
    folds = grouped_folds(active["train"], n_splits=int(config["oof_folds"]), seed=int(config["oof_seed"]))
    save_json(run_dir / "config.json", config)
    save_json(
        run_dir / "environment.json",
        package_versions(
            ("torch", "transformers", "huggingface-hub", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "catboost")
        ),
    )
    pd.DataFrame(report["summary"]).to_csv(run_dir / "dataset_statistics.csv", index=False)
    pd.DataFrame(duplicates).to_csv(run_dir / "split_text_duplicates.csv", index=False)
    save_json(run_dir / "data_validation.json", report)
    save_json(run_dir / "parallel_alignment_report.json", alignment)
    folds.to_csv(run_dir / "train_folds.csv", index=False)
    print(
        f"{config['mode']} data: train {len(active['train'])}, dev {len(active['dev'])}, "
        f"test {len(active['test'])}, aligned triplets {len(mapped_triplets)}"
    )
    return {
        "config": config,
        "run_dir": run_dir,
        "bundles": bundles,
        "rows": rows,
        "active_rows": active,
        "triplets": mapped_triplets,
        "triplet_rows_missing": missing_triplets,
        "alignment": alignment,
        "folds": folds,
        "report": report,
        "evaluator_path": evaluator,
        "subtask_root": subtask_root,
        "provenance": provenance,
        "synthetic": synthetic,
    }
