"""Official submission files. A non-full run cannot write the competition ZIP."""

import json
import re
import zipfile
from pathlib import Path

import numpy as np

from src.data import DATASET_ORDER, EXPECTED_TEST_ASPECTS, EXPECTED_TEST_RECORDS, VA_HIGH, VA_LOW, parse_va, read_jsonl
from src.evaluation import format_va


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def predictions_to_records(bundle, predictions):
    predictions = np.asarray(predictions, dtype=float)
    if len(predictions) != len(bundle["instances"]):
        raise RuntimeError(
            f"{bundle['dataset']}: {len(predictions)} predictions for {len(bundle['instances'])} instances"
        )
    grouped = [[] for _ in bundle["records"]]
    clipped = 0
    for instance, prediction in zip(bundle["instances"], predictions):
        text, was_clipped = format_va(prediction[0], prediction[1])
        clipped += int(was_clipped)
        grouped[instance["record_index"]].append((instance["aspect_index"], instance["aspect"], text))
    output = []
    for record, items in zip(bundle["records"], grouped):
        if not items:
            raise RuntimeError(f"{bundle['dataset']} record {record['sample_id']} has no prediction")
        items.sort(key=lambda item: item[0])
        produced = [item[1] for item in items]
        if produced != record["aspects"]:
            raise RuntimeError(
                f"{bundle['dataset']} record {record['sample_id']}: aspects {produced} != {record['aspects']}"
            )
        output.append({"ID": record["sample_id"], "Aspect_VA": [{"Aspect": aspect, "VA": text} for _, aspect, text in items]})
    if [record["ID"] for record in output] != [record["sample_id"] for record in bundle["records"]]:
        raise RuntimeError(f"{bundle['dataset']}: prediction record order does not match the source")
    return output, clipped


def write_bundle_predictions(bundle, predictions, path):
    records, clipped = predictions_to_records(bundle, predictions)
    write_jsonl(path, records)
    return {"records": len(records), "aspects": len(bundle["instances"]), "clipped_values": clipped}


def validate_export_directory(bundles, prediction_dir, split):
    checked = []
    for key in DATASET_ORDER:
        bundle = bundles[split][key]
        path = Path(prediction_dir) / f"pred_{key}.jsonl"
        if not path.is_file():
            raise RuntimeError(f"Missing prediction file {path}")
        predictions = read_jsonl(path)
        if [row["ID"] for row in predictions] != [record["sample_id"] for record in bundle["records"]]:
            raise RuntimeError(f"{key}: exported IDs do not match the source file")
        if len({row["ID"] for row in predictions}) != len(predictions):
            raise RuntimeError(f"{key}: exported file contains a duplicate ID")
        aspects = 0
        for source_record, prediction in zip(bundle["records"], predictions):
            items = prediction.get("Aspect_VA")
            if not isinstance(items, list):
                raise RuntimeError(f"{key} {prediction.get('ID')}: Aspect_VA is missing")
            produced = [item.get("Aspect") for item in items]
            if produced != source_record["aspects"]:
                raise RuntimeError(f"{key} {source_record['sample_id']}: aspect coverage does not match")
            if set(prediction.keys()) != {"ID", "Aspect_VA"}:
                raise RuntimeError(f"{key} {prediction['ID']}: prediction contains extra fields")
            for item in items:
                if set(item.keys()) != {"Aspect", "VA"}:
                    raise RuntimeError(f"{key} {prediction['ID']}: aspect object has extra fields")
                valence, arousal = parse_va(item["VA"], prediction["ID"])
                if not (VA_LOW <= valence <= VA_HIGH and VA_LOW <= arousal <= VA_HIGH):
                    raise RuntimeError("Export VA is outside [1, 9].")
                if not re.fullmatch(r"[1-9]\.[0-9]{2}#[1-9]\.[0-9]{2}", item["VA"]):
                    raise RuntimeError(f"{key} {prediction['ID']}: VA {item['VA']} is not two-decimal text in range")
                aspects += 1
        checked.append({"dataset": key, "records": len(predictions), "aspects": aspects, "file": path.name})
    return checked


def write_submission_zip(prediction_dir, checked, zip_path):
    zip_path = Path(zip_path)
    temporary = zip_path.with_suffix(zip_path.suffix + ".tmp")
    expected = [f"subtask_1/{item['file']}" for item in checked]
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item, arcname in zip(checked, expected):
            archive.write(Path(prediction_dir) / item["file"], arcname=arcname)
    temporary.replace(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    if names != expected:
        raise RuntimeError(f"ZIP entries {names} do not match {expected}")
    return zip_path


def _aligned_predictions(frame, rows):
    by_key = {
        row.row_key: (row.pred_v_raw, row.pred_a_raw)
        for row in frame.itertuples(index=False)
    }
    expected = [row["row_key"] for row in rows]
    if set(by_key) != set(expected) or frame["row_key"].duplicated().any():
        raise RuntimeError("Submission predictions do not match the split row keys.")
    return np.array([by_key[key] for key in expected], dtype=float)


def export_split(data, frame, directory, split):
    rows = data["rows"][split]
    if split not in {"dev", "test"}:
        raise ValueError("Export supports dev and test only.")
    predictions = _aligned_predictions(frame, rows)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    datasets = np.array([row["dataset"] for row in rows])
    for key in DATASET_ORDER:
        write_bundle_predictions(data["bundles"][split][key], predictions[datasets == key], directory / f"pred_{key}.jsonl")
    return validate_export_directory(data["bundles"], directory, split)


def make_submission(frame, data, config=None):
    config = config or data["config"]
    if config["mode"] != "full" or not config["export_submission"]:
        raise RuntimeError("Smoke cannot create a competition submission.")
    zip_path = Path(config["run_dir"]) / "submission.zip"
    if zip_path.exists():
        raise FileExistsError(zip_path)
    directory = Path(config["run_dir"]) / "submission_files"
    checked = export_split(data, frame, directory, split="test")
    if sum(item["records"] for item in checked) != EXPECTED_TEST_RECORDS:
        raise RuntimeError("Submission record count does not match the pinned release.")
    if sum(item["aspects"] for item in checked) != EXPECTED_TEST_ASPECTS:
        raise RuntimeError("Submission aspect count does not match the pinned release.")
    return write_submission_zip(directory, checked, zip_path)
