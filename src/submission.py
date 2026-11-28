"""Strict official JSONL and archive contract; smoke never emits a competition ZIP."""
import json
import re
import zipfile
from pathlib import Path
import numpy as np
from src.data import DATASET_ORDER, VA_HIGH, VA_LOW, parse_va, read_jsonl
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



def bundles_for_rows(rows):
    """Build export identities in source order, preserving every original aspect spelling."""
    bundles = {}
    for dataset in DATASET_ORDER:
        selected = [dict(r) for r in rows if r['dataset'] == dataset]
        if not selected:
            raise RuntimeError(f'Export is missing {dataset}.')
        records = []
        by_id = {}
        for row in selected:
            if row['sample_id'] not in by_id:
                by_id[row['sample_id']] = len(records)
                records.append({'sample_id': row['sample_id'], 'text': row['text'], 'aspects': []})
            row['record_index'] = by_id[row['sample_id']]
            record = records[row['record_index']]
            row['aspect_index'] = len(record['aspects'])
            record['aspects'].append(row['aspect'])
        bundles[dataset] = {'dataset': dataset, 'records': records, 'instances': selected}
    return bundles


def export_predictions(rows, predictions, row_keys, directory):
    if row_keys != [r['row_key'] for r in rows] or len(set(row_keys)) != len(rows):
        raise RuntimeError('Prediction rows are not aligned or unique.')
    predictions = np.asarray(predictions)
    if predictions.shape != (len(rows), 2) or not np.isfinite(predictions).all():
        raise RuntimeError('Expected finite N by 2 predictions.')
    if np.any((predictions < 1) | (predictions > 9)):
        raise RuntimeError('Export predictions must already be in [1,9].')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bundles = bundles_for_rows(rows)
    datasets = np.array([r['dataset'] for r in rows])
    for name in DATASET_ORDER:
        write_bundle_predictions(bundles[name], predictions[datasets == name], directory / f'pred_{name}.jsonl')
    checked = validate_export_directory({'export': bundles}, directory, 'export')
    return bundles, checked


def validate_archive(path, bundles):
    expected = [f'subtask_1/pred_{name}.jsonl' for name in DATASET_ORDER]
    totals = {'files': 0, 'records': 0, 'aspects': 0}
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != expected or archive.testzip() is not None:
            raise RuntimeError('Invalid ZIP filenames, ordering, duplicates or CRC.')
        for name, entry in zip(DATASET_ORDER, expected):
            records = [json.loads(line) for line in archive.read(entry).decode('utf-8').splitlines() if line.strip()]
            source = bundles[name]['records']
            if [r.get('ID') for r in records] != [r['sample_id'] for r in source]:
                raise RuntimeError(f'Archive ID order/coverage mismatch for {name}.')
            for pred, gold_identity in zip(records, source):
                if set(pred) != {'ID', 'Aspect_VA'} or [a.get('Aspect') for a in pred['Aspect_VA']] != gold_identity['aspects']:
                    raise RuntimeError('Archive schema or original-aspect coverage mismatch.')
                for aspect in pred['Aspect_VA']:
                    if set(aspect) != {'Aspect', 'VA'} or not re.fullmatch(r'[1-9]\.[0-9]{2}#[1-9]\.[0-9]{2}', aspect['VA']):
                        raise RuntimeError('Invalid archive annotation schema or rounding.')
                    if not all(1 <= v <= 9 for v in parse_va(aspect['VA'], name)):
                        raise RuntimeError('Archive prediction outside allowed range.')
                    totals['aspects'] += 1
            totals['files'] += 1
            totals['records'] += len(records)
    return totals


def write_zip(directory, bundles, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in DATASET_ORDER:
            file = f'pred_{name}.jsonl'
            archive.write(Path(directory) / file, f'subtask_1/{file}')
    validate_archive(temporary, bundles)
    temporary.replace(path)
    return path


def make_submission(data, predictions, row_keys, directory, neural_summary, real_model):
    if data['config']['mode'] != 'full':
        raise RuntimeError('Smoke cannot emit a competition submission.')
    if not real_model or not neural_summary['stage_b']['encoder_changed']:
        raise RuntimeError('Submission requires verified real mmBERT-base Stage B training.')
    rows = data['rows']['test']
    if row_keys != [r['row_key'] for r in rows] or any(r['valence'] is not None or r['arousal'] is not None for r in rows):
        raise RuntimeError('Full untouched test coverage and no test gold are required.')
    directory = Path(directory)
    bundles, _ = export_predictions(rows, predictions, row_keys, directory / 'files')
    path = write_zip(directory / 'files', bundles, directory.with_suffix('.zip'))
    actual = validate_archive(path, bundles)
    expected_records = sum(len(b['records']) for b in data['bundles']['test'].values())
    if actual['records'] != expected_records or actual['aspects'] != len(rows):
        raise RuntimeError('Archive does not cover the official test split.')
    return path
