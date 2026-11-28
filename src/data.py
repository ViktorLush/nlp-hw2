"""Loading, validation, parallel alignment and grouped folds.

Test valence and arousal are discarded while the file is read. They are not
stored on the row and cannot be turned into a feature later.
"""

import hashlib
import json
import math
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import file_sha256, save_json, fingerprint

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



def normalize_text(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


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


def dataset_fingerprint(subtask_root):
    lines = []
    root = Path(subtask_root)
    for path in sorted(root.rglob("*.jsonl")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{path.relative_to(root).as_posix()} {digest}")
    if len(lines) != 30:
        raise DataContractError(f"{root} has {len(lines)} JSONL files; the pinned release has 30.")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def require_pinned_evaluator(path):
    digest = file_sha256(path)
    if digest != EVALUATOR_SHA256:
        raise DataContractError(
            f"Evaluator {path} has sha256 {digest}, not the pinned evaluator {EVALUATOR_SHA256}."
        )
    return Path(path)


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


def row_sampling_weights(rows, alpha):
    counts = dataset_counts(rows)
    weights = [float(counts[row["dataset"]]) ** (float(alpha) - 1.0) for row in rows]
    return weights, counts


def dataset_counts(rows):
    return Counter(row["dataset"] for row in rows)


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



def verify_parallel_training(bundles):
    """Pinned RU/UK/TT translations: verify whole record structures before grouping.

    Equal IDs alone do not activate alignment. Training category/VA sequences and
    original source indices must agree for the entire release; these are audit
    evidence only and never predictor features. Manually checked translation
    examples and the pinned data identity are documented in AUDIT.md.
    """
    maps = {lang: _instances_by_id(bundles['train'][f'{lang}_restaurant']) for lang in PARALLEL_LANGS}
    record_ids = [{r['sample_id'] for r in bundles['train'][f'{lang}_restaurant']['records']} for lang in PARALLEL_LANGS]
    if any(ids != record_ids[0] for ids in record_ids[1:]):
        raise DataContractError('RU/UK/TT record sets differ; translation alignment needs review.')
    if any(set(maps[lang]) != set(maps['rus']) for lang in PARALLEL_LANGS):
        raise DataContractError('RU/UK/TT usable record sets differ.')
    for sample_id in maps['rus']:
        signatures = [_sequence_signature(maps[lang][sample_id], 'train') for lang in PARALLEL_LANGS]
        if len({(s[0], s[2], s[3]) for s in signatures}) != 1:
            raise DataContractError(f'Unverified aligned training ID {sample_id}.')
    for lang in PARALLEL_LANGS:
        for row in bundles['train'][f'{lang}_restaurant']['instances']:
            row['alignment_key'] = row['sample_id']
    return {'verified_records': len(maps['rus']), 'method': 'pinned translations, whole-release ID/source/category/VA signature verification; no test VA'}


def connected_groups(rows):
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        keys = [('record', row['dataset'], row['sample_id']), ('text', normalize_text(row['text']))]
        # Preserve full-corpus transitive connections when a smoke subset omits
        # an intermediate duplicate/translation record.
        if row.get('connected_group') is not None:
            keys.append(('inherited_group', row['connected_group']))
        if row.get('alignment_key') is not None:
            keys.append(('verified_parallel', row['alignment_key']))
        for key in keys:
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i
    members = defaultdict(list)
    for i, row in enumerate(rows):
        members[root(i)].append(row['row_key'])
    names = {r: fingerprint(sorted(keys))[:24] for r, keys in members.items()}
    return np.array([names[root(i)] for i in range(len(rows))])


def grouped_partition(rows, fractions=(.80, .05, .15), seed=2026):
    """Greedy allocation of whole connected components, balancing dataset counts."""
    groups = connected_groups(rows)
    names = ('neural_train', 'neural_valid', 'calibration')
    datasets = sorted({r['dataset'] for r in rows})
    vectors = {}
    for gid in np.unique(groups):
        indices = np.flatnonzero(groups == gid)
        vectors[gid] = np.array([sum(rows[i]['dataset'] == d for i in indices) for d in datasets], dtype=float)
    if any(sum(v[j] > 0 for v in vectors.values()) < 3 for j in range(len(datasets))):
        raise DataContractError('Too few independent groups for all three partitions.')
    target = np.outer(fractions, np.array([sum(r['dataset'] == d for r in rows) for d in datasets]))
    counts = np.zeros_like(target)
    generator = np.random.default_rng(seed)
    ordered = list(vectors)
    generator.shuffle(ordered)
    ordered.sort(key=lambda g: -vectors[g].sum())
    assignment = {}
    for gid in ordered:
        v = vectors[gid]
        cost = (((counts + v - target) ** 2 - (counts - target) ** 2) / target).sum(axis=1)
        part = int(np.argmin(cost))
        counts[part] += v
        assignment[gid] = names[part]
    table = pd.DataFrame({'row_key': [r['row_key'] for r in rows], 'group': groups,
                          'dataset': [r['dataset'] for r in rows], 'partition': [assignment[g] for g in groups]})
    assert table.groupby('group').partition.nunique().max() == 1
    for name in names:
        if set(table.loc[table.partition == name, 'dataset']) != set(datasets):
            raise DataContractError(f'{name} lacks dataset coverage; inspect the group allocation.')
    return table


def grouped_folds(rows, n_splits=5, seed=2026, full=True):
    groups = connected_groups(rows)
    strata = np.array([r['dataset'] for r in rows])
    for count in range(n_splits, 1, -1):
        if any(len(set(groups[strata == d])) < count for d in set(strata)):
            continue
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(rows)), strata, groups))
        if all(set(strata[a]) == set(strata[b]) == set(strata) for a, b in splits):
            if full and count != n_splits:
                raise DataContractError('Full calibration cannot support the requested folds.')
            folds = np.full(len(rows), -1)
            for fold, (fit, held) in enumerate(splits):
                assert not set(groups[fit]) & set(groups[held])
                folds[held] = fold
            return folds
    raise DataContractError('Cannot form grouped folds with every dataset on both sides.')


def audit_official_overlap(rows):
    """Use only text and metadata. Exclude entire connected train groups that overlap evaluation."""
    train = rows['train']
    groups = connected_groups(train)
    eval_text = defaultdict(set)
    eval_ids = defaultdict(set)
    for split in ('dev', 'test'):
        for row in rows[split]:
            eval_text[normalize_text(row['text'])].add(split)
            eval_ids[(row['dataset'], row['sample_id'])].add(split)
    matches = []
    bad_groups = set()
    for row, group in zip(train, groups):
        text_splits = eval_text.get(normalize_text(row['text']), set())
        id_splits = eval_ids.get((row['dataset'], row['sample_id']), set())
        if text_splits or id_splits:
            bad_groups.add(group)
            matches.append({'row_key': row['row_key'], 'group': group, 'text_overlap': sorted(text_splits), 'id_overlap': sorted(id_splits)})
    excluded = [r['row_key'] for r, g in zip(train, groups) if g in bad_groups]
    # Dev/test are preserved verbatim. Report their text overlap separately.
    dev_text = {normalize_text(r['text']) for r in rows['dev']}
    return excluded, {'matches': matches, 'excluded_train_rows': len(excluded), 'excluded_train_groups': len(bad_groups),
                      'dev_test_overlapping_test_rows': sum(normalize_text(r['text']) in dev_text for r in rows['test']),
                      'policy': 'exclude all overlapping training components; never move or remove official evaluation rows'}


def limit_records(rows, count):
    selected = defaultdict(set)
    result = []
    for row in rows:
        ids = selected[row['dataset']]
        if row['sample_id'] in ids or len(ids) < count:
            ids.add(row['sample_id'])
            result.append(row)
    return result


def prepare_data(config):
    """Read the immutable official release; one common manifest for both seeds."""
    repo = Path(config['paths']['official_repo'])
    repo, commit = ensure_official_checkout(repo, PINNED_DATA_COMMIT, 'https://github.com/DimABSA/DimABSA2026.git')
    root = resolve_subtask_root(repo)
    digest = dataset_fingerprint(root)
    if digest != DATA_FINGERPRINT:
        raise DataContractError('Official data bytes differ from the pinned release.')
    evaluator = require_pinned_evaluator(repo / 'evaluation_script/metrics_subtask_1_2_3.py')
    bundles = load_all_splits(root)
    alignment = verify_parallel_training(bundles)
    rows = {split: concat_instances(bundles, split) for split in ('train', 'dev', 'test')}
    for split in rows:
        for row in rows[split]:
            row.pop('category', None)
    excluded, overlaps = audit_official_overlap(rows)
    blocked = set(excluded)
    permitted = [r for r in rows['train'] if r['row_key'] not in blocked]
    manifest = grouped_partition(permitted, config['partition']['fractions'], config['partition']['seed'])
    part_of = dict(zip(manifest.row_key, manifest.partition))
    group_of = dict(zip(manifest.row_key, manifest.group))
    for row in permitted:
        row['connected_group'] = group_of[row['row_key']]
    active = {p: [r for r in permitted if part_of[r['row_key']] == p] for p in ('neural_train', 'neural_valid', 'calibration')}
    active.update(dev=rows['dev'], test=rows['test'])
    if config['mode'] == 'smoke':
        active = {p: limit_records(group, config['smoke']['records_per_dataset'][p]) for p, group in active.items()}
    # Smoke chooses whole source records; partition disjointness is inherited from the full manifest.
    combined = [r for p in ('neural_train', 'neural_valid', 'calibration') for r in active[p]]
    combined_groups = connected_groups(combined)
    pos = 0
    group_sets = []
    for p in ('neural_train', 'neural_valid', 'calibration'):
        group_sets.append(set(combined_groups[pos:pos+len(active[p])]))
        pos += len(active[p])
    assert all(group_sets[i].isdisjoint(group_sets[j]) for i in range(3) for j in range(i))
    assert all(r['valence'] is None and r['arousal'] is None for r in rows['test'])
    totals = {p: len(r) for p, r in rows.items()}
    report = {'totals': totals, 'expected_counts_match': totals == REFERENCE_COUNTS, 'alignment': alignment, 'overlap': overlaps,
              'active_counts': {p: len(r) for p, r in active.items()},
              'partition_counts': manifest.groupby(['partition', 'dataset']).size().unstack(fill_value=0).to_dict(),
              'null_skipped': sum(b['diagnostics']['null_skipped'] for b in bundles['train'].values()),
              'quarantine': [q for b in bundles['train'].values() for q in b['diagnostics']['quarantined']],
              'test_gold_loaded': False}
    if not report['expected_counts_match']:
        import warnings
        warnings.warn(f'Preprocessed counts differ from reference: {totals}; inspect report, no forced row changes.')
    return {'rows': rows, 'active': active, 'bundles': bundles, 'manifest': manifest, 'report': report,
            'partition_fingerprint': fingerprint(manifest.to_dict('records')),
            'provenance': {'commit': commit, 'fingerprint': digest, 'evaluator_sha256': file_sha256(evaluator)},
            'evaluator_path': evaluator, 'config': config}
