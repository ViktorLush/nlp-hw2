"""Tokenization, frozen pooling and the feature cache.

Synthetic and smoke-base runs use a tiny stand-in. The real mmBERT checkpoints
are loaded only when the configuration asks for them, and the RoPE thetas are
checked on the object that was actually loaded.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.data import DATASET_ORDER, WHITESPACE_WORD_LANGUAGES
from src.utils import file_sha256, release_cached_memory, save_json, select_device, package_versions


class TinyTokenizer:
    """Enough of the tokenizer interface for the stand-in encoder."""

    def __init__(self):
        self.pad_token_id = 0
        self.sep_token_id = 1
        self.cls_token_id = 2
        self.bos_token_id = 2
        self.eos_token_id = 1
        self.unk_token_id = 3
        self.is_fast = False
        self.padding_side = "right"


class TinyEncoder(torch.nn.Module):
    """Shape-compatible stand-in. It is not mmBERT and its metrics are not scores."""

    def __init__(self, hidden=32, vocab=128):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.proj = torch.nn.Linear(hidden, hidden)
        self.config = type(
            "Config",
            (),
            {"hidden_size": hidden, "_attn_implementation": "tiny", "vocab_size": vocab},
        )()

    def forward(self, input_ids, attention_mask=None):
        hidden = self.proj(self.embed(input_ids.clamp(max=self.embed.num_embeddings - 1)))
        return type("Output", (), {"last_hidden_state": hidden})()


def _hash_token(piece, vocab):
    digest = hashlib.sha256(piece.encode("utf-8")).digest()
    return 4 + digest[0] % (vocab - 4)


def tiny_encodings(rows, max_length=32, vocab=128):
    encodings = []
    for row in rows:
        aspect_ids = [_hash_token(piece, vocab) for piece in (row["aspect"].split() or [row["aspect"]])][:8]
        budget = max(1, int(max_length) - len(aspect_ids) - 3)
        text_ids = [_hash_token(piece, vocab) for piece in (row["text"].split() or [row["text"]])]
        truncated = len(text_ids) > budget
        text_ids = text_ids[:budget]
        ids = [2, *aspect_ids, 1, *text_ids, 1]
        aspect_mask = [0, *([1] * len(aspect_ids)), 0, *([0] * len(text_ids)), 0]
        sentence_mask = [0, *([0] * len(aspect_ids)), 0, *([1] * len(text_ids)), 0]
        if len(ids) != len(aspect_mask) or len(ids) != len(sentence_mask):
            raise RuntimeError("Tiny encoding masks drifted away from the token ids.")
        encodings.append(
            {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "aspect_mask": aspect_mask,
                "sentence_mask": sentence_mask,
                "truncated": truncated,
            }
        )
    return encodings


def sequence_ids_of(encoded):
    encodings = getattr(encoded, "encodings", None)
    if not encodings:
        return None
    sequence_ids = getattr(encodings[0], "sequence_ids", None)
    if sequence_ids is None:
        return None
    return sequence_ids() if callable(sequence_ids) else sequence_ids


def masks_from_sequence_ids(sequence_ids):
    if sequence_ids is None:
        raise RuntimeError(
            "The fast tokenizer did not return sequence ids. Do not infer aspect boundaries from token_type_ids."
        )
    aspect_mask = [1 if sequence == 0 else 0 for sequence in sequence_ids]
    sentence_mask = [1 if sequence == 1 else 0 for sequence in sequence_ids]
    if any(aspect and sentence for aspect, sentence in zip(aspect_mask, sentence_mask)):
        raise RuntimeError("Aspect and sentence masks overlap.")
    return aspect_mask, sentence_mask


def aspect_tokens_preserved(tokenizer, encoded, aspect):
    expected = list(tokenizer(aspect, add_special_tokens=False)["input_ids"])
    sequence_ids = sequence_ids_of(encoded)
    if sequence_ids is None:
        return False
    actual = [token for token, sequence in zip(encoded["input_ids"], sequence_ids) if sequence == 0]
    return actual == expected


def encode_pair(tokenizer, aspect, text, max_length):
    try:
        encoded = tokenizer(
            aspect,
            text,
            truncation="only_second",
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        forced_aspect_cut = False
    except Exception:
        encoded = tokenizer(
            aspect,
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        forced_aspect_cut = True
    if not encoded["input_ids"]:
        raise RuntimeError(f"Tokenizer returned an empty encoding for aspect {aspect!r}")
    return encoded, forced_aspect_cut


def assert_pair_masks(tokenizer, aspect, text, max_length=192):
    encoded = tokenizer(
        aspect,
        text,
        truncation="only_second",
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
        return_token_type_ids=False,
    )
    sequence_ids = sequence_ids_of(encoded)
    aspect_mask, sentence_mask = masks_from_sequence_ids(sequence_ids)
    if len(aspect_mask) != len(encoded["input_ids"]):
        raise RuntimeError("Mask length drifted away from input ids.")
    if sum(aspect_mask) < 1:
        raise RuntimeError(f"Aspect {aspect!r} produced an empty aspect mask.")
    if not aspect_tokens_preserved(tokenizer, encoded, aspect):
        raise RuntimeError(f"Aspect tokens were not preserved for {aspect!r}.")
    return {
        "length": len(encoded["input_ids"]),
        "aspect_tokens": int(sum(aspect_mask)),
        "sentence_tokens": int(sum(sentence_mask)),
    }


def percentile(sorted_values, fraction):
    if not sorted_values:
        return 0
    index = min(len(sorted_values) - 1, max(0, int(round(fraction * (len(sorted_values) - 1)))))
    return int(sorted_values[index])


def _empty_bucket():
    return {
        "lengths": [],
        "truncated": 0,
        "aspect_lost": 0,
        "empty_aspect_mask": 0,
        "unk": 0,
        "content_tokens": 0,
        "characters": 0,
        "words": 0,
        "word_tokens": 0,
        "examples": 0,
        "aspect_loss_examples": [],
    }


def _consume_encoding(bucket, row, encoded, length, truncated, aspect_lost, unk_id):
    sequence_ids = sequence_ids_of(encoded)
    aspect_mask, sentence_mask = masks_from_sequence_ids(sequence_ids)
    empty_aspect = sum(aspect_mask) == 0
    bucket["examples"] += 1
    bucket["lengths"].append(length)
    bucket["truncated"] += int(truncated)
    bucket["aspect_lost"] += int(aspect_lost or empty_aspect)
    bucket["empty_aspect_mask"] += int(empty_aspect)
    if (aspect_lost or empty_aspect) and len(bucket["aspect_loss_examples"]) < 5:
        bucket["aspect_loss_examples"].append(
            {"dataset": row["dataset"], "sample_id": row["sample_id"], "aspect": row["aspect"], "tokens": length}
        )
    content_ids = [token for token, sequence in zip(encoded["input_ids"], sequence_ids) if sequence is not None]
    bucket["content_tokens"] += len(content_ids)
    bucket["unk"] += sum(token == unk_id for token in content_ids)
    bucket["characters"] += len(row["aspect"]) + len(row["text"])
    if row["language"] in WHITESPACE_WORD_LANGUAGES:
        words = len(f"{row['aspect']} {row['text']}".split())
        bucket["words"] += words
        bucket["word_tokens"] += len(content_ids)
    return aspect_mask, sentence_mask


def _bucket_row(dataset, bucket, limit):
    lengths = sorted(bucket["lengths"])
    count = bucket["examples"]
    return {
        "dataset": dataset,
        "max_length": limit,
        "examples": count,
        "median_tokens": percentile(lengths, 0.50),
        "p95_tokens": percentile(lengths, 0.95),
        "p99_tokens": percentile(lengths, 0.99),
        "max_tokens": int(lengths[-1]) if lengths else 0,
        "truncated": bucket["truncated"],
        "truncation_rate": bucket["truncated"] / count if count else 0.0,
        "aspect_lost": bucket["aspect_lost"],
        "empty_aspect_mask": bucket["empty_aspect_mask"],
        "unk_rate": bucket["unk"] / bucket["content_tokens"] if bucket["content_tokens"] else 0.0,
        "tokens_per_char": bucket["content_tokens"] / bucket["characters"] if bucket["characters"] else 0.0,
        "tokens_per_word": bucket["word_tokens"] / bucket["words"] if bucket["words"] else None,
        "aspect_loss_examples": bucket["aspect_loss_examples"],
    }


def pretokenize(rows, tokenizer, max_length, compare_length=128):
    encodings = []
    grouped = {limit: defaultdict(_empty_bucket) for limit in (max_length, compare_length)}
    unk_id = tokenizer.unk_token_id
    for row in tqdm(rows, desc="tokenize", leave=False):
        full = tokenizer(
            row["aspect"],
            row["text"],
            truncation=False,
            padding=False,
            add_special_tokens=True,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        length = len(full["input_ids"])
        stored = None
        for limit, buckets in grouped.items():
            if length <= limit:
                encoded, truncated, aspect_lost = full, False, False
            else:
                encoded, forced_cut = encode_pair(tokenizer, row["aspect"], row["text"], limit)
                truncated = True
                aspect_lost = forced_cut or not aspect_tokens_preserved(tokenizer, encoded, row["aspect"])
            aspect_mask, sentence_mask = _consume_encoding(
                buckets[row["dataset"]], row, encoded, length, truncated, aspect_lost, unk_id
            )
            if limit == max_length:
                stored = {
                    "input_ids": list(encoded["input_ids"]),
                    "attention_mask": list(encoded["attention_mask"]),
                    "aspect_mask": aspect_mask,
                    "sentence_mask": sentence_mask,
                    "truncated": truncated,
                }
        if stored is None:
            raise RuntimeError("Tokenization did not keep the training-length encoding.")
        encodings.append(stored)
    stats_rows = []
    for limit, buckets in grouped.items():
        for dataset, bucket in buckets.items():
            stats_rows.append(_bucket_row(dataset, bucket, limit))
    stats_rows.sort(key=lambda row: (row["max_length"], DATASET_ORDER.index(row["dataset"])))
    return encodings, stats_rows


class EncodedAspectDataset(torch.utils.data.Dataset):
    def __init__(self, rows, encodings, include_labels):
        if len(rows) != len(encodings):
            raise ValueError("Rows and encodings have different lengths.")
        self.rows = list(rows)
        self.encodings = list(encodings)
        self.include_labels = include_labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        encoded = self.encodings[index]
        row = self.rows[index]
        item = {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "aspect_mask": encoded["aspect_mask"],
            "sentence_mask": encoded["sentence_mask"],
            "dataset_id": int(row["dataset_id"]),
            "index": index,
        }
        if self.include_labels:
            valence, arousal = row["valence"], row["arousal"]
            if valence is None or arousal is None:
                raise RuntimeError(f"Labeled row {row['sample_id']} is missing VA.")
            item["labels"] = [float(valence), float(arousal)]
        return item


def pad_to_multiple(width, multiple=8):
    if width % multiple == 0:
        return width
    return width + (multiple - width % multiple)


def make_collate(pad_token_id):
    def collate(features):
        width = pad_to_multiple(max(len(feature["input_ids"]) for feature in features), 8)
        input_ids, attention_mask, aspect_mask, sentence_mask = [], [], [], []
        for feature in features:
            pad = width - len(feature["input_ids"])
            if len(feature["aspect_mask"]) != len(feature["input_ids"]):
                raise RuntimeError("Aspect mask length does not match input ids before padding.")
            if len(feature["sentence_mask"]) != len(feature["input_ids"]):
                raise RuntimeError("Sentence mask length does not match input ids before padding.")
            input_ids.append(feature["input_ids"] + [pad_token_id] * pad)
            attention_mask.append(feature["attention_mask"] + [0] * pad)
            aspect_mask.append(feature["aspect_mask"] + [0] * pad)
            sentence_mask.append(feature["sentence_mask"] + [0] * pad)
        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "aspect_mask": torch.tensor(aspect_mask, dtype=torch.long),
            "sentence_mask": torch.tensor(sentence_mask, dtype=torch.long),
            "dataset_id": torch.tensor([feature["dataset_id"] for feature in features], dtype=torch.long),
            "index": torch.tensor([feature["index"] for feature in features], dtype=torch.long),
        }
        if int((batch["aspect_mask"] * batch["sentence_mask"]).sum()) != 0:
            raise RuntimeError("A padded batch has overlapping aspect and sentence masks.")
        if "labels" in features[0]:
            batch["labels"] = torch.tensor([feature["labels"] for feature in features], dtype=torch.float32)
        return batch

    return collate


def pool_hidden(hidden, batch, cls_id):
    ids = batch["input_ids"]
    if not torch.all(ids[:, 0] == cls_id):
        raise RuntimeError("First token is not CLS.")
    aspect = batch["aspect_mask"].bool() & batch["attention_mask"].bool()
    cls = hidden[:, 0]
    pooled = (hidden * aspect.unsqueeze(-1)).sum(1) / aspect.sum(1, keepdim=True).clamp_min(1)
    empty = ~aspect.any(1, keepdim=True)
    pooled = torch.where(empty, cls, pooled)
    return torch.cat((cls, pooled), dim=-1), int(empty.sum())


def pool_features(encoder, batch, cls_id):
    hidden = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state.float()
    features, _empty = pool_hidden(hidden, batch, cls_id)
    return features


def rows_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        data = [row[key] for key in ("split", "row_key", "dataset_id", "text", "aspect", "valence", "arousal")]
        digest.update((json.dumps(data, ensure_ascii=False) + "\n").encode())
    return digest.hexdigest()


def feature_config(config, hidden_size, revision):
    return {
        "encoder_kind": config["encoder_kind"],
        "revision": revision,
        "hidden_size": int(hidden_size),
        "max_length": int(config["max_length"]),
        "pooling": config["pooling"],
        "precision": config["precision"],
    }


def verify_loaded_mmbert(tokenizer, encoder, expected_hidden, rope_theta=160000):
    special = (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)
    if special != (2, 1, 0):
        raise RuntimeError(f"Expected CLS=2, SEP=1, PAD=0, found {special}.")
    rope = getattr(encoder.config, "rope_parameters", None)
    for kind in ("full_attention", "sliding_attention"):
        theta = float(rope[kind]["rope_theta"] if rope else getattr(encoder.config, "global_rope_theta" if kind == "full_attention" else "local_rope_theta"))
        if theta != float(rope_theta):
            raise RuntimeError(
                f"{kind} RoPE theta is {theta}, expected {rope_theta}. "
                "ModernBERT's local default is 10000; do not train with that value."
            )
    if getattr(encoder.config, "_attn_implementation", None) != "sdpa":
        raise RuntimeError(f"Attention implementation is {encoder.config._attn_implementation}, expected sdpa.")
    if int(encoder.config.hidden_size) != int(expected_hidden):
        raise RuntimeError("Hidden size does not match the pinned checkpoint.")


def load_pinned_encoder(config, which="small"):
    """Download and check one pinned mmBERT snapshot. `which` is 'small' or 'base'."""
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoModel, AutoTokenizer, __version__ as transformers_version

    pins = config["pins"]
    if which == "small":
        name, revision, hidden = pins["small_model"], pins["small_revision"], int(pins["small_hidden"])
    elif which == "base":
        name, revision, hidden = pins["base_model"], pins["base_revision"], int(pins["base_hidden"])
    else:
        raise ValueError(f"Unknown encoder {which}.")
    info = HfApi().model_info(name, revision=revision)
    if info.sha != revision:
        raise RuntimeError(f"Hub revision {info.sha} does not match the pinned revision {revision}.")
    files = {item.rfilename for item in info.siblings}
    if "model.safetensors" in files:
        weights = "model.safetensors"
    elif "pytorch_model.bin" in files:
        weights = "pytorch_model.bin"
    else:
        raise RuntimeError(f"{name}@{revision} has no model.safetensors or pytorch_model.bin.")
    snapshot = Path(
        snapshot_download(
            name,
            revision=revision,
            allow_patterns=[
                "config.json",
                "tokenizer*",
                "special_tokens_map.json",
                "*.model",
                "vocab.*",
                "merges.txt",
                "added_tokens.json",
                weights,
            ],
        )
    )
    if snapshot.name != revision:
        raise RuntimeError(f"Snapshot directory {snapshot.name} is not the pinned revision {revision}.")
    raw = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") != "modernbert" or int(raw["hidden_size"]) != hidden:
        raise RuntimeError(f"Pinned config is not ModernBERT with hidden size {hidden}.")
    global_theta, local_theta = raw["global_rope_theta"], raw["local_rope_theta"]
    if global_theta != local_theta or float(global_theta) != float(pins["rope_theta"]):
        raise RuntimeError(f"Pinned RoPE thetas are {global_theta} and {local_theta}.")
    model_config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    if int(str(transformers_version).split(".")[0]) >= 5:
        model_config.rope_parameters = {
            "full_attention": {"rope_type": "default", "rope_theta": float(global_theta)},
            "sliding_attention": {"rope_type": "default", "rope_theta": float(local_theta)},
        }
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.pad_token_id is None or tokenizer.cls_token_id is None:
        raise RuntimeError("A fast tokenizer with PAD and CLS is required.")
    tokenizer.padding_side = "right"
    encoder, loading = AutoModel.from_pretrained(
        snapshot,
        config=model_config,
        local_files_only=True,
        attn_implementation="sdpa",
        use_safetensors=(weights == "model.safetensors"),
        output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise RuntimeError(f"Unexpected encoder load: {loading}")
    unexpected = loading.get("unexpected_keys", [])
    bad = [key for key in unexpected if not key.startswith(("head.", "decoder.", "lm_head.", "cls."))]
    if bad:
        raise RuntimeError(f"Unexpected non-MLM checkpoint keys: {bad}")
    verify_loaded_mmbert(tokenizer, encoder, hidden, pins["rope_theta"])
    provenance = {
        "which": which,
        "name": name,
        "snapshot": str(snapshot),
        "revision": info.sha,
        "weights": weights,
        "hidden_size": hidden,
        "raw_config_sha256": file_sha256(snapshot / "config.json"),
        "resolved_config": encoder.config.to_dict(),
        "loading_info": {
            "missing_keys": list(loading.get("missing_keys") or []),
            "unexpected_keys": list(unexpected),
        },
    }
    return tokenizer, encoder, provenance


def _encodings_for(rows, config, tokenizer):
    if isinstance(tokenizer, TinyTokenizer):
        encodings = tiny_encodings(rows, max_length=int(config["max_length"]))
        return encodings, []
    encodings, stats = pretokenize(rows, tokenizer, int(config["max_length"]), int(config["compare_length"]))
    return encodings, stats


def save_feature_cache(folder, split, rows, matrix, encodings, manifest):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    np.save(folder / "features.npy", matrix, allow_pickle=False)
    meta = pd_rows(rows, encodings)
    meta.to_json(folder / "rows.jsonl", orient="records", lines=True, force_ascii=False)
    manifest = dict(manifest)
    manifest.update(
        {
            "split": split,
            "rows": len(rows),
            "shape": list(matrix.shape),
            "dtype": str(matrix.dtype),
            "row_digest": rows_digest(rows),
            "features_sha256": file_sha256(folder / "features.npy"),
            "metadata_sha256": file_sha256(folder / "rows.jsonl"),
        }
    )
    save_json(folder / "manifest.json", manifest)
    return folder


def pd_rows(rows, encodings):
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                key: row[key]
                for key in (
                    "row_key",
                    "split",
                    "dataset",
                    "dataset_id",
                    "language",
                    "domain",
                    "sample_id",
                    "source_index",
                    "aspect_index",
                    "text",
                    "aspect",
                    "valence",
                    "arousal",
                )
            }
            for row in rows
        ]
    )
    frame["token_count"] = [len(item["input_ids"]) for item in encodings]
    frame["aspect_token_count"] = [sum(item["aspect_mask"]) for item in encodings]
    frame["sentence_token_count"] = [sum(item["sentence_mask"]) for item in encodings]
    frame["truncated"] = [int(bool(item.get("truncated"))) for item in encodings]
    return frame


def find_feature_cache(search_root, current_run, split, rows, expected_manifest):
    """Return a matrix from another run whose manifest matches this split."""
    root = Path(search_root)
    current = Path(current_run).resolve()
    if not root.is_dir():
        return None
    for folder in root.glob(f"*/features/{split}"):
        if current in folder.resolve().parents:
            continue
        try:
            matrix, _meta = read_feature_cache(folder, rows, expected_manifest)
        except (OSError, RuntimeError, ValueError):
            continue
        return matrix
    return None


def read_feature_cache(folder, expected_rows, expected_manifest):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for key in ("config", "encoder_provenance_sha256", "raw_data_fingerprint", "row_digest"):
        if manifest.get(key) != expected_manifest.get(key):
            raise RuntimeError(f"Feature cache {folder} has a different {key}.")
    if manifest["row_digest"] != rows_digest(expected_rows):
        raise RuntimeError(f"Feature cache {folder} does not match the current rows.")
    for file_name, key in (("features.npy", "features_sha256"), ("rows.jsonl", "metadata_sha256")):
        if file_sha256(folder / file_name) != manifest[key]:
            raise RuntimeError(f"Feature cache file {file_name} does not match its manifest.")
    import pandas as pd

    matrix = np.load(folder / "features.npy", allow_pickle=False)
    meta = pd.read_json(folder / "rows.jsonl", lines=True, dtype={"sample_id": str, "row_key": str})
    if not meta.row_key.is_unique or meta.row_key.tolist() != [row["row_key"] for row in expected_rows]:
        raise RuntimeError(f"Feature cache {folder} row order does not match the corpus.")
    if list(matrix.shape) != manifest["shape"] or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise RuntimeError(f"Feature cache {folder} matrix is not a finite float32 array of the recorded shape.")
    return matrix, meta


def build_encoder(config, which=None):
    which = which or ("small" if config["encoder_kind"] == "mmbert-small" else config["encoder_kind"])
    if which in {"tiny", "mmbert-small"} and config["encoder_kind"] == "tiny":
        hidden = int(config["benchmark_hidden"])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            tiny = TinyEncoder(hidden=hidden).eval().requires_grad_(False)
        return TinyTokenizer(), tiny, {
            "which": "tiny",
            "revision": "tiny",
            "hidden_size": hidden,
            "real_mmbert_loaded": False,
        }
    if which == "tiny":
        hidden = int(config["finetune_hidden"])
        return TinyTokenizer(), TinyEncoder(hidden=hidden).eval().requires_grad_(False), {
            "which": "tiny",
            "revision": "tiny",
            "hidden_size": hidden,
            "real_mmbert_loaded": False,
        }
    kind = "base" if which in {"base", "mmbert-base"} else "small"
    tokenizer, encoder, provenance = load_pinned_encoder(config, which=kind)
    provenance["real_mmbert_loaded"] = True
    return tokenizer, encoder, provenance


def extract_features(data, config=None, splits=None, encoder=None, tokenizer=None, cache=True):
    """Pool CLS and the mean aspect state for each active row and cache the result."""
    config = config or data["config"]
    if splits is None:
        splits = ("train", "dev", "test") if config.get("export_submission") else ("train", "dev")
    elif cache and encoder is None and config.get("export_submission") and set(splits) == {"train", "dev"}:
        splits = (*splits, "test")
    device = select_device(config)
    print(f"Feature device: {device.type}")
    owned = encoder is None
    if encoder is None:
        tokenizer, encoder, provenance = build_encoder(config)
    else:
        provenance = {"which": "provided", "revision": "provided", "hidden_size": int(encoder.config.hidden_size)}
    encoder.to(device)
    cls_id = int(tokenizer.cls_token_id)
    run_dir = Path(config["run_dir"])
    features = {}
    encodings = {}
    stats = []
    fingerprint_source = run_dir / "encoder_provenance.json"
    if cache and owned:
        save_json(fingerprint_source, provenance)
    for split in splits:
        rows = data["active_rows"][split]
        split_encodings, split_stats = _encodings_for(rows, config, tokenizer)
        manifest_core = {
            "config": {**feature_config(config, encoder.config.hidden_size, provenance.get("revision")), "code_sha256": file_sha256(__file__), "versions": package_versions(("torch", "transformers", "tokenizers", "numpy")), "device": str(device)},
            "encoder_provenance_sha256": file_sha256(fingerprint_source) if fingerprint_source.is_file() else "provided",
            "raw_data_fingerprint": data.get("provenance", {}).get("fingerprint", "synthetic"),
        }
        expected = {**manifest_core, "row_digest": rows_digest(rows)}
        matrix = find_feature_cache(run_dir.parent, run_dir, split, rows, expected) if cache and owned else None
        if matrix is None:
            matrix = _matrix_from_encodings(rows, split_encodings, encoder, tokenizer, cls_id, config, device)
        else:
            print(f"Reusing {split} features {tuple(matrix.shape)}")
        encodings[split] = split_encodings
        stats.extend(dict(row, split=split) for row in split_stats)
        if cache:
            manifest = dict(manifest_core)
            folder = save_feature_cache(run_dir / "features" / split, split, rows, matrix, split_encodings, manifest)
            loaded, _meta = read_feature_cache(
                folder,
                rows,
                {
                    "config": manifest["config"],
                    "encoder_provenance_sha256": manifest["encoder_provenance_sha256"],
                    "raw_data_fingerprint": manifest["raw_data_fingerprint"],
                    "row_digest": rows_digest(rows),
                },
            )
            if not np.array_equal(matrix, loaded):
                raise RuntimeError(f"{split} feature cache did not round-trip.")
            matrix = loaded
        features[split] = matrix
        print(split, matrix.shape)
    if stats:
        import pandas as pd

        suffix = "" if set(splits) >= {"train", "dev"} else "_" + "_".join(splits)
        pd.DataFrame(stats).to_csv(run_dir / f"tokenizer_diagnostics{suffix}.csv", index=False)
    if owned and config["encoder_kind"] != "tiny":
        del encoder
        release_cached_memory()
        encoder = None
    return {
        "features": features,
        "encodings": encodings,
        "rows": {split: data["active_rows"][split] for split in splits},
        "encoder_dim": int(next(iter(features.values())).shape[1] // 2),
        "tokenizer": tokenizer,
        "encoder": encoder,
        "provenance": provenance,
        "fingerprint": file_sha256(fingerprint_source) if fingerprint_source.is_file() else "uncached",
        "triplets": data.get("triplets", []),
        "folds": data.get("folds"),
        "config": config,
    }


def _matrix_from_encodings(rows, encodings, encoder, tokenizer, cls_id, config, device):
    flags = [param.requires_grad for param in encoder.parameters()]
    encoder.requires_grad_(False)
    encoder.eval()
    dataset = EncodedAspectDataset(rows, encodings, include_labels=False)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(config["eval_batch"]),
        shuffle=False,
        collate_fn=make_collate(tokenizer.pad_token_id),
    )
    pieces = []
    fallback = 0
    offset = 0
    try:
        for batch in tqdm(loader, desc="frozen inference", leave=False):
            expected = list(range(offset, offset + len(batch["index"])))
            if batch["index"].tolist() != expected:
                raise RuntimeError("Feature batches are not in row order.")
            moved = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                hidden = encoder(
                    input_ids=moved["input_ids"], attention_mask=moved["attention_mask"]
                ).last_hidden_state.float()
                pooled, empty = pool_hidden(hidden, moved, cls_id)
            array = pooled.cpu().numpy()
            if not np.isfinite(array).all():
                raise RuntimeError("Feature extraction produced a non-finite value.")
            pieces.append(array)
            fallback += empty
            offset += len(array)
    finally:
        for param, flag in zip(encoder.parameters(), flags):
            param.requires_grad_(flag)
    matrix = np.concatenate(pieces).astype(np.float32, copy=False)
    if matrix.shape != (len(rows), 2 * int(encoder.config.hidden_size)):
        raise RuntimeError(f"Feature matrix shape {matrix.shape} does not match the rows and hidden size.")
    if fallback:
        print(f"Aspect mask was empty for {fallback} rows; those aspect vectors fell back to CLS.")
    return matrix
