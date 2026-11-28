"""Frozen NLLB translations for inference. The translator is not fine-tuned.

Directions are Tatar to Russian, Ukrainian to Russian, and Russian to English.
Both the sentence and the aspect are translated. The original row identity is kept
for evaluation and submission. A failed check falls back to the original input.
"""

import json
import re
import unicodedata
from pathlib import Path

from src.data import DATASET_ORDER

NLLB_NAME = "facebook/nllb-200-distilled-600M"
NLLB_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
NLLB_CODES = {"tat": "tat_Cyrl", "ukr": "ukr_Cyrl", "rus": "rus_Cyrl", "eng": "eng_Latn"}
DIRECTIONS = {"tat": "rus", "ukr": "rus", "rus": "eng"}
TARGET_DATASET = {
    "tat_restaurant": "rus_restaurant",
    "ukr_restaurant": "rus_restaurant",
    "rus_restaurant": "eng_restaurant",
}


class FakeTranslator:
    """Deterministic stand-in. Synthetic tests use this instead of NLLB."""

    name = "fake"
    revision = "fake"

    def translate(self, text, source, target):
        if str(text).startswith("FAIL"):
            return ""
        return str(text)  # wiring-only identity; no semantic translation


class NLLBTranslator:
    def __init__(self, name=NLLB_NAME, revision=NLLB_REVISION, device="cpu"):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        snapshot = Path(snapshot_download(name, revision=revision))
        if snapshot.name != revision:
            raise RuntimeError(f"NLLB snapshot {snapshot.name} is not the pinned revision {revision}.")
        self.name = name
        self.revision = revision
        self.snapshot = str(snapshot)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(snapshot)
        self.model.eval()
        self.device = device
        self.model.to(device)

    def translate(self, text, source, target):
        import torch

        self.tokenizer.src_lang = NLLB_CODES[source]
        encoded = self.tokenizer(str(text), return_tensors="pt", truncation=False)
        if encoded["input_ids"].shape[-1] > 192:
            return ""
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        forced = self.tokenizer.convert_tokens_to_ids(NLLB_CODES[target])
        with torch.inference_mode():
            generated = self.model.generate(**encoded, forced_bos_token_id=forced, max_length=192, do_sample=False)
        if generated.shape[-1] >= 192:
            return ""  # conservatively reject possibly truncated output
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    def provenance(self):
        return {"model": self.name, "revision": self.revision, "snapshot": self.snapshot, "device": self.device, "max_input_tokens": 192, "max_output_tokens": 192, "do_sample": False, "generation_config": self.model.generation_config.to_dict()}


def build_translator(config):
    """Synthetic runs stay offline. Smoke and full load the pinned NLLB checkpoint."""
    pins = config.get("pins") or {}
    name = pins.get("nllb_model", NLLB_NAME)
    revision = pins.get("nllb_revision", NLLB_REVISION)
    if name != NLLB_NAME or revision != NLLB_REVISION:
        raise RuntimeError(f"NLLB pin {name}@{revision} is not {NLLB_NAME}@{NLLB_REVISION}.")
    if config.get("mode") == "synthetic":
        return FakeTranslator()
    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
    except ImportError:
        device = "cpu"
    return NLLBTranslator(name=name, revision=revision, device=device)


def valid_translation(source, translated):
    if not isinstance(translated, str):
        return False
    text = translated.strip()
    if not text:
        return False
    if len(text) > max(40, 8 * max(len(str(source)), 1)):
        return False
    return True


def _cached_translation(cache, translator, text, source, target):
    key = (source, target, text)
    if key not in cache:
        candidate = translator.translate(text, source, target)  # infrastructure errors propagate
        cache[key] = candidate if valid_translation(text, candidate) else None
    return cache[key]


def aspect_matches(text, aspect):
    """Conservative token-boundary match; does not prove semantic equivalence."""
    def words(value):
        return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())
    sentence, target = words(text), words(aspect)
    return bool(target) and any(sentence[i:i+len(target)] == target for i in range(len(sentence)-len(target)+1))


def translate_rows(rows, translator, cache=None):
    """Model-input rows. Original row_key, sample id and source index are preserved.

    Language and dataset conditioning follow the translation target. If either the
    sentence or the aspect fails validation, the original input is kept.
    """
    cache = {} if cache is None else cache
    output = []
    report = {"translated": 0, "fallback": 0, "unchanged_language": 0, "by_language": {}}
    for row in rows:
        copied = dict(row)
        target = DIRECTIONS.get(row["language"])
        target_dataset = TARGET_DATASET.get(row["dataset"])
        if target is None or target_dataset is None:
            report["unchanged_language"] += 1
            output.append(copied)
            continue
        text = _cached_translation(cache, translator, row["text"], row["language"], target)
        aspect = _cached_translation(cache, translator, row["aspect"], row["language"], target)
        counts = report["by_language"].setdefault(row["language"], {"translated": 0, "fallback": 0})
        if text is None or aspect is None or not aspect_matches(text, aspect):
            report["fallback"] += 1
            counts["fallback"] += 1
            output.append(dict(row))
            continue
        copied["text"] = text
        copied["aspect"] = aspect
        copied["language"] = target
        copied["dataset"] = target_dataset
        copied["dataset_id"] = DATASET_ORDER.index(target_dataset)
        copied["domain"] = target_dataset.split("_", 1)[1]
        copied["row_key"] = row["row_key"]
        copied["sample_id"] = row["sample_id"]
        copied["source_index"] = row["source_index"]
        report["translated"] += 1
        counts["translated"] += 1
        output.append(copied)
    for counts in report["by_language"].values():
        counts["coverage"] = counts["translated"] / (counts["translated"] + counts["fallback"])
    return output, cache, report


def save_translation_cache(path, cache, provenance=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if provenance is not None:
        lines.append(json.dumps({"provenance": provenance}, ensure_ascii=False))
    for (source, target, text), translated in cache.items():
        lines.append(json.dumps(
            {"source_language": source, "target_language": target, "text": text, "translation": translated},
            ensure_ascii=False,
        ))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def fuse_predictions(native, translated, mode):
    """Combine native and translated predictions. Valence fusion leaves arousal native."""
    native = native.copy()
    translated = translated.copy()
    if mode == "native":
        return native
    if mode == "translated":
        return translated
    if mode == "equal":
        return 0.5 * native + 0.5 * translated
    if mode == "valence":
        fused = native.copy()
        fused[:, 0] = 0.5 * native[:, 0] + 0.5 * translated[:, 0]
        return fused
    raise ValueError(f"Unknown fusion mode {mode}.")


FUSION_MODES = ("native", "translated", "equal", "valence")
