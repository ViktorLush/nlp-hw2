import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import DATASET_ORDER
from src.encoder import TinyEncoder, pool_hidden
from src.evaluation import run_official_evaluator
from src.submission import make_submission
from src.training import fit_head
from src.utils import PROJECT_ROOT, load_config


def _rows(per_dataset, split="train"):
    rows = []
    for dataset in DATASET_ORDER:
        language, domain = dataset.split("_", 1)
        for index in range(per_dataset):
            rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "dataset_id": DATASET_ORDER.index(dataset),
                    "language": language,
                    "domain": domain,
                    "sample_id": f"{split}-{dataset}-{index}",
                    "source_index": index,
                    "aspect": f"aspect-{index}",
                    "text": f"{split} text {dataset} {index}",
                    "valence": 2.0 if index % 2 == 0 else 8.0,
                    "arousal": 3.0 if index % 2 == 0 else 7.0,
                    "row_key": f"{split}|{dataset}|{index}",
                }
            )
    return rows


def test_fit_save_and_continued_state(tmp_path):
    train, dev = _rows(2, "train"), _rows(2, "dev")
    generator = np.random.default_rng(0)
    train_x = generator.normal(size=(len(train), 64)).astype(np.float32)
    dev_x = generator.normal(size=(len(dev), 64)).astype(np.float32)
    config = load_config(mode="synthetic", work_root=tmp_path)
    first = fit_head(
        "H1", train, train_x, dev, dev_x, seed=42, epochs=1, batch_size=10, patience=5,
        out_dir=tmp_path / "h1", encoder_dim=32, config=config,
    )
    assert first["updates"] >= 1 and first["dev_raw"].shape == (len(dev), 2)
    poked = {key: value.clone() for key, value in first["head_state"].items()}
    poked["dataset_embedding.weight"][0, 0] = 3.5
    continued = fit_head(
        "H1", train, train_x, dev, dev_x, seed=42, epochs=1, batch_size=10, patience=5,
        out_dir=tmp_path / "continued", encoder_dim=32, head_state=poked, head_lr=0.0,
        weight_decay=0.0, config=config,
    )
    assert torch.allclose(continued["head_state"]["dataset_embedding.weight"][0, 0], torch.tensor(3.5))


def test_oof_covers_each_row_once(tmp_path):
    from src.cross_validation import run_grouped_oof

    train = _rows(2, "train")
    dev = _rows(1, "dev")
    generator = np.random.default_rng(1)
    train_x = generator.normal(size=(len(train), 64)).astype(np.float32)
    dev_x = generator.normal(size=(len(dev), 64)).astype(np.float32)
    config = load_config(mode="synthetic", work_root=tmp_path)
    config["run_dir"] = tmp_path / "run"
    config["run_dir"].mkdir()
    config["oof_epochs"] = 2
    config["oof_seed"] = 3
    config["batch_size"] = 10
    folds = pd.DataFrame(
        {
            "row_key": [row["row_key"] for row in train],
            "group": np.arange(len(train)),
            "fold": np.arange(len(train)) % 2,
            "dataset": [row["dataset"] for row in train],
        }
    )
    features = {
        "rows": {"train": train, "dev": dev},
        "features": {"train": train_x, "dev": dev_x},
        "encoder_dim": 32,
        "fingerprint": "toy",
        "folds": folds,
        "config": config,
    }
    results = {"selected": ["H1"], "config": config}
    table = run_grouped_oof(features, results, config)
    assert len(table) == len(train)
    assert table["row_key"].is_unique
    assert set(table["fold"]) == {0, 1}
    assert set(table.loc[table["fold"] == 0, "row_key"]).isdisjoint(set(table.loc[table["fold"] == 1, "row_key"]))


def test_empty_aspect_mask_falls_back_to_cls():
    encoder = TinyEncoder(hidden=8).eval()
    ids = torch.tensor([[2, 4, 5, 6, 0]])
    batch = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "aspect_mask": torch.zeros_like(ids),
    }
    with torch.inference_mode():
        hidden = encoder(ids, batch["attention_mask"]).last_hidden_state
        pooled, empty = pool_hidden(hidden, batch, 2)
    assert empty == 1
    assert torch.allclose(pooled[:, :8], pooled[:, 8:])


def test_smoke_submission_is_refused(tmp_path):
    config = load_config(mode="synthetic", work_root=tmp_path)
    config["run_dir"] = tmp_path
    try:
        make_submission(pd.DataFrame(), {"config": config}, config)
    except RuntimeError as exc:
        assert "Smoke" in str(exc)
    else:
        raise AssertionError("Synthetic mode wrote a submission path.")


def test_official_evaluator_duplicate_aspect():
    evaluator = PROJECT_ROOT.parent / "DimABSA2026" / "evaluation_script" / "metrics_subtask_1_2_3.py"
    if not evaluator.is_file():
        return
    record = {
        "ID": "1",
        "Text": "The food and the service were fine.",
        "Aspect_VA": [
            {"Aspect": "Food", "VA": "5.00#5.00"},
            {"Aspect": "service", "VA": "6.00#6.00"},
        ],
    }
    predicted = {
        "ID": "1",
        "Text": record["Text"],
        "Aspect_VA": [
            {"Aspect": "food", "VA": "1.00#1.00"},
            {"Aspect": "food", "VA": "6.00#6.00"},
            {"Aspect": "Service", "VA": "7.00#7.00"},
        ],
    }
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        gold, pred = folder / "gold.jsonl", folder / "pred.jsonl"
        gold.write_text(json.dumps(record) + "\n", encoding="utf-8")
        pred.write_text(json.dumps(predicted) + "\n", encoding="utf-8")
        official, _log = run_official_evaluator(evaluator, gold, pred)
    assert abs(official["RMSE_VA"] - math.sqrt(2)) < 1e-8
