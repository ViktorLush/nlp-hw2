import json
from pathlib import Path

import pytest

from src.data import (
    PINNED_DATA_COMMIT,
    DataContractError,
    load_split_file,
    prepare_data,
)
from src.utils import PROJECT_ROOT, load_config


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_loader_drops_null_invalid_and_test_gold(tmp_path):
    train = tmp_path / "eng" / "eng_restaurant_train_task1.jsonl"
    _write(
        train,
        [
            {
                "ID": "1",
                "Text": "The food was cold.",
                "Aspect_VA": [
                    {"Aspect": "NULL", "VA": "5.00#5.00"},
                    {"Aspect": "food", "VA": "0.50#5.00"},
                    {"Aspect": "food", "VA": "5.00#5.00"},
                    {"Aspect": "food", "VA": "8.00#4.00"},
                ],
            }
        ],
    )
    bundle = load_split_file(train, "eng", "restaurant", "train")
    assert bundle["diagnostics"]["null_skipped"] == 1
    assert len(bundle["diagnostics"]["quarantined"]) == 1
    assert bundle["diagnostics"]["conflicting_va_records"] == 1
    assert [row["aspect"] for row in bundle["instances"]] == ["food", "food"]
    assert all(row["opinion"] is None for row in bundle["instances"])

    test = tmp_path / "eng" / "eng_restaurant_test_task1.jsonl"
    _write(
        test,
        [{"ID": "9", "Text": "Service was fine.", "Aspect_VA": [{"Aspect": "service", "VA": "9.00#1.00"}]}],
    )
    tested = load_split_file(test, "eng", "restaurant", "test")
    assert tested["instances"][0]["valence"] is None
    assert tested["instances"][0]["arousal"] is None
    assert tested["instances"][0]["aspect"] == "service"

    dev = tmp_path / "eng" / "eng_restaurant_dev_task1.jsonl"
    _write(dev, [{"ID": "2", "Text": "Bad range.", "Aspect_VA": [{"Aspect": "food", "VA": "0.10#5.00"}]}])
    with pytest.raises(DataContractError):
        load_split_file(dev, "eng", "restaurant", "dev")


def test_config_pins_match_the_loader():
    config = load_config(mode="synthetic", work_root="/tmp/dimasr_config_only")
    assert config["pins"]["data_commit"] == PINNED_DATA_COMMIT
    assert config["mode"] == "synthetic"
    assert config["epochs"] == 1
    assert config["heads"] == ("H1", "H2", "H3", "H4", "H5")
    full = load_config(mode="full", work_root="/tmp/dimasr_config_only")
    assert full["epochs"] == 30
    assert full["seeds"] == (42, 123, 2026)
    assert full["oof_folds"] == 5
    assert full["oof_epochs"] == 8
    assert full["export_submission"] is True
    assert full["finetune_encoder"] == "mmbert-base"
    assert full["finetune"]["warmup_epochs"] == 2
    assert full["finetune"]["joint_epochs"] == 10
    assert full["head_lr"] == 3e-4
    smoke = load_config(mode="smoke", work_root="/tmp/dimasr_config_only")
    assert smoke["oof_folds"] == 2
    assert smoke["finetune_encoder"] == "tiny"
    assert smoke["finetune"]["warmup_epochs"] == 1
    assert config["oof_folds"] == 2
    assert config["finetune"]["warmup_epochs"] == 1


def test_pinned_release_if_present(tmp_path):
    repo = PROJECT_ROOT.parent / "DimABSA2026"
    if not (repo / ".git").exists():
        pytest.skip("Pinned DimABSA2026 checkout is not in this workspace.")
    config = load_config(mode="smoke", work_root=tmp_path)
    data = prepare_data(config)
    assert data["provenance"]["commit"] == PINNED_DATA_COMMIT
    assert data["report"]["totals"] == {"train": 36432, "dev": 3267, "test": 16186}
    assert all(row["valence"] is None and row["arousal"] is None for row in data["rows"]["test"])
    assert data["alignment"]["verified_for_consistency"] is True
    assert len(data["triplets"]) > 0
    assert set(data["folds"]["fold"]) == {0, 1}
    assert data["evaluator_path"].is_file()
    for _fold, part in data["folds"].groupby("fold"):
        assert part["dataset"].nunique() == 10
