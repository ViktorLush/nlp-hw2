"""Test predictions for the five frozen-encoder heads.

Uses the checkpoints already trained in a full run. The encoder stays frozen:
this script only runs it once to cache the test rows, then each head predicts.
Each submission averages that head's three seeds. No encoder fine-tuning.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    DATA_FINGERPRINT,
    DataContractError,
    assert_config_pins,
    assert_dataset_revision,
    assert_known_release,
    concat_instances,
    git_commit_or_blank,
    load_all_splits,
    resolve_data_root,
    validate_bundles,
)
from src.encoder import build_encoder, extract_features  # noqa: E402
from src.evaluation import prediction_frame  # noqa: E402
from src.submission import (  # noqa: E402
    EXPECTED_TEST_ASPECTS,
    EXPECTED_TEST_RECORDS,
    export_split,
    write_submission_zip,
)
from src.training import predict_from_checkpoint  # noqa: E402
from src.utils import load_config, save_json  # noqa: E402

HEADS = ("H1", "H2", "H3", "H4", "H5")
SEEDS = (42, 123, 2026)


def load_release(config):
    assert_config_pins(config)
    subtask_root, repo_dir = resolve_data_root(config)
    provenance = assert_dataset_revision(subtask_root, git_commit_or_blank(subtask_root))
    if provenance["fingerprint"] != DATA_FINGERPRINT:
        raise DataContractError("The data checkout does not match the pinned release.")
    bundles = load_all_splits(subtask_root)
    report, duplicates = validate_bundles(bundles)
    assert_known_release(report, duplicates)
    rows = {split: concat_instances(bundles, split) for split in ("train", "dev", "test")}
    if any(row["valence"] is not None or row["arousal"] is not None for row in rows["test"]):
        raise DataContractError("Test gold was loaded into a modeling object.")
    for row in rows["test"]:
        row["opinion"] = None
        row["category"] = None
    del duplicates, repo_dir
    return bundles, rows, provenance


def seed_dev_macro(metrics_path):
    frame = pd.read_csv(metrics_path)
    return float(frame["rmse_va"].mean())


def main(run_dir):
    run_dir = Path(run_dir)
    config = load_config(mode="full")
    config["run_dir"] = run_dir
    bundles, rows, provenance = load_release(config)
    test_rows = rows["test"]
    print(f"Test rows: {len(test_rows)}")
    data = {
        "config": config,
        "active_rows": {"test": test_rows},
        "rows": rows,
        "bundles": bundles,
        "provenance": provenance,
    }
    tokenizer, encoder, _prov = build_encoder(config, which="small")
    for param in encoder.parameters():
        param.requires_grad_(False)
    encoder.eval()
    extracted = extract_features(
        data, config, splits=("test",), encoder=encoder, tokenizer=tokenizer, cache=True
    )
    del encoder
    test_x = extracted["features"]["test"]
    fingerprint = extracted["fingerprint"]
    out_root = run_dir / "submissions"
    out_root.mkdir(parents=True, exist_ok=True)
    summary = []
    for head_id in HEADS:
        predictions = []
        seed_scores = []
        for seed in SEEDS:
            checkpoint = run_dir / "heads" / head_id / f"seed{seed}" / "best_head.pt"
            predictions.append(predict_from_checkpoint(checkpoint, test_x, test_rows, batch_size=256))
            seed_scores.append({"seed": seed, "dev_macro_rmse": seed_dev_macro(checkpoint.parent / "metrics.csv")})
        averaged = np.mean(predictions, axis=0).astype(np.float32)
        frame = prediction_frame(test_rows, averaged, head_id, seed=-1, fingerprint=fingerprint)
        frame_path = out_root / head_id / "test_predictions.csv"
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(frame_path, index=False)
        export_dir = out_root / head_id / "files"
        checked = export_split(data, frame, export_dir, split="test")
        records = sum(item["records"] for item in checked)
        aspects = sum(item["aspects"] for item in checked)
        if records != EXPECTED_TEST_RECORDS or aspects != EXPECTED_TEST_ASPECTS:
            raise RuntimeError(f"{head_id} export coverage is {records} records and {aspects} aspects.")
        zip_path = write_submission_zip(export_dir, checked, out_root / f"{head_id}.zip")
        summary.append(
            {
                "head": head_id,
                "prediction": "mean of seeds 42, 123 and 2026",
                "seeds": seed_scores,
                "dev_mean_rmse": float(np.mean([item["dev_macro_rmse"] for item in seed_scores])),
                "zip": str(zip_path),
                "test_rows": int(len(test_rows)),
                "encoder": "jhu-clsp/mmBERT-small",
                "encoder_frozen": True,
            }
        )
        print(head_id, "dev mean", summary[-1]["dev_mean_rmse"], zip_path.name)
    summary.sort(key=lambda item: item["dev_mean_rmse"])
    save_json(out_root / "index.json", {"encoder_frozen": True, "heads": summary})
    print("Best frozen head by development mean:", summary[0]["head"], summary[0]["dev_mean_rmse"])


if __name__ == "__main__":
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if destination is None:
        raise SystemExit("Pass the full-run directory.")
    main(destination)
