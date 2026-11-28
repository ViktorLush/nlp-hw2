import numpy as np
import pandas as pd

from src.correction import holdout_groups, run_correction, select_eta
from src.data import DATASET_ORDER
from src.utils import load_config


def _frame(per_dataset=4, seed=0, bias=0.0):
    generator = np.random.default_rng(seed)
    rows = []
    for dataset in DATASET_ORDER:
        language, domain = dataset.split("_", 1)
        for index in range(per_dataset):
            pred = generator.uniform(3.0, 7.0, size=2)
            gold = np.clip(pred + bias + generator.normal(scale=0.2, size=2), 1.0, 9.0)
            rows.append(
                {
                    "split": "train",
                    "row_key": f"{dataset}-{index}",
                    "dataset": dataset,
                    "language": language,
                    "domain": domain,
                    "sample_id": f"{dataset}-{index}",
                    "source_index": index,
                    "aspect": f"aspect-{index}",
                    "group_id": f"{dataset}-{index}",
                    "fold": index % 2,
                    "head": "H1",
                    "seed": 42,
                    "gold_v": float(gold[0]),
                    "gold_a": float(gold[1]),
                    "pred_v_raw": float(pred[0]),
                    "pred_a_raw": float(pred[1]),
                    "residual_v": float(gold[0] - pred[0]),
                    "residual_a": float(gold[1] - pred[1]),
                    "cache_fingerprint": "toy",
                    "char_len": 20 + index,
                    "word_len": 4,
                    "token_count": 8,
                    "aspect_token_count": 1,
                    "sentence_token_count": 6,
                    "fragmentation": 1.2,
                    "aspect_occurrences": 1,
                    "punctuation": index % 2,
                    "aspects_in_record": 1,
                    "truncated": 0,
                }
            )
    return pd.DataFrame(rows)


def test_harmful_shift_keeps_eta_zero():
    frame = _frame(per_dataset=1)
    frame[["pred_v_raw", "pred_a_raw"]] = 5.0
    frame[["gold_v", "gold_a"]] = 5.0
    eta, score, base = select_eta(frame, np.full((len(frame), 2), 3.0), (0.0, 0.25, 0.5, 0.75, 1.0))
    assert eta == 0.0
    assert score == base


def test_holdout_keeps_every_dataset_on_both_sides():
    frame = _frame()
    chosen = holdout_groups(frame)
    valid = frame[frame["group_id"].isin(chosen)]
    train = frame[~frame["group_id"].isin(chosen)]
    assert set(train["group_id"]).isdisjoint(chosen)
    assert set(valid["dataset"]) == set(DATASET_ORDER)
    assert set(train["dataset"]) == set(DATASET_ORDER)


def test_correction_fits_and_discards_a_useless_model(tmp_path):
    config = load_config(mode="synthetic", work_root=tmp_path)
    config["run_dir"] = tmp_path / "run"
    config["run_dir"].mkdir()
    frame = _frame(bias=0.0)
    # Predictions already match a noisy gold. A large constant shift is harmful,
    # and the fit is allowed to keep eta 0.
    result = run_correction(frame, config)
    report = result["report"]
    assert {"bias", "ridge_CB1", "forest_CB1", "catboost_CB1"} <= set(report["corrector"])
    for row in report.itertuples():
        if row.status == "not_installed":
            continue
        if row.eta == 0:
            assert row.status == "fallback_raw"
        else:
            assert row.improved and row.holdout_rmse < row.raw_rmse
