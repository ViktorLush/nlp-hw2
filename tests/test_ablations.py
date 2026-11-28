import json
from pathlib import Path

import numpy as np
import torch

from src.ablation import (
    _export_zip,
    ablation_seeds,
    run_consistency_experiment,
    run_correction_experiment,
    run_logsigma_ablation,
    run_loss_ablation,
    run_translation_experiment,
    triplet_divergence,
)
from src.correction import compare_h5_correctors, dataset_balanced_weights, grouped_validation_split
from src.data import DATASET_ORDER, LANGUAGE_ORDER, prepare_data
from src.encoder import extract_features
from src.losses import GlobalLogSigma, GroupLogSigma, concordance_coefficient, macro_ccc_penalty, mse_loss
from src.translation import NLLB_REVISION, FakeTranslator, fuse_predictions, translate_rows, valid_translation
from src.utils import load_config


def _synthetic(tmp_path):
    config = load_config(mode="synthetic", work_root=tmp_path)
    data = prepare_data(config)
    features = extract_features(data)
    return data, features, data["config"]


def test_ccc_requires_eight_varying_rows():
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    short = torch.arange(4, dtype=torch.float32)
    assert concordance_coefficient(short, short) is None
    assert concordance_coefficient(torch.ones(8), torch.ones(8)) is None
    perfect = torch.arange(8, dtype=torch.float32)
    assert torch.allclose(concordance_coefficient(perfect, perfect), torch.tensor(1.0))
    after = torch.rand(1)
    assert torch.equal(before, after)
    prediction = torch.stack([perfect, torch.zeros(8)], dim=1)
    target = torch.stack([perfect.flip(0), torch.zeros(8)], dim=1)
    datasets = torch.zeros(8, dtype=torch.long)
    penalty, valid, seen = macro_ccc_penalty(prediction, target, datasets, 0)
    assert valid == 1 and seen == 1 and float(penalty) > 0.4
    skipped, skipped_valid, _seen = macro_ccc_penalty(prediction[:4], target[:4], datasets[:4], 0)
    assert skipped_valid == 0 and float(skipped) == 0.0


def test_group_logsigma_uses_the_row_group():
    module = GroupLogSigma(6)
    module.log_vars.data[1] = torch.tensor([1.0, -1.0])
    prediction = torch.zeros(2, 2)
    target = torch.ones(2, 2)
    loss = module.loss(prediction, target, torch.tensor([1, 1]))
    other = module.loss(prediction, target, torch.tensor([0, 0]))
    assert not torch.allclose(loss, other)
    assert module.log_vars.shape == (6, 2)
    assert GroupLogSigma(10).log_vars.numel() == 20
    assert float(mse_loss(torch.ones(2, 2), torch.zeros(2, 2))) == 1.0


def _row(language, text, aspect, dataset):
    return {
        "language": language,
        "text": text,
        "aspect": aspect,
        "dataset": dataset,
        "dataset_id": DATASET_ORDER.index(dataset),
        "domain": dataset.split("_", 1)[1],
        "split": "dev",
        "row_key": f"{dataset}|{aspect}",
        "sample_id": "s0",
        "source_index": 0,
    }


def test_translation_keeps_identity_and_falls_back():
    rows = [
        _row("tat", "FAIL this", "food-tat", "tat_restaurant"),
        _row("rus", "хорошая еда", "FAIL-aspect", "rus_restaurant"),
        _row("rus", "хорошая еда", "food-rus", "rus_restaurant"),
        _row("rus", "заказали food-rus повторно", "food-rus", "rus_restaurant"),
        _row("eng", "good food", "food-eng", "eng_restaurant"),
    ]
    translated, _cache, report = translate_rows(rows, FakeTranslator())
    assert translated[0]["text"] == "FAIL this" and translated[0]["language"] == "tat"
    assert translated[0]["row_key"] == rows[0]["row_key"]
    assert translated[1]["aspect"] == "FAIL-aspect" and translated[1]["dataset"] == "rus_restaurant"
    assert translated[2]["text"] == "хорошая еда" and translated[2]["language"] == "rus"
    assert translated[3]["text"] == "заказали food-rus повторно" and translated[3]["aspect"] == "food-rus"
    assert translated[3]["language"] == "eng" and translated[3]["dataset"] == "eng_restaurant"
    assert translated[3]["row_key"] == rows[3]["row_key"] and translated[3]["sample_id"] == "s0"
    assert translated[4]["text"] == "good food"
    assert report["fallback"] == 3 and report["translated"] == 1 and report["unchanged_language"] == 1
    assert not valid_translation("source", "")
    native = np.array([[2.0, 4.0]])
    other = np.array([[6.0, 8.0]])
    fused = fuse_predictions(native, other, "valence")
    assert fused[0, 0] == 4.0 and fused[0, 1] == 4.0
    assert np.allclose(fuse_predictions(native, other, "equal"), np.array([[4.0, 6.0]]))


def test_full_ablation_uses_two_seeds():
    config = load_config(mode="full", work_root="/tmp/dimasr_ablation_cfg")
    assert ablation_seeds(config) == (42, 123)
    assert config["pins"]["nllb_revision"] == NLLB_REVISION


def test_catboost_weight_grid_keeps_raw_fallback(tmp_path):
    from tests.test_correction import _frame

    frame = _frame(per_dataset=4)
    frame[["pred_v_raw", "pred_a_raw"]] = 5.0
    frame[["gold_v", "gold_a"]] = 5.0
    frame["residual_v"] = 0.0
    frame["residual_a"] = 0.0
    weights = dataset_balanced_weights(frame["dataset"])
    assert np.isclose(weights.mean(), 1.0)
    totals = [weights[frame["dataset"] == name].sum() for name in frame["dataset"].unique()]
    assert np.allclose(totals, totals[0])
    holdout = grouped_validation_split(frame, fraction=0.2, seed=1)
    valid = frame[frame["group_id"].isin(holdout)]
    assert set(frame.loc[frame["group_id"].isin(holdout), "group_id"]).isdisjoint(set(frame.loc[~frame["group_id"].isin(holdout), "group_id"]))
    assert set(valid["dataset"]) == set(DATASET_ORDER)
    assert 0.15 <= len(valid) / len(frame) <= 0.45
    config = load_config(mode="synthetic", work_root=tmp_path)
    report, chosen, _fitted = compare_h5_correctors(
        frame[~frame["group_id"].isin(holdout)], frame[frame["group_id"].isin(holdout)], config
    )
    names = set(report["corrector"])
    assert "raw" in names and "bias" in names and "ridge_CB1" in names and "forest_CB1" in names
    assert {"catboost_CB1_natural", "catboost_CB1_dataset_balanced", "catboost_CB2_natural", "catboost_CB2_dataset_balanced"} <= names
    assert chosen["corrector"] == "raw"


def test_synthetic_h5_ablations(tmp_path):
    data, features, config = _synthetic(tmp_path)
    loss = run_loss_ablation(data, features, config)
    assert set(loss["name"]) == {item["name"] for item in __import__("src.ablation", fromlist=["LOSS_VARIANTS"]).LOSS_VARIANTS}
    assert not config["export_submission"]
    assert _export_zip(data, config, None, "blocked") is None
    assert not list(Path(config["run_dir"]).glob("submissions/*.zip"))
    sigmas = run_logsigma_ablation(data, features, config)
    assert set(sigmas["grouping"]) == {"global", "language", "dataset"}
    assert set(sigmas["parameters"]) == {2, 12, 20}
    named = json.loads((Path(config["run_dir"]) / "logsigma" / "language" / "seed42" / "log_variances.json").read_text())
    assert {row["group"] for row in named["rows"]} == set(LANGUAGE_ORDER)
    assert {"valence", "arousal"} == {row["axis"] for row in named["rows"]}
    consistency = run_consistency_experiment(data, features, config)
    assert set(consistency["lambda"]) == {0.0, 0.1}
    assert "mean_train_ru_uk_sq_v" in consistency.columns and "mean_dev_uk_tt_sq_a" in consistency.columns
    translation = run_translation_experiment(data, features, config)
    assert set(translation["fusion"]) == {"native", "translated", "equal", "valence"}
    provenance = json.loads((Path(config["run_dir"]) / "translation" / "provenance.json").read_text())
    assert provenance["revision"] == "fake"
    assert (Path(config["run_dir"]) / "translation" / "dev_features.npy").is_file()
    correction = run_correction_experiment(data, features, config)
    assert {"bias", "ridge_CB1", "forest_CB1", "catboost_CB1_natural"} <= set(correction["corrector"])
    seed_dir = Path(config["run_dir"]) / "correction" / "seed42"
    assert (seed_dir / "raw_dev.csv").is_file() and (seed_dir / "raw_test.csv").is_file()
    assert (seed_dir / "raw" / "schema.json").is_file()
    assert not list(Path(config["run_dir"]).glob("submissions/*.zip"))
    stacked = np.zeros((2, 3, 2))
    stacked[0, 1, 0] = 1.0
    divergence = triplet_divergence(stacked)
    assert divergence["ru_uk_sq_v"] > 0 and divergence["ru_uk_sq_a"] == 0.0


def test_group_logsigma_matches_global_when_scales_match():
    prediction = torch.tensor([[0.2, 1.0], [0.4, 0.5], [1.5, 2.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    groups = torch.tensor([0, 2, 1])
    shared = GlobalLogSigma()
    grouped = GroupLogSigma(3)
    with torch.no_grad():
        shared.log_vars.copy_(torch.tensor([0.3, -0.4]))
        grouped.log_vars[:] = shared.log_vars
    loss_shared = shared.loss(prediction, target)
    loss_grouped = grouped.loss(prediction, target, groups)
    assert torch.allclose(loss_shared, loss_grouped)
    loss_shared.backward(retain_graph=True)
    shared_grad = prediction.grad.detach().clone()
    prediction.grad = None
    loss_grouped.backward()
    assert torch.allclose(shared_grad, prediction.grad)
