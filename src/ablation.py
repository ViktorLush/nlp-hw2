"""Independent H5 ablations on one frozen mmBERT-small cache.

Each runner compares its variants with the original Global LogSigma H5 baseline.
CCC, consistency, translation and grouped LogSigma are not combined.
"""

import json
import hashlib
import gc
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.correction import compare_h5_correctors
from src.cross_validation import run_grouped_oof
from src.data import LANGUAGE_ORDER
from src.encoder import extract_features
from src.evaluation import prediction_frame, score_rows
from src.submission import export_split, write_submission_zip
from src.training import fit_head
from src.translation import (
    DIRECTIONS,
    FUSION_MODES,
    build_translator,
    fuse_predictions,
    save_translation_cache,
    translate_rows,
)
from src.utils import save_json, file_sha256, json_ready, release_cached_memory

LOSS_VARIANTS = (
    {"name": "mse", "objective": "mse", "ccc_lambda_v": 0.0, "ccc_lambda_a": 0.0},
    {"name": "logsigma", "objective": "logsigma", "ccc_lambda_v": 0.0, "ccc_lambda_a": 0.0},
    {"name": "logsigma_ccc_v", "objective": "logsigma", "ccc_lambda_v": 0.1, "ccc_lambda_a": 0.0},
    {"name": "logsigma_ccc_a", "objective": "logsigma", "ccc_lambda_v": 0.0, "ccc_lambda_a": 0.1},
    {"name": "logsigma_ccc_dual", "objective": "logsigma", "ccc_lambda_v": 0.1, "ccc_lambda_a": 0.1},
    {"name": "logsigma_ccc_a_025", "objective": "logsigma", "ccc_lambda_v": 0.0, "ccc_lambda_a": 0.25},
)
LOGSIGMA_GROUPS = ("global", "language", "dataset")


def ablation_seeds(config):
    if config["mode"] == "full":
        return (42, 123)
    return tuple(int(seed) for seed in config["seeds"])


def _array_digest(value):
    array = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _training_identity(features, config, seed, objective):
    from src.encoder import rows_digest
    from src.utils import package_versions, select_device
    keys = ("mode", "epochs", "batch_size", "patience", "head_lr", "logsigma_lr",
            "weight_decay", "warmup_ratio", "max_grad_norm", "min_delta", "alpha",
            "precision", "encoder_kind", "require_gpu")
    modules = ("ablation.py", "training.py", "losses.py", "heads.py", "encoder.py",
               "data.py", "evaluation.py", "utils.py")
    device = select_device(config)
    import torch
    return json_ready({
        "settings": {key: config.get(key) for key in keys},
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "seed": int(seed),
        "objective": objective.get("objective", "logsigma"),
        "logsigma_groups": objective.get("logsigma_groups", "global"),
        "ccc_lambda_v": float(objective.get("ccc_lambda_v", 0)),
        "ccc_lambda_a": float(objective.get("ccc_lambda_a", 0)),
        "lambda_cl": float(objective.get("lambda_cl", 0)),
        "consistency": bool(objective.get("consistency_passes", False)),
        "triplets": objective.get("triplets"),
        "triplets_per_step": objective.get("triplets_per_step", 8),
        "encoder_dim": features["encoder_dim"],
        "provenance": features.get("provenance"),
        "fingerprint": features.get("fingerprint"),
        "rows": {s: rows_digest(features["rows"][s]) for s in ("train", "dev")},
        "arrays": {s: _array_digest(features["features"][s]) for s in ("train", "dev")},
        "code": {name: file_sha256(Path(__file__).with_name(name)) for name in modules},
        "versions": package_versions(("torch", "numpy", "transformers", "scikit-learn")),
    })


def _train_h5(features, config, out_dir, seed, **objective):
    path = Path(out_dir)
    identity = _training_identity(features, config, seed, objective)
    reused = _matching_checkpoint(config, identity, path)
    if reused is not None:
        print(f"Reusing checkpoint {reused}")
        return _load_reused_head(reused, path)
    result = fit_head(
        "H5",
        features["rows"]["train"],
        features["features"]["train"],
        features["rows"]["dev"],
        features["features"]["dev"],
        seed=seed,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        patience=config["patience"],
        out_dir=out_dir,
        encoder_dim=features["encoder_dim"],
        head_lr=config["head_lr"],
        logsigma_lr=config["logsigma_lr"],
        weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        max_grad_norm=config["max_grad_norm"],
        min_delta=config["min_delta"],
        alpha=config["alpha"],
        fingerprint=features.get("fingerprint", "uncached"),
        config=config,
        **objective,
    )
    identity["best_macro"] = result["best_macro"]
    identity["checkpoint_sha256"] = file_sha256(path / "best_head.pt")
    identity["predictions_sha256"] = file_sha256(path / "dev_predictions.csv")
    identity["log_variances"] = result.get("log_variances")
    identity["loss_weights"] = result.get("loss_weights")
    save_json(path / "reuse.json", identity)
    return result


def _same_identity(saved, identity):
    return all(saved.get(key) == value for key, value in identity.items())


def _matching_checkpoint(config, identity, destination):
    root = Path(config["run_dir"]).parent
    if not root.is_dir():
        return None
    destination = Path(destination).resolve()
    for marker in root.glob("**/reuse.json"):
        source = marker.parent.resolve()
        if source == destination:
            continue
        try:
            saved = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not _same_identity(saved, identity):
            continue
        if (source / "best_head.pt").is_file() and (source / "dev_predictions.csv").is_file():
            if saved.get("checkpoint_sha256") == file_sha256(source / "best_head.pt") and saved.get("predictions_sha256") == file_sha256(source / "dev_predictions.csv"):
                return source
    return None


def _load_reused_head(source, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "best_head.pt", destination / "best_head.pt")
    shutil.copy2(source / "dev_predictions.csv", destination / "dev_predictions.csv")
    for name in ("history.csv", "ccc_coverage.csv", "sampling.csv", "metrics.csv"):
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)
    saved = json.loads((source / "reuse.json").read_text(encoding="utf-8"))
    save_json(destination / "reuse.json", saved)
    frame = pd.read_csv(destination / "dev_predictions.csv")
    history = pd.read_csv(destination / "history.csv") if (destination / "history.csv").is_file() else None
    return {
        "best_macro": saved["best_macro"],
        "dev_raw": frame[["pred_v_raw", "pred_a_raw"]].to_numpy(dtype=np.float32),
        "log_variances": saved.get("log_variances"),
        "loss_weights": saved.get("loss_weights"),
        "history": history,
        "reused": True,
    }


def _seed_summary(records):
    frame = pd.DataFrame(records)
    score_key = "dev_macro_rmse" if "dev_macro_rmse" in frame.columns else "best_macro"
    scores = frame[score_key].astype(float)
    summary = {
        "seeds": int(len(frame)),
        "mean_rmse": float(scores.mean()),
        "std_rmse": float(scores.std(ddof=1)) if len(scores) > 1 else None,
    }
    skip = {"seed", "name", "grouping", "corrector", "fusion", "submission", "lambda", "objective"}
    for column in frame.columns:
        if column in skip or column == score_key or not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        values = frame[column].astype(float)
        summary[f"mean_{column}"] = float(values.mean())
        summary[f"std_{column}"] = float(values.std(ddof=1)) if len(values) > 1 else None
    return summary


def _official_check(data, config, frame, directory, macro):
    if config.get("mode") != "full":
        return
    from src.evaluation import score_prediction_dir
    if not data.get("evaluator_path"):
        raise RuntimeError("Official evaluator required in full mode.")
    export_split(data, frame, directory, split="dev")
    metrics, official = score_prediction_dir(data["bundles"], directory, data["evaluator_path"])
    if abs(float(macro) - official) > 1e-6:
        raise RuntimeError(f"Local macro {macro} != official {official}")
    pd.DataFrame(metrics).to_csv(Path(directory) / "official_metrics.csv", index=False)


def _metric_summary(table):
    return {f"macro_{column}": float(table[column].mean()) for column in ("rmse_v", "rmse_a", "mae_v", "mae_a", "ccc_v", "ccc_a", "pearson_v", "pearson_a", "signed_error_v", "signed_error_a", "std_ratio_v", "std_ratio_a", "gold_mean_v", "gold_mean_a", "pred_mean_v", "pred_mean_a", "gold_std_v", "gold_std_a", "pred_std_v", "pred_std_a")}


def _metrics_table(rows, predictions):
    table, macro = score_rows(rows, predictions)
    return table, float(macro)


def _write_variant(config, name, seed, result, test_rows, test_x, data=None):
    run_dir = Path(config["run_dir"]) / name / f"seed{seed}"
    table, macro = _metrics_table(result["dev_rows"], result["dev_raw"])
    table.to_csv(run_dir / "dev_metrics_extended.csv", index=False)
    payload = {
        "name": name,
        "seed": int(seed),
        "dev_macro_rmse": macro,
        "log_variances": result.get("log_variances"),
        "loss_weights": result.get("loss_weights"),
    }
    payload.update(_metric_summary(table))
    if data is not None:
        frame = prediction_frame(result["dev_rows"], result["dev_raw"], "H5", seed, result.get("fingerprint", "uncached"))
        _official_check(data, config, frame, run_dir / "official_dev", macro)
    history = result.get("history")
    if history is not None and len(history):
        last = history.iloc[-1]
        for key in ("ccc_penalty_v", "ccc_penalty_a", "ccc_groups_v", "ccc_groups_a", "ccc_seen_v", "ccc_seen_a"):
            if key in last and pd.notna(last[key]):
                payload[key] = float(last[key]) if "penalty" in key else int(last[key])
    if test_x is not None:
        from src.training import predict_from_checkpoint

        raw = predict_from_checkpoint(run_dir / "best_head.pt", test_x, test_rows, batch_size=config["batch_size"])
        frame = prediction_frame(test_rows, raw, "H5", seed, result.get("fingerprint", "uncached"))
        frame.to_csv(run_dir / "test_predictions.csv", index=False)
    save_json(run_dir / "variant.json", payload)
    return payload


def _export_zip(data, config, frame, name):
    """Write one competition ZIP. Synthetic and smoke never do."""
    if config.get("mode") != "full" or not config.get("export_submission"):
        return None
    from src.data import EXPECTED_TEST_ASPECTS, EXPECTED_TEST_RECORDS

    directory = Path(config["run_dir"]) / "submissions" / name / "files"
    checked = export_split(data, frame, directory, split="test")
    records = sum(item["records"] for item in checked)
    aspects = sum(item["aspects"] for item in checked)
    if len(checked) != 10 or records != EXPECTED_TEST_RECORDS or aspects != EXPECTED_TEST_ASPECTS:
        raise RuntimeError(f"{name} export has {len(checked)} files, {records} records and {aspects} aspects.")
    return str(write_submission_zip(directory, checked, Path(config["run_dir"]) / "submissions" / f"{name}.zip"))


def _require_test(config, test_rows, test_x):
    if config.get("mode") == "full" and not config.get("export_submission"):
        raise RuntimeError("Full ablation mode requires export_submission=True.")
    if config.get("export_submission") and (test_rows is None or test_x is None):
        raise RuntimeError(
            "Export is enabled, but test features were not cached before the encoder was released."
        )


def _test_arrays(data, features, config):
    cached = features.get("features") or {}
    if "test" in cached:
        return features["rows"]["test"], cached["test"]
    encoder = features.get("encoder")
    tokenizer = features.get("tokenizer")
    if encoder is None or tokenizer is None or "test" not in data.get("active_rows", {}):
        return None, None
    extracted = extract_features(
        data, config, splits=("test",), encoder=encoder, tokenizer=tokenizer, cache=True
    )
    features.setdefault("features", {})["test"] = extracted["features"]["test"]
    features.setdefault("rows", {})["test"] = data["active_rows"]["test"]
    if extracted.get("encodings"):
        features.setdefault("encodings", {}).update(extracted["encodings"])
    return data["active_rows"]["test"], extracted["features"]["test"]


def _record_experiment(config, name, variants):
    save_json(Path(config["run_dir"]) / name / "experiment_config.json", {
        **config, "seeds": ablation_seeds(config), "head": "H5",
        "encoder_frozen": True, "variants": variants,
    })


def run_loss_ablation(data, features, config):
    """MSE and LogSigma, with dataset-wise CCC added to LogSigma at the listed weights."""
    test_rows, test_x = _test_arrays(data, features, config)
    _require_test(config, test_rows, test_x)
    _record_experiment(config, "loss", LOSS_VARIANTS)
    rows = []
    for variant in LOSS_VARIANTS:
        seed_payloads = []
        for seed in ablation_seeds(config):
            result = _train_h5(
                features,
                config,
                Path(config["run_dir"]) / "loss" / variant["name"] / f"seed{seed}",
                seed,
                objective=variant["objective"],
                ccc_lambda_v=variant["ccc_lambda_v"],
                ccc_lambda_a=variant["ccc_lambda_a"],
            )
            result["dev_rows"] = features["rows"]["dev"]
            result["fingerprint"] = features.get("fingerprint", "uncached")
            payload = _write_variant(config, f"loss/{variant['name']}", seed, result, test_rows, test_x, data)
            if test_rows is not None and config.get("export_submission"):
                frame = pd.read_csv(Path(config["run_dir"]) / "loss" / variant["name"] / f"seed{seed}" / "test_predictions.csv")
                payload["submission"] = _export_zip(data, config, frame, f"loss_{variant['name']}_seed{seed}")
            save_json(Path(config["run_dir"]) / "loss" / variant["name"] / f"seed{seed}" / "variant.json", payload)
            seed_payloads.append(payload)
        summary = _seed_summary(seed_payloads)
        summary.update(variant)
        rows.append(summary)
    table = pd.DataFrame(rows)
    table.to_csv(Path(config["run_dir"]) / "loss" / "summary.csv", index=False)
    print(table.to_string(index=False))
    return table


def named_log_rows(values, grouping):
    from src.data import DATASET_ORDER

    array = np.asarray(values, dtype=float)
    if grouping == "global":
        array = array.reshape(1, 2)
        names = ["global"]
    elif grouping == "language":
        names = list(LANGUAGE_ORDER)
    else:
        names = list(DATASET_ORDER)
    rows = []
    for index, name in enumerate(names):
        for axis, axis_name in enumerate(("valence", "arousal")):
            log_value = float(array[index, axis])
            rows.append(
                {
                    "group": name,
                    "axis": axis_name,
                    "log_variance": log_value,
                    "weight": float(np.exp(-log_value)),
                }
            )
    return rows


def run_logsigma_ablation(data, features, config):
    """Global, language and dataset log-variances on an otherwise unchanged H5."""
    test_rows, test_x = _test_arrays(data, features, config)
    _require_test(config, test_rows, test_x)
    _record_experiment(config, "logsigma", LOGSIGMA_GROUPS)
    rows = []
    for grouping in LOGSIGMA_GROUPS:
        seed_payloads = []
        for seed in ablation_seeds(config):
            result = _train_h5(
                features,
                config,
                Path(config["run_dir"]) / "logsigma" / grouping / f"seed{seed}",
                seed,
                logsigma_groups=grouping,
            )
            result["dev_rows"] = features["rows"]["dev"]
            result["fingerprint"] = features.get("fingerprint", "uncached")
            payload = _write_variant(config, f"logsigma/{grouping}", seed, result, test_rows, test_x, data)
            save_json(
                Path(config["run_dir"]) / "logsigma" / grouping / f"seed{seed}" / "log_variances.json",
                {"grouping": grouping, "rows": named_log_rows(result["log_variances"], grouping)},
            )
            if test_rows is not None and config.get("export_submission"):
                frame = pd.read_csv(Path(config["run_dir"]) / "logsigma" / grouping / f"seed{seed}" / "test_predictions.csv")
                payload["submission"] = _export_zip(data, config, frame, f"logsigma_{grouping}_seed{seed}")
            save_json(Path(config["run_dir"]) / "logsigma" / grouping / f"seed{seed}" / "variant.json", payload)
            seed_payloads.append(payload)
        summary = _seed_summary(seed_payloads)
        summary["grouping"] = grouping
        summary["parameters"] = {"global": 2, "language": 12, "dataset": 20}[grouping]
        rows.append(summary)
    table = pd.DataFrame(rows)
    table.to_csv(Path(config["run_dir"]) / "logsigma" / "summary.csv", index=False)
    print(table.to_string(index=False))
    return table


def triplet_divergence(predictions):
    """Pairwise RU–UK, RU–TT and UK–TT disagreement, separately for each axis.

    `predictions` has shape [triples, 3, 2] in Russian, Ukrainian, Tatar order.
    """
    pairs = {"ru_uk": (0, 1), "ru_tt": (0, 2), "uk_tt": (1, 2)}
    report = {"triples": int(len(predictions))}
    if len(predictions) == 0:
        for name in pairs:
            for axis in ("v", "a"):
                report[f"{name}_sq_{axis}"] = None
                report[f"{name}_abs_{axis}"] = None
        return report
    for name, (left, right) in pairs.items():
        difference = predictions[:, left] - predictions[:, right]
        report[f"{name}_sq_v"] = float(np.mean(difference[:, 0] ** 2))
        report[f"{name}_sq_a"] = float(np.mean(difference[:, 1] ** 2))
        report[f"{name}_abs_v"] = float(np.mean(np.abs(difference[:, 0])))
        report[f"{name}_abs_a"] = float(np.mean(np.abs(difference[:, 1])))
    return report


def parallel_dev_groups(rows):
    """Structural RU/UK/TT triples in one split. Gold labels are not consulted."""
    buckets = {}
    for index, row in enumerate(rows):
        if row["language"] not in {"rus", "ukr", "tat"} or row["domain"] != "restaurant":
            continue
        buckets.setdefault((row["sample_id"], row["source_index"]), {})[row["language"]] = index
    groups = []
    for languages in buckets.values():
        if {"rus", "ukr", "tat"} <= set(languages):
            groups.append((languages["rus"], languages["ukr"], languages["tat"]))
    return groups


def _predict_triplets(head_path, features, rows, triplets, batch_size):
    from src.training import predict_from_checkpoint

    raw = predict_from_checkpoint(head_path, features, rows, batch_size=batch_size)
    stacked = np.stack([raw[list(triplet)] for triplet in triplets], axis=0)
    return stacked


def run_consistency_experiment(data, features, config):
    """Global LogSigma against the same loss plus λ=0.1 on verified RU/UK/TT triples."""
    triplets = features.get("triplets") or data.get("triplets") or []
    if not triplets:
        raise RuntimeError("Consistency needs structurally verified training triplets.")
    test_rows, test_x = _test_arrays(data, features, config)
    _require_test(config, test_rows, test_x)
    _record_experiment(config, "consistency", (0.0, 0.1))
    rows = []
    for lam in (0.0, 0.1):
        seed_scores = []
        for seed in ablation_seeds(config):
            result = _train_h5(
                features,
                config,
                Path(config["run_dir"]) / "consistency" / f"lambda_{lam}" / f"seed{seed}",
                seed,
                triplets=triplets,
                lambda_cl=lam,
                consistency_passes=True,
                triplets_per_step=config["triplets_per_step"],
            )
            checkpoint = Path(config["run_dir"]) / "consistency" / f"lambda_{lam}" / f"seed{seed}" / "best_head.pt"
            train_div = triplet_divergence(
                _predict_triplets(checkpoint, features["features"]["train"], features["rows"]["train"], triplets, config["batch_size"])
            )
            dev_groups = parallel_dev_groups(features["rows"]["dev"])
            dev_div = triplet_divergence(
                _predict_triplets(checkpoint, features["features"]["dev"], features["rows"]["dev"], dev_groups, config["batch_size"])
                if dev_groups else np.zeros((0, 3, 2))
            )
            table, macro = _metrics_table(features["rows"]["dev"], result["dev_raw"])
            table.to_csv(checkpoint.parent / "dev_metrics_extended.csv", index=False)
            record = {
                "lambda": lam,
                "seed": int(seed),
                "dev_macro_rmse": macro,
                **{f"train_{key}": value for key, value in train_div.items()},
                **{f"dev_{key}": value for key, value in dev_div.items()},
            }
            record.update(_metric_summary(table))
            _official_check(data, config, prediction_frame(features["rows"]["dev"], result["dev_raw"], "H5", seed, features.get("fingerprint", "uncached")), checkpoint.parent / "official_dev", macro)
            save_json(checkpoint.parent / "divergence.json", record)
            if test_x is not None:
                from src.training import predict_from_checkpoint

                raw = predict_from_checkpoint(checkpoint, test_x, test_rows, batch_size=config["batch_size"])
                frame = prediction_frame(test_rows, raw, "H5", seed, features.get("fingerprint", "uncached"))
                frame.to_csv(checkpoint.parent / "test_predictions.csv", index=False)
                if config.get("export_submission"):
                    record["submission"] = _export_zip(data, config, frame, f"consistency_lambda_{lam}_seed{seed}")
            seed_scores.append(record)
        summary = _seed_summary(seed_scores)
        summary["lambda"] = lam
        rows.append(summary)
    table = pd.DataFrame(rows)
    table.to_csv(Path(config["run_dir"]) / "consistency" / "summary.csv", index=False)
    print(table.to_string(index=False))
    return table


def _save_corrector(directory, name, payload, predictor=None):
    import pickle

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    schema = {"name": name, "eta": None if payload is None else payload.get("eta", 0.0), "predictor": predictor}
    if payload is None or name == "raw":
        schema["kind"] = "raw"
    elif "by_dataset" in payload:
        schema["kind"] = "bias"
        schema["model"] = payload
    elif "iterations" in payload:
        schema["kind"] = "catboost"
        schema["iterations"] = payload["iterations"]
        schema["numeric"] = payload["numeric"]
        schema["categorical"] = payload["categorical"]
        schema["eta"] = payload.get("eta", 0.0)
        for axis, model in enumerate(payload["models"]):
            model.save_model(str(directory / f"axis{axis}.cbm"))
    elif "design" in payload:
        schema["kind"] = "tabular"
        schema["numeric"] = payload.get("numeric")
        schema["categorical"] = payload.get("categorical")
        schema["eta"] = payload.get("eta", 0.0)
        with (directory / "models.pkl").open("wb") as handle:
            pickle.dump({"models": payload["models"], "design": payload["design"]}, handle)
    save_json(directory / "schema.json", schema)


def load_corrector(directory, expected_predictor=None):
    """Reload artifacts created by this run; only load trusted local pickle files."""
    import pickle
    directory = Path(directory)
    schema = json.loads((directory / "schema.json").read_text())
    if expected_predictor is not None and schema.get("predictor") != expected_predictor:
        raise RuntimeError("Corrector predictor provenance mismatch.")
    kind = schema["kind"]
    if kind == "raw":
        payload = None
    elif kind == "bias":
        payload = schema["model"]
    elif kind == "catboost":
        from catboost import CatBoostRegressor
        models = []
        for axis in range(2):
            model = CatBoostRegressor()
            model.load_model(str(directory / f"axis{axis}.cbm"))
            models.append(model)
        payload = {**schema, "models": models}
    elif kind == "tabular":
        with (directory / "models.pkl").open("rb") as handle:
            payload = {**schema, **pickle.load(handle)}
    else:
        raise ValueError(f"Unknown corrector kind {kind}")
    return payload, {"corrector": schema["name"], "eta": schema.get("eta") or 0.0}


def run_correction_experiment(data, features, config):
    """Grouped OOF residuals for H5, then bias, ridge, forest and CatBoost.

    Fold-local early stopping uses the same H5 objective, maximum epochs and patience.
    Outer labels are not used in training. About 20% of OOF rows choose eta.
    Candidates are refitted on all OOF rows, then applied to dev and test.
    Eta 0 keeps the raw output. Meta-validation scores are selection scores,
    not independent estimates of a nested stacking pipeline.
    """
    from src.correction import _attach_surface, _model_frame, apply_correction, grouped_validation_split, catboost_available, refit_correctors, available_schemas
    if not catboost_available():
        raise ImportError("Install catboost before starting OOF.")
    from src.training import predict_from_checkpoint

    if config.get("mode") == "full" and data["folds"]["fold"].nunique() != 5:
        raise RuntimeError("Full residual learning requires five grouped OOF folds.")
    test_rows, test_x = _test_arrays(data, features, config)
    _require_test(config, test_rows, test_x)
    _record_experiment(config, "correction", ("raw", "bias", "ridge", "forest", "catboost_CB1", "catboost_CB2"))
    frames = []
    dev_rows = []
    Path(config["run_dir"], "correction").mkdir(parents=True, exist_ok=True)
    for seed in ablation_seeds(config):
        trained = _train_h5(
            features,
            config,
            Path(config["run_dir"]) / "correction_base" / f"seed{seed}",
            seed,
        )
        fold_config = dict(config)
        fold_config["run_dir"] = Path(config["run_dir"]) / "correction_oof" / f"seed{seed}"
        fold_config["oof_epochs"] = int(config["epochs"])
        fold_config["oof_split_seed"] = int(config["oof_seed"])
        fold_config["oof_seed"] = int(seed)
        fold_config["oof_inner_early_stop"] = True
        oof_features = dict(features)
        oof_features["folds"] = data["folds"]
        oof = run_grouped_oof(oof_features, {"selected": ["H5"], "config": fold_config}, fold_config)
        if features.get("encodings"):
            oof = _attach_surface(oof, features["rows"]["train"], features["encodings"].get("train"))
        if config["mode"] == "full" and "CB2" not in available_schemas(oof):
            raise RuntimeError("CB2 needs complete tokenization features on OOF rows.")
        holdout = grouped_validation_split(oof, fraction=0.2, seed=int(config["correction"]["seed"]))
        valid = oof[oof["group_id"].isin(holdout)].copy()
        train = oof[~oof["group_id"].isin(holdout)].copy()
        if set(train["group_id"]) & set(valid["group_id"]):
            raise RuntimeError("The correction split put one connected group on both sides.")
        seed_dir = Path(config["run_dir"]) / "correction" / f"seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        oof[["row_key", "group_id", "fold", "dataset"]].assign(partition=np.where(oof.group_id.isin(holdout), "meta_valid", "meta_train")).to_csv(seed_dir / "meta_split.csv", index=False)
        local_config = {**config, "correction": {**config["correction"], "split_manifest_dir": seed_dir}}
        report, chosen, fitted = compare_h5_correctors(train, valid, local_config)
        report.insert(0, "seed", int(seed))
        report.to_csv(seed_dir / "metrics.csv", index=False)
        fitted = refit_correctors(oof, fitted, local_config)
        predictor = {"seed": int(seed), "head": "H5", "cache_fingerprint": features.get("fingerprint"), "checkpoint_sha256": file_sha256(Path(config["run_dir"]) / "correction_base" / f"seed{seed}" / "best_head.pt")}
        for name, payload in fitted.items():
            if payload is not None:
                payload["eta"] = float(report.loc[report.corrector == name, "eta"].iloc[0])
            _save_corrector(seed_dir / name, name, payload, predictor)
        dev_frame = _model_frame(prediction_frame(
            features["rows"]["dev"], trained["dev_raw"], "H5", seed, features.get("fingerprint", "uncached")
        ))
        if features.get("encodings"):
            dev_frame = _attach_surface(dev_frame, features["rows"]["dev"], features["encodings"].get("dev"))
        test_frame = None
        if test_x is not None:
            raw_test = predict_from_checkpoint(
                Path(config["run_dir"]) / "correction_base" / f"seed{seed}" / "best_head.pt",
                test_x,
                test_rows,
                batch_size=config["batch_size"],
            )
            test_frame = _model_frame(prediction_frame(test_rows, raw_test, "H5", seed, features.get("fingerprint", "uncached")))
            if features.get("encodings") and "test" in features["encodings"]:
                test_frame = _attach_surface(test_frame, test_rows, features["encodings"]["test"])
        eta_of = dict(zip(report["corrector"], report["eta"])) if "eta" in report.columns else {}
        for name in fitted:
            eta = 0.0 if name == "raw" else float(eta_of.get(name, fitted[name].get("eta", 0.0) if fitted[name] else 0.0))
            chosen_row = {"corrector": name, "eta": eta}
            corrected_dev = apply_correction(dev_frame, fitted, chosen_row)
            loaded, loaded_choice = load_corrector(seed_dir / name, predictor)
            reloaded = apply_correction(dev_frame, {name: loaded}, loaded_choice)
            np.testing.assert_allclose(reloaded[["pred_v_corrected", "pred_a_corrected"]], corrected_dev[["pred_v_corrected", "pred_a_corrected"]], rtol=0, atol=1e-8)
            _table, macro = score_rows(features["rows"]["dev"], corrected_dev[["pred_v_corrected", "pred_a_corrected"]].to_numpy())
            corrected_dev.to_csv(seed_dir / f"{name}_dev.csv", index=False)
            _table.to_csv(seed_dir / f"{name}_dev_metrics.csv", index=False)
            dev_rows.append({"seed": int(seed), "corrector": name, "eta": eta, "dev_rmse": macro, "fit_on_dev": False, **_metric_summary(_table)})
            official_frame = corrected_dev.copy()
            official_frame[["pred_v_raw", "pred_a_raw"]] = corrected_dev[["pred_v_corrected", "pred_a_corrected"]].to_numpy()
            _official_check(data, config, official_frame, seed_dir / name / "official_dev", macro)
            if test_frame is not None:
                corrected_test = apply_correction(test_frame, fitted, chosen_row)
                submission_frame = test_frame.copy()
                submission_frame["pred_v_raw"] = corrected_test["pred_v_corrected"]
                submission_frame["pred_a_raw"] = corrected_test["pred_a_corrected"]
                corrected_test.to_csv(seed_dir / f"{name}_test.csv", index=False)
                _export_zip(data, config, submission_frame, f"correction_{name}_seed{seed}")
        frames.append(report)
        save_json(seed_dir / "chosen.json", chosen)
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(Path(config["run_dir"]) / "correction" / "summary.csv", index=False)
    dev_table = pd.DataFrame(dev_rows)
    dev_table.to_csv(Path(config["run_dir"]) / "correction" / "dev_summary.csv", index=False)
    pd.DataFrame([{**_seed_summary(part.rename(columns={"dev_rmse": "dev_macro_rmse"}).to_dict("records")), "corrector": name} for name, part in dev_table.groupby("corrector")]).to_csv(Path(config["run_dir"]) / "correction" / "dev_mean_std.csv", index=False)
    print(table.to_string(index=False))
    return table


def run_translation_experiment(data, features, config):
    """Inference-only fusion. H5 is trained on the original text; NLLB is frozen.

    Translations and translated features are computed once, then reused for every seed and fusion.
    """
    from src.training import predict_from_checkpoint

    test_rows, test_x = _test_arrays(data, features, config)
    _require_test(config, test_rows, test_x)
    _record_experiment(config, "translation", FUSION_MODES)
    translator = build_translator(config)
    dev_translated, cache, dev_report = translate_rows(features["rows"]["dev"], translator)
    if any(left["row_key"] != right["row_key"] for left, right in zip(features["rows"]["dev"], dev_translated)):
        raise RuntimeError("Translation dropped the original row identity.")
    if config["mode"] != "synthetic" and not dev_report["translated"]:
        raise RuntimeError("No dev translation passed alignment validation; inspect translator output.")
    translated_rows = {"dev": dev_translated}
    test_translated = None
    if test_rows is not None:
        test_translated, cache, test_report = translate_rows(test_rows, translator, cache)
        translated_rows["test"] = test_translated
    else:
        test_report = {}
    provenance = getattr(translator, "provenance", lambda: {"model": translator.name, "revision": translator.revision})()
    del translator
    gc.collect()
    release_cached_memory()
    translated = _translated_matrices(config, translated_rows, features.get("tokenizer"), features.get("encoder"))
    dev_features = translated["dev"]
    test_features = translated.get("test")
    # Fallback and unaffected languages must retain the exact native features.
    for native_rows, new_rows, original, matrix in ((features["rows"]["dev"], dev_translated, features["features"]["dev"], dev_features), (test_rows, test_translated, test_x, test_features)):
        if native_rows is None:
            continue
        unchanged = np.array([a["language"] == b["language"] for a, b in zip(native_rows, new_rows)])
        matrix[unchanged] = original[unchanged]
    translation_dir = Path(config["run_dir"]) / "translation"
    translation_dir.mkdir(parents=True, exist_ok=True)
    np.save(translation_dir / "dev_features.npy", dev_features)
    if test_features is not None:
        np.save(Path(config["run_dir"]) / "translation" / "test_features.npy", test_features)
    provenance = {**provenance, "directions": DIRECTIONS}
    save_translation_cache(Path(config["run_dir"]) / "translation" / "cache.jsonl", cache, provenance)
    save_json(Path(config["run_dir"]) / "translation" / "provenance.json", {**provenance, "dev": dev_report, "test": test_report})
    rows = []
    for seed in ablation_seeds(config):
        trained = _train_h5(features, config, Path(config["run_dir"]) / "translation" / "native" / f"seed{seed}", seed)
        checkpoint = Path(config["run_dir"]) / "translation" / "native" / f"seed{seed}" / "best_head.pt"
        native = trained["dev_raw"]
        translated = predict_from_checkpoint(checkpoint, dev_features, dev_translated, batch_size=config["batch_size"])
        unchanged_dev = np.array([a["language"] == b["language"] for a, b in zip(features["rows"]["dev"], dev_translated)])
        translated[unchanged_dev] = native[unchanged_dev]
        native_test = translated_test = None
        if test_x is not None:
            native_test = predict_from_checkpoint(checkpoint, test_x, test_rows, batch_size=config["batch_size"])
            translated_test = predict_from_checkpoint(checkpoint, test_features, test_translated, batch_size=config["batch_size"])
            unchanged_test = np.array([a["language"] == b["language"] for a, b in zip(test_rows, test_translated)])
            translated_test[unchanged_test] = native_test[unchanged_test]
        for mode in FUSION_MODES:
            fused = fuse_predictions(native, translated, mode)
            _table, macro = score_rows(features["rows"]["dev"], fused)
            record = {"seed": int(seed), "fusion": mode, "dev_macro_rmse": macro, **_metric_summary(_table), **{f"dev_{key}": value for key, value in dev_report.items() if isinstance(value, (int, float))}}
            destination = Path(config["run_dir"]) / "translation" / mode
            destination.mkdir(parents=True, exist_ok=True)
            frame = prediction_frame(features["rows"]["dev"], fused, "H5", seed, features.get("fingerprint", "uncached"))
            frame.to_csv(destination / f"seed{seed}_dev.csv", index=False)
            _table.to_csv(destination / f"seed{seed}_dev_metrics.csv", index=False)
            _official_check(data, config, frame, destination / f"seed{seed}_official_dev", macro)
            if native_test is not None:
                frame = prediction_frame(
                    test_rows,
                    fuse_predictions(native_test, translated_test, mode),
                    "H5",
                    seed,
                    features.get("fingerprint", "uncached"),
                )
                destination = Path(config["run_dir"]) / "translation" / mode
                destination.mkdir(parents=True, exist_ok=True)
                frame.to_csv(destination / f"seed{seed}_test.csv", index=False)
                record["submission"] = _export_zip(data, config, frame, f"translation_{mode}_seed{seed}")
            rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(Path(config["run_dir"]) / "translation" / "summary.csv", index=False)
    pd.DataFrame([{**_seed_summary(part.to_dict("records")), "fusion": name} for name, part in table.groupby("fusion")]).to_csv(Path(config["run_dir"]) / "translation" / "mean_std.csv", index=False)
    print(table.to_string(index=False))
    return table


def _translated_matrices(config, rows_by_split, tokenizer, encoder):
    """Encode translated rows once. A released encoder is loaded again for this pass only."""
    from src.encoder import build_encoder
    from src.utils import release_cached_memory

    borrowed = encoder is None or tokenizer is None
    if borrowed:
        tokenizer, encoder, _provenance = build_encoder(config)
    try:
        extracted = extract_features(
            {"config": config, "active_rows": rows_by_split, "provenance": {}},
            config,
            splits=tuple(rows_by_split),
            encoder=encoder,
            tokenizer=tokenizer,
            cache=False,
        )
        return extracted["features"]
    finally:
        if borrowed:
            del encoder
            release_cached_memory()
