"""Residual correction. Gold is a training target and is not a model input."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import surface_frame
from src.evaluation import score_frame

CB1_NUMERIC = ["pred_v", "pred_a"]
CB1_CATEGORICAL = ["language", "dataset", "domain"]
CB2_NUMERIC = CB1_NUMERIC + [
    "char_len",
    "word_len",
    "token_count",
    "aspect_token_count",
    "sentence_token_count",
    "fragmentation",
    "aspect_occurrences",
    "punctuation",
    "aspects_in_record",
    "truncated",
]
MISSING = "__MISSING__"
FORBIDDEN = {
    "gold_v",
    "gold_a",
    "residual_v",
    "residual_a",
    "row_key",
    "sample_id",
    "fold",
    "source_index",
    "group_id",
    "aspect",
    "cache_fingerprint",
    "head",
    "seed",
    "split",
}


def _model_frame(frame):
    """Canonical predictions use pred_*_raw. The corrector sees those values as pred_v and pred_a."""
    renamed = frame.copy()
    for column in CB1_CATEGORICAL:
        renamed[column] = renamed[column].fillna(MISSING).astype(str)
    renamed["pred_v"] = renamed["pred_v_raw"]
    renamed["pred_a"] = renamed["pred_a_raw"]
    return renamed


class TabularDesign:
    def __init__(self, numeric, categorical):
        overlap = set(numeric + categorical) & FORBIDDEN
        if overlap:
            raise RuntimeError(f"Residual features include forbidden columns: {sorted(overlap)}")
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    def _numbers(self, frame):
        # Non-whitespace languages have no word-fragmentation ratio. Linear models need a number.
        return frame[self.numeric].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    def fit(self, frame):
        numbers = self.scaler.fit_transform(self._numbers(frame))
        categories = self.encoder.fit_transform(self._categories(frame))
        return np.hstack([numbers, categories])

    def transform(self, frame):
        numbers = self.scaler.transform(self._numbers(frame))
        categories = self.encoder.transform(self._categories(frame))
        return np.hstack([numbers, categories])

    def _categories(self, frame):
        return frame[self.categorical].fillna(MISSING).astype(str)

    def schema(self):
        return {"numeric": self.numeric, "categorical": self.categorical, "missing_token": MISSING}


def fit_bias(residual, datasets, shrink):
    residual = np.asarray(residual, dtype=float)
    global_mean = residual.mean(axis=0)
    by_dataset = {}
    for dataset in pd.unique(datasets):
        mask = np.asarray(datasets) == dataset
        count = int(mask.sum())
        weight = count / (count + float(shrink))
        by_dataset[str(dataset)] = weight * residual[mask].mean(axis=0) + (1.0 - weight) * global_mean
    return {"global_mean": global_mean.tolist(), "by_dataset": {key: value.tolist() for key, value in by_dataset.items()}}


def apply_bias(model, datasets):
    rows = [model["by_dataset"].get(str(dataset), model["global_mean"]) for dataset in datasets]
    return np.vstack(rows)


def _fit_axis_models(train_x, train_y, kind, config):
    models = []
    for axis in range(2):
        if kind == "ridge":
            model = Ridge(alpha=float(config["ridge_alpha"]))
        elif kind == "forest":
            model = RandomForestRegressor(
                n_estimators=int(config["forest_trees"]),
                max_depth=int(config["forest_depth"]),
                min_samples_leaf=int(config["forest_min_leaf"]),
                random_state=int(config["seed"]),
                n_jobs=1,
            )
        else:
            raise KeyError(kind)
        model.fit(train_x, train_y[:, axis])
        models.append(model)
    return models


def _predict_axes(models, values):
    return np.column_stack([model.predict(values) for model in models])


def _split_groups(frame, valid_fraction, seed):
    groups = frame["group_id"].drop_duplicates().to_numpy().copy()
    generator = np.random.default_rng(seed)
    generator.shuffle(groups)
    count = max(1, int(round(len(groups) * valid_fraction)))
    valid_groups = set(groups[:count])
    if len(valid_groups) == len(set(groups)):
        valid_groups = {groups[0]}
    valid = frame[frame["group_id"].isin(valid_groups)]
    train = frame[~frame["group_id"].isin(valid_groups)]
    if train.empty or valid.empty:
        raise RuntimeError("Group split left an empty side.")
    return train, valid


def dataset_balanced_weights(datasets):
    """Equal total weight per dataset, then scaled so the mean weight is 1."""
    counts = pd.Series(list(datasets)).value_counts()
    weights = np.array([1.0 / float(counts[dataset]) for dataset in datasets], dtype=float)
    return weights / float(weights.mean())


def catboost_available():
    try:
        import catboost  # noqa: F401
    except ImportError:
        return False
    return True


def grouped_validation_split(frame, fraction=0.2, seed=42):
    """Hold out whole connected groups, about `fraction` of the rows.

    A group is never split, so a sentence, a duplicate text and a parallel
    RU/UK/TT record stay on one side. Both sides keep every dataset when the
    groups allow it.
    """
    if not 0 < fraction < 1 or frame["group_id"].isna().any():
        raise ValueError("Invalid grouped validation inputs.")
    grouped = [(gid, len(part), set(part.dataset.astype(str))) for gid, part in frame.groupby("group_id", sort=False)]
    generator = np.random.default_rng(seed)
    generator.shuffle(grouped)
    datasets = set(frame.dataset.astype(str))
    remaining = {d: sum(d in touched for _, _, touched in grouped) for d in datasets}
    if any(n < 2 for n in remaining.values()):
        raise RuntimeError("Every dataset needs at least two connected groups for validation.")
    target = max(1, round(float(fraction) * len(frame)))
    chosen, covered = set(), set()
    used = 0

    def take(gid, count, touched):
        nonlocal used
        chosen.add(gid)
        covered.update(touched)
        used += count
        for d in touched:
            remaining[d] -= 1

    # Cover all datasets first, favoring rare datasets and smaller groups.
    for d in sorted(datasets, key=lambda x: (remaining[x], x)):
        if d in covered:
            continue
        eligible = [(gid, count, touched) for gid, count, touched in grouped
                    if gid not in chosen and d in touched and all(remaining[t] > 1 for t in touched)]
        if not eligible:
            raise RuntimeError("Cannot preserve dataset coverage on both sides of grouped validation.")
        take(*min(eligible, key=lambda item: (-len(item[2] - covered), item[1])))
    # Fill approximately the requested row budget without removing a dataset from train.
    for gid, count, touched in grouped:
        if used >= target:
            break
        if gid not in chosen and all(remaining[d] > 1 for d in touched):
            take(gid, count, touched)
    if not chosen or covered != datasets:
        raise RuntimeError("Could not build grouped validation split.")
    return chosen


def _weight_lookup(frame, sample_weight):
    if sample_weight is None:
        return None
    return dict(zip(frame.index, np.asarray(sample_weight, dtype=float)))


def _pool(frame, numeric, categorical, target, lookup):
    from catboost import Pool

    weight = None if lookup is None else [lookup[idx] for idx in frame.index]
    return Pool(frame[numeric + categorical], frame[target], cat_features=categorical, weight=weight)


def fit_catboost(train, numeric, categorical, config, sample_weight=None):
    from catboost import CatBoostRegressor

    holdout = grouped_validation_split(train, 0.25, int(config["seed"]) + 17)
    inner_train = train[~train.group_id.isin(holdout)]
    inner_valid = train[train.group_id.isin(holdout)]
    if config.get("split_manifest_dir"):
        directory = Path(config["split_manifest_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        train[["row_key", "group_id", "dataset"]].assign(partition=np.where(train.group_id.isin(holdout), "inner_valid", "inner_train")).to_csv(directory / "catboost_inner_split.csv", index=False)
    train_lookup = _weight_lookup(inner_train, None if sample_weight is None else dataset_balanced_weights(inner_train.dataset))
    valid_lookup = _weight_lookup(inner_valid, None if sample_weight is None else dataset_balanced_weights(inner_valid.dataset))
    models, iterations = [], []
    for target in ("residual_v", "residual_a"):
        probe = CatBoostRegressor(
            loss_function="RMSE",
            depth=int(config["catboost_depth"]),
            iterations=int(config["catboost_iterations"]),
            learning_rate=float(config["catboost_lr"]),
            l2_leaf_reg=float(config["catboost_l2"]),
            random_seed=int(config["seed"]),
            verbose=False,
            allow_writing_files=False,
            thread_count=int(config["thread_count"]),
        )
        probe.fit(
            _pool(inner_train, numeric, categorical, target, train_lookup),
            eval_set=_pool(inner_valid, numeric, categorical, target, valid_lookup),
            early_stopping_rounds=int(config["early_stopping_rounds"]),
        )
        best = probe.get_best_iteration()
        trees = max(1, int(probe.tree_count_ if best is None else best + 1))
        model = CatBoostRegressor(
            loss_function="RMSE",
            depth=int(config["catboost_depth"]),
            iterations=trees,
            learning_rate=float(config["catboost_lr"]),
            l2_leaf_reg=float(config["catboost_l2"]),
            random_seed=int(config["seed"]),
            verbose=False,
            allow_writing_files=False,
            thread_count=int(config["thread_count"]),
        )
        model.fit(
            train[numeric + categorical],
            train[target],
            cat_features=categorical,
            sample_weight=None if sample_weight is None else np.asarray(sample_weight, dtype=float),
        )
        models.append(model)
        iterations.append(trees)
    return models, iterations


def available_schemas(frame):
    schemas = {"CB1": (CB1_NUMERIC, CB1_CATEGORICAL)}
    if all(column in frame.columns for column in CB2_NUMERIC) and frame[["token_count", "aspect_token_count", "sentence_token_count"]].notna().all().all():
        schemas["CB2"] = (CB2_NUMERIC, CB1_CATEGORICAL)
    return schemas


def _score_predictions(frame, prediction):
    scored = frame.copy()
    scored["pred_v_raw"] = prediction[:, 0]
    scored["pred_a_raw"] = prediction[:, 1]
    return score_frame(scored)[1]


def select_eta(frame, correction, grid):
    prediction = frame[["pred_v_raw", "pred_a_raw"]].to_numpy(dtype=float)
    base = _score_predictions(frame, prediction)
    best_eta, best_score = 0.0, base
    for eta in grid:
        corrected = np.clip(prediction + float(eta) * np.asarray(correction), 1.0, 9.0)
        score = _score_predictions(frame, corrected)
        if score < best_score:
            best_eta, best_score = float(eta), score
    return best_eta, best_score, base


def holdout_groups(frame):
    """Compatibility wrapper for the coverage-aware grouped split."""
    return grouped_validation_split(frame, fraction=0.2, seed=42)


def _attach_surface(frame, rows, encodings=None):
    if rows is None:
        return frame
    index_of = {}
    unique_rows = []
    for index, row in enumerate(rows):
        if row["row_key"] not in index_of:
            index_of[row["row_key"]] = index
            unique_rows.append(row)
    ordered_encodings = None
    if encodings is not None:
        ordered_encodings = [encodings[index_of[row["row_key"]]] for row in unique_rows]
    surface = surface_frame(unique_rows, ordered_encodings)
    extra = [column for column in surface.columns if column != "row_key"]
    return frame.drop(columns=[column for column in extra if column in frame.columns], errors="ignore").merge(
        surface, on="row_key", how="left"
    )


def compare_correctors(train, valid, config):
    residual = train[["residual_v", "residual_a"]].to_numpy(dtype=float)
    rows = []
    fitted = {}
    bias = fit_bias(residual, train["dataset"], config["shrink"])
    candidates = {"bias": apply_bias(bias, valid["dataset"])}
    fitted["bias"] = bias
    for schema_name, (numeric, categorical) in available_schemas(train).items():
        design = TabularDesign(numeric, categorical)
        train_x = design.fit(train)
        valid_x = design.transform(valid)
        for kind in ("ridge", "forest"):
            models = _fit_axis_models(train_x, residual, kind, config)
            name = f"{kind}_{schema_name}"
            candidates[name] = _predict_axes(models, valid_x)
            fitted[name] = {"models": models, "design": design}
        try:
            cat_models, iterations = fit_catboost(train, numeric, categorical, config)
        except ModuleNotFoundError:
            rows.append({"corrector": f"catboost_{schema_name}", "status": "not_installed"})
            continue
        name = f"catboost_{schema_name}"
        frame = valid[numeric + categorical].copy()
        for column in categorical:
            frame[column] = frame[column].fillna(MISSING).astype(str)
        candidates[name] = np.column_stack([model.predict(frame[numeric + categorical]) for model in cat_models])
        fitted[name] = {"models": cat_models, "iterations": iterations, "numeric": numeric, "categorical": categorical}
    for name, correction in candidates.items():
        eta, score, base = select_eta(valid, correction, config["eta"])
        rows.append(
            {
                "corrector": name,
                "eta": eta,
                "holdout_rmse": score,
                "raw_rmse": base,
                "improved": bool(eta > 0 and score < base),
                "status": "fallback_raw" if eta == 0 else "selected_eta",
            }
        )
    report = pd.DataFrame(rows).sort_values(["holdout_rmse", "corrector"], na_position="last")
    usable = report[report["status"] != "not_installed"]
    chosen = usable.iloc[0].to_dict() if not usable.empty else {"corrector": "raw", "eta": 0.0}
    if not chosen.get("improved", False):
        chosen = {
            "corrector": "raw",
            "eta": 0.0,
            "status": "fallback_raw",
            "holdout_rmse": float(usable["raw_rmse"].iloc[0]) if not usable.empty else None,
        }
    return report, chosen, fitted


def apply_correction(frame, fitted, chosen):
    prediction = frame[["pred_v_raw", "pred_a_raw"]].to_numpy(dtype=float)
    name = chosen["corrector"]
    frame = _model_frame(frame)
    if name == "raw" or float(chosen.get("eta", 0.0)) == 0.0:
        corrected = prediction.copy()
    else:
        payload = fitted[name]
        if name == "bias":
            residual = apply_bias(payload, frame["dataset"])
        elif name.startswith("catboost"):
            model_frame = frame.copy()
            for column in payload["categorical"]:
                model_frame[column] = model_frame[column].fillna(MISSING).astype(str)
            columns = payload["numeric"] + payload["categorical"]
            residual = np.column_stack([model.predict(model_frame[columns]) for model in payload["models"]])
        else:
            residual = _predict_axes(payload["models"], payload["design"].transform(frame))
        corrected = np.clip(prediction + float(chosen["eta"]) * residual, 1.0, 9.0)
    output = frame.copy()
    output["pred_v_corrected"] = corrected[:, 0]
    output["pred_a_corrected"] = corrected[:, 1]
    return output


def _shift_table(train, dev):
    left = train.groupby("dataset")[["pred_v_raw", "pred_a_raw"]].mean().add_prefix("oof_")
    right = dev.groupby("dataset")[["pred_v_raw", "pred_a_raw"]].mean().add_prefix("dev_")
    return left.join(right, how="outer").reset_index()


def run_correction(oof, config, dev_predictions=None, features=None):
    """Fit on OOF groups, choose eta on a group holdout, then score development predictions if given.

    Development rows are never used to fit the corrector or to choose eta.
    """
    correction = config["correction"]
    out_dir = Path(config["run_dir"]) / "correction"
    out_dir.mkdir(parents=True, exist_ok=False)
    if features is not None:
        oof = _attach_surface(oof, features["rows"]["train"], features["encodings"].get("train"))
    reports = []
    applied = []
    for head, part in oof.groupby("head", sort=False):
        if part["seed"].nunique() != 1:
            raise RuntimeError("Legacy correction accepts one seed per head. Use run_correction_experiment for two seeds.")
        model_rows = _model_frame(part)
        holdout = holdout_groups(model_rows)
        valid = model_rows[model_rows["group_id"].isin(holdout)].copy()
        train = model_rows[~model_rows["group_id"].isin(holdout)].copy()
        if set(train["group_id"]) & set(valid["group_id"]):
            raise RuntimeError("Correction holdout shares a group with its training rows.")
        report, chosen, fitted = compare_correctors(train, valid, correction)
        report.insert(0, "head", head)
        reports.append(report)
        schema = {
            "head": head,
            "chosen": {key: value for key, value in chosen.items() if key != "models"},
            "forbidden_excluded": sorted(FORBIDDEN),
            "rows_train": int(len(train)),
            "rows_valid": int(len(valid)),
            "holdout_groups": [str(value) for value in sorted(holdout, key=str)],
        }
        (out_dir / f"{head}_feature_schema.json").write_text(json.dumps(schema, indent=2, default=str) + "\n", encoding="utf-8")
        for name, payload in fitted.items():
            if name.startswith("catboost") and "models" in payload:
                for axis, model in enumerate(payload["models"]):
                    model.save_model(str(out_dir / f"{head}_{name}_axis{axis}.cbm"))
        if dev_predictions is not None:
            dev = dev_predictions[(dev_predictions["head"] == head) & (dev_predictions["seed"] == int(config["oof_seed"]))].copy()
            if dev.empty:
                continue
            if features is not None:
                dev = _attach_surface(dev, features["rows"]["dev"], features["encodings"].get("dev"))
            dev = _model_frame(dev)
            corrected = apply_correction(dev, fitted, chosen)
            _table, macro = score_frame(corrected, ("pred_v_corrected", "pred_a_corrected"))
            _raw_table, raw_macro = score_frame(dev)
            applied.append(
                {
                    "head": head,
                    "corrector": chosen["corrector"],
                    "eta": chosen.get("eta", 0.0),
                    "dev_raw_rmse": raw_macro,
                    "dev_corrected_rmse": macro,
                    "fit_on_dev": False,
                }
            )
            corrected.to_csv(out_dir / f"{head}_dev_corrected.csv", index=False)
            _shift_table(part, dev).to_csv(out_dir / f"{head}_prediction_shift.csv", index=False)
        print(head, "chosen", chosen["corrector"], "eta", chosen.get("eta"))
    report = pd.concat(reports, ignore_index=True)
    report.to_csv(out_dir / "metrics.csv", index=False)
    dev_report = pd.DataFrame(applied)
    if not dev_report.empty:
        dev_report.to_csv(out_dir / "dev_metrics.csv", index=False)
    print(report.to_string(index=False))
    return {"report": report, "dev": dev_report}


def compare_h5_correctors(train, valid, config):
    """Bias, ridge, forest, and CatBoost feature/weight variants on one OOF split.

    Parameters are chosen on `valid`. A correction that does not lower the holdout
    error keeps eta 0, which is the raw neural prediction.
    """
    correction = config["correction"]
    if not catboost_available():
        raise ImportError("CatBoost is required for the residual experiment.")
    model_train = _model_frame(train)
    model_valid = _model_frame(valid)
    residual = model_train[["residual_v", "residual_a"]].to_numpy(dtype=float)
    rows = [{"corrector": "raw", "features": "none", "weighting": "natural", "eta": 0.0, "status": "fallback_raw"}]
    base = select_eta(model_valid, np.zeros((len(model_valid), 2)), (0.0,))[2]
    rows[0]["holdout_rmse"] = base
    rows[0]["raw_rmse"] = base
    rows[0]["improved"] = False
    fitted = {"raw": None}
    bias = fit_bias(residual, model_train["dataset"], correction["shrink"])
    eta, score, raw = select_eta(model_valid, apply_bias(bias, model_valid["dataset"]), correction["eta"])
    rows.append(_corrector_row("bias", "dataset_mean", "natural", eta, score, raw))
    fitted["bias"] = {**bias, "eta": eta}
    schemas = available_schemas(model_train)
    for schema_name, (numeric, categorical) in schemas.items():
        design = TabularDesign(numeric, categorical)
        train_x = design.fit(model_train)
        valid_x = design.transform(model_valid)
        for kind in ("ridge", "forest"):
            models = _fit_axis_models(train_x, residual, kind, correction)
            eta, score, raw = select_eta(model_valid, _predict_axes(models, valid_x), correction["eta"])
            name = f"{kind}_{schema_name}"
            rows.append(_corrector_row(name, schema_name, "natural", eta, score, raw))
            fitted[name] = {"models": models, "design": design, "eta": eta, "numeric": numeric, "categorical": categorical}
        if not catboost_available():
            for weighting in ("natural", "dataset_balanced"):
                rows.append({"corrector": f"catboost_{schema_name}_{weighting}", "features": schema_name, "weighting": weighting, "status": "not_installed"})
            continue
        balanced = dataset_balanced_weights(model_train["dataset"])
        for weighting, weights in (("natural", None), ("dataset_balanced", balanced)):
            try:
                models, iterations = fit_catboost(model_train, numeric, categorical, correction, weights)
            except ModuleNotFoundError:
                rows.append({"corrector": f"catboost_{schema_name}_{weighting}", "features": schema_name, "weighting": weighting, "status": "not_installed"})
                continue
            except Exception as exc:
                if "All train targets are equal" not in str(exc):
                    raise
                rows.append({
                    "corrector": f"catboost_{schema_name}_{weighting}",
                    "features": schema_name,
                    "weighting": weighting,
                    "eta": 0.0,
                    "status": "constant_target",
                    "improved": False,
                })
                continue
            frame = model_valid[numeric + categorical].copy()
            for column in categorical:
                frame[column] = frame[column].fillna(MISSING).astype(str)
            correction_hat = np.column_stack([model.predict(frame[numeric + categorical]) for model in models])
            eta, score, raw = select_eta(model_valid, correction_hat, correction["eta"])
            name = f"catboost_{schema_name}_{weighting}"
            rows.append(_corrector_row(name, schema_name, weighting, eta, score, raw))
            fitted[name] = {
                "models": models,
                "iterations": iterations,
                "numeric": numeric,
                "categorical": categorical,
                "eta": eta,
            }
    report = pd.DataFrame(rows).sort_values(["holdout_rmse", "corrector"], na_position="last")
    usable = report[report["status"] != "not_installed"]
    chosen = usable.iloc[0].to_dict()
    if not chosen.get("improved", False):
        chosen = {"corrector": "raw", "eta": 0.0, "status": "fallback_raw", "holdout_rmse": base, "features": "none", "weighting": "natural"}
    return report, chosen, fitted


def _corrector_row(name, features, weighting, eta, score, raw):
    return {
        "corrector": name,
        "features": features,
        "weighting": weighting,
        "eta": eta,
        "holdout_rmse": score,
        "raw_rmse": raw,
        "improved": bool(eta > 0 and score < raw),
        "status": "fallback_raw" if eta == 0 else "selected_eta",
    }


def refit_correctors(frame, fitted, config):
    """After selection, refit on all permitted OOF rows with fixed hyperparameters."""
    from catboost import CatBoostRegressor
    train = _model_frame(frame)
    residual = train[["residual_v", "residual_a"]].to_numpy(dtype=float)
    cfg = config["correction"]
    output = {}
    for name, old in fitted.items():
        if name == "raw":
            output[name] = None
        elif name == "bias":
            output[name] = {**fit_bias(residual, train.dataset, cfg["shrink"]), "eta": old.get("eta", 0.0)}
        elif name.startswith("catboost"):
            weights = dataset_balanced_weights(train.dataset) if name.endswith("dataset_balanced") else None
            columns = old["numeric"] + old["categorical"]
            models = []
            for axis, target in enumerate(("residual_v", "residual_a")):
                model = CatBoostRegressor(loss_function="RMSE", depth=cfg["catboost_depth"], iterations=old["iterations"][axis], learning_rate=cfg["catboost_lr"], l2_leaf_reg=cfg["catboost_l2"], random_seed=cfg["seed"], verbose=False, allow_writing_files=False, thread_count=cfg["thread_count"])
                model.fit(train[columns], train[target], cat_features=old["categorical"], sample_weight=weights)
                models.append(model)
            output[name] = {**old, "models": models}
        else:
            design = TabularDesign(old["numeric"], old["categorical"])
            values = design.fit(train)
            models = _fit_axis_models(values, residual, name.split("_")[0], cfg)
            output[name] = {**old, "models": models, "design": design}
    return output
