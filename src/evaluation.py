"""Official-contract metrics. Selection uses the macro VA RMSE, not flattened coordinate RMSE."""

import ast
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import DATASET_ORDER, VA_HIGH, VA_LOW, parse_va, read_jsonl

PREDICTION_COLUMNS = (
    "split",
    "row_key",
    "dataset",
    "language",
    "domain",
    "sample_id",
    "source_index",
    "aspect",
    "group_id",
    "fold",
    "head",
    "seed",
    "gold_v",
    "gold_a",
    "pred_v_raw",
    "pred_a_raw",
    "residual_v",
    "residual_a",
    "cache_fingerprint",
)
TEST_PREDICTION_COLUMNS = tuple(
    column for column in PREDICTION_COLUMNS if column not in {"gold_v", "gold_a", "residual_v", "residual_a"}
)


def format_va(valence, arousal):
    valence = float(valence)
    arousal = float(arousal)
    if not math.isfinite(valence) or not math.isfinite(arousal):
        raise RuntimeError(f"Cannot export non-finite VA {(valence, arousal)}")
    clipped = valence < VA_LOW or valence > VA_HIGH or arousal < VA_LOW or arousal > VA_HIGH
    valence = min(VA_HIGH, max(VA_LOW, valence))
    arousal = min(VA_HIGH, max(VA_LOW, arousal))
    text = f"{valence:.2f}#{arousal:.2f}"
    parsed_v, parsed_a = (float(part) for part in text.split("#"))
    if not (VA_LOW <= parsed_v <= VA_HIGH and VA_LOW <= parsed_a <= VA_HIGH):
        raise RuntimeError(f"Rounded VA {text} is outside [1, 9].")
    return text, clipped


def safe_pearson(left, right):
    from scipy.stats import pearsonr

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if len(left) < 2:
        return float("nan"), "fewer than two values"
    if float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return float("nan"), "constant vector"
    value = float(pearsonr(left, right).statistic)
    if not math.isfinite(value):
        return float("nan"), "non-finite correlation"
    return value, ""


def metric_row_from_contract(name, contract):
    pearson_v, note_v = safe_pearson(contract["pred_v"], contract["gold_v"])
    pearson_a, note_a = safe_pearson(contract["pred_a"], contract["gold_a"])
    gold_v = np.asarray(contract["gold_v"])
    gold_a = np.asarray(contract["gold_a"])
    pred_v = np.asarray(contract["pred_v"])
    pred_a = np.asarray(contract["pred_a"])
    return {
        "dataset": name,
        "rmse_va": contract["rmse_va"],
        "flattened_coordinate_rmse": contract["flattened_coordinate_rmse"],
        "rmse_v": float(np.sqrt(np.mean((pred_v - gold_v) ** 2))),
        "rmse_a": float(np.sqrt(np.mean((pred_a - gold_a) ** 2))),
        "mae_v": float(np.mean(np.abs(pred_v - gold_v))),
        "mae_a": float(np.mean(np.abs(pred_a - gold_a))),
        "signed_error_v": float(np.mean(pred_v - gold_v)),
        "signed_error_a": float(np.mean(pred_a - gold_a)),
        "pearson_v": pearson_v,
        "pearson_a": pearson_a,
        "pearson_v_note": note_v,
        "pearson_a_note": note_a,
        "ccc_v": _concordance(pred_v, gold_v),
        "ccc_a": _concordance(pred_a, gold_a),
        "gold_mean_v": float(np.mean(gold_v)),
        "gold_std_v": float(np.std(gold_v)),
        "pred_mean_v": float(np.mean(pred_v)),
        "pred_std_v": float(np.std(pred_v)),
        "std_ratio_v": _std_ratio(pred_v, gold_v),
        "gold_mean_a": float(np.mean(gold_a)),
        "gold_std_a": float(np.std(gold_a)),
        "pred_mean_a": float(np.mean(pred_a)),
        "pred_std_a": float(np.std(pred_a)),
        "std_ratio_a": _std_ratio(pred_a, gold_a),
        "instances": contract["instances"],
    }


def _concordance(pred, gold):
    pred = np.asarray(pred, dtype=np.float64)
    gold = np.asarray(gold, dtype=np.float64)
    if len(pred) < 2:
        return float("nan")
    pred_mean, gold_mean = float(np.mean(pred)), float(np.mean(gold))
    pred_var, gold_var = float(np.mean((pred - pred_mean) ** 2)), float(np.mean((gold - gold_mean) ** 2))
    covariance = float(np.mean((pred - pred_mean) * (gold - gold_mean)))
    denominator = pred_var + gold_var + (pred_mean - gold_mean) ** 2
    if denominator < 1e-8:
        return float("nan")
    return 2.0 * covariance / denominator


def _std_ratio(pred, gold):
    gold_std = float(np.std(gold))
    if gold_std == 0.0:
        return float("nan")
    return float(np.std(pred) / gold_std)


def score_rows(rows, predictions):
    """Macro VA RMSE after the official last-lowercased-aspect match and two-decimal clipping.

    Every dataset in DATASET_ORDER must be present. The caller passes one complete split.
    """
    pred = np.asarray(predictions, dtype=float)
    if pred.shape != (len(rows), 2) or not np.isfinite(pred).all():
        raise RuntimeError("Predictions must be a finite [N, 2] array aligned with the rows.")
    if any(row["split"] not in {"train", "dev"} for row in rows):
        raise RuntimeError("score_rows is only defined for train and dev rows.")
    keys = [(row["dataset"], row["sample_id"], row["aspect"].lower()) for row in rows]
    last = {}
    for index in sorted(range(len(rows)), key=lambda item: rows[item]["source_index"]):
        last[keys[index]] = tuple(map(float, format_va(*pred[index])[0].split("#")))
    gold = np.array([[row["valence"], row["arousal"]] for row in rows], dtype=float)
    if not np.isfinite(gold).all():
        raise RuntimeError("score_rows received a missing gold label.")
    used = np.array([last[key] for key in keys])
    datasets = np.array([row["dataset"] for row in rows])
    result = []
    for key in DATASET_ORDER:
        mask = datasets == key
        if not mask.any():
            raise ValueError(f"Missing dataset {key}")
        error = used[mask] - gold[mask]
        contract = {
            "rmse_va": float(np.sqrt((error ** 2).sum(1).mean())),
            "flattened_coordinate_rmse": float(np.sqrt((error ** 2).mean())),
            "instances": int(mask.sum()),
            "gold_v": gold[mask, 0],
            "gold_a": gold[mask, 1],
            "pred_v": used[mask, 0],
            "pred_a": used[mask, 1],
        }
        result.append(metric_row_from_contract(key, contract))
    return pd.DataFrame(result), float(np.mean([row["rmse_va"] for row in result]))


def prediction_frame(rows, predictions, head, seed, fingerprint, folds=None, include_gold=None):
    predictions = np.asarray(predictions, dtype=np.float64)
    if predictions.shape != (len(rows), 2) or not np.isfinite(predictions).all():
        raise RuntimeError("Cannot build a prediction frame from non-finite or misaligned predictions.")
    if any(row["split"] == "test" and (row["valence"] is not None or row["arousal"] is not None) for row in rows):
        raise RuntimeError("Test rows reached the prediction frame with gold labels attached.")
    if include_gold is None:
        include_gold = rows[0]["split"] != "test"
    fold_of = {}
    group_of = {}
    if folds is not None:
        fold_of = dict(zip(folds["row_key"], folds["fold"]))
        group_of = dict(zip(folds["row_key"], folds["group"]))
    records = []
    for row, prediction in zip(rows, predictions):
        item = {
            "split": row["split"],
            "row_key": row["row_key"],
            "dataset": row["dataset"],
            "language": row["language"],
            "domain": row["domain"],
            "sample_id": row["sample_id"],
            "source_index": int(row["source_index"]),
            "aspect": row["aspect"],
            "group_id": int(group_of.get(row["row_key"], -1)),
            "fold": int(fold_of.get(row["row_key"], -1)),
            "head": head,
            "seed": int(seed),
            "pred_v_raw": float(prediction[0]),
            "pred_a_raw": float(prediction[1]),
            "cache_fingerprint": fingerprint,
        }
        if include_gold:
            item["gold_v"] = float(row["valence"])
            item["gold_a"] = float(row["arousal"])
            item["residual_v"] = item["gold_v"] - item["pred_v_raw"]
            item["residual_a"] = item["gold_a"] - item["pred_a_raw"]
        records.append(item)
    frame = pd.DataFrame(records)
    expected = PREDICTION_COLUMNS if include_gold else TEST_PREDICTION_COLUMNS
    return frame.loc[:, list(expected)]


def rows_for_scoring(frame):
    rows = []
    for record in frame.to_dict("records"):
        rows.append(
            {
                "split": record["split"],
                "dataset": record["dataset"],
                "sample_id": str(record["sample_id"]),
                "aspect": record["aspect"],
                "source_index": int(record["source_index"]),
                "valence": float(record["gold_v"]),
                "arousal": float(record["gold_a"]),
                "row_key": record["row_key"],
            }
        )
    return rows


def score_frame(frame, prediction_columns=("pred_v_raw", "pred_a_raw")):
    predictions = frame.loc[:, list(prediction_columns)].to_numpy(dtype=float)
    return score_rows(rows_for_scoring(frame), predictions)


def parse_official_stdout(output):
    match = re.search(r"Final Results:\s*(\{.*\})", output)
    if not match:
        raise RuntimeError(f"Official evaluator did not return Final Results:\n{output}")
    payload = re.sub(r"np\.float64\(([^)]+)\)", r"\1", match.group(1))
    payload = re.sub(r"\bnan\b", "None", payload)
    parsed = {}
    for key, value in ast.literal_eval(payload).items():
        parsed[key] = float("nan") if value is None else float(value)
    if "RMSE_VA" not in parsed or not math.isfinite(parsed["RMSE_VA"]):
        raise RuntimeError(f"Official RMSE_VA is missing or non-finite:\n{output}")
    return parsed


def run_official_evaluator(evaluator, gold_path, prediction_path, normalize=False):
    command = [sys.executable, str(evaluator), "-t", "1", "-g", str(gold_path), "-p", str(prediction_path)]
    if normalize:
        command.append("--do_norm")
    completed = subprocess.run(command, capture_output=True, text=True)
    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    if completed.returncode != 0:
        raise RuntimeError(f"Official evaluator failed with code {completed.returncode}:\n{output}")
    return parse_official_stdout(output), output


def read_prediction_map(path):
    mapping = {}
    for record in read_jsonl(path):
        aspects = {}
        for item in record["Aspect_VA"]:
            aspects[item["Aspect"].lower()] = item["VA"]
        mapping[record["ID"]] = aspects
    return mapping


def local_official_contract_rmse(gold_path, prediction_path):
    predictions = read_prediction_map(prediction_path)
    squared, gold_v, gold_a, pred_v, pred_a = [], [], [], [], []
    for record in read_jsonl(gold_path):
        if record["ID"] not in predictions:
            raise RuntimeError(f"Missing prediction record {record['ID']}")
        pred_aspects = predictions[record["ID"]]
        for item in record["Aspect_VA"]:
            key = item["Aspect"].lower()
            if key not in pred_aspects:
                raise RuntimeError(f"Missing prediction aspect {item['Aspect']!r} for {record['ID']}")
            gv, ga = parse_va(item["VA"], record["ID"])
            pv, pa = parse_va(pred_aspects[key], record["ID"])
            squared.append((pv - gv) ** 2 + (pa - ga) ** 2)
            gold_v.append(gv)
            gold_a.append(ga)
            pred_v.append(pv)
            pred_a.append(pa)
    if not squared:
        raise RuntimeError(f"No gold aspects in {gold_path}")
    return {
        "rmse_va": math.sqrt(sum(squared) / len(squared)),
        "flattened_coordinate_rmse": math.sqrt(sum(squared) / (2 * len(squared))),
        "instances": len(squared),
        "gold_v": gold_v,
        "gold_a": gold_a,
        "pred_v": pred_v,
        "pred_a": pred_a,
    }


def score_prediction_dir(bundles, prediction_dir, evaluator, split="dev"):
    if split != "dev":
        raise RuntimeError("Official scoring is only called for the development split.")
    rows = []
    prediction_dir = Path(prediction_dir)
    for key in DATASET_ORDER:
        bundle = bundles[split][key]
        prediction_path = prediction_dir / f"pred_{key}.jsonl"
        official, official_log = run_official_evaluator(evaluator, bundle["source_path"], prediction_path)
        local = local_official_contract_rmse(bundle["source_path"], prediction_path)
        if abs(local["rmse_va"] - official["RMSE_VA"]) > 1e-6:
            raise RuntimeError(f"{key}: local RMSE {local['rmse_va']} != official RMSE {official['RMSE_VA']}")
        row = metric_row_from_contract(key, local)
        row["official_rmse_va"] = official["RMSE_VA"]
        row["official_pcc_v"] = official.get("PCC_V", float("nan"))
        row["official_pcc_a"] = official.get("PCC_A", float("nan"))
        row["language"] = bundle["language"]
        row["domain"] = bundle["domain"]
        (prediction_dir / f"{key}_evaluator.txt").write_text(official_log, encoding="utf-8")
        rows.append(row)
    return rows, float(np.mean([row["official_rmse_va"] for row in rows]))


def build_dev_detail(frame):
    detail = frame.copy()
    rounded = [format_va(row.pred_v_raw, row.pred_a_raw)[0] for row in detail.itertuples()]
    detail["pred_v_rounded"] = [float(text.split("#")[0]) for text in rounded]
    detail["pred_a_rounded"] = [float(text.split("#")[1]) for text in rounded]
    detail["squared_error"] = (detail["pred_v_rounded"] - detail["gold_v"]) ** 2 + (
        detail["pred_a_rounded"] - detail["gold_a"]
    ) ** 2
    detail["signed_v"] = detail["pred_v_rounded"] - detail["gold_v"]
    detail["signed_a"] = detail["pred_a_rounded"] - detail["gold_a"]
    return detail


def evaluate_models(results, data=None):
    """Score the saved development predictions again and write the comparison tables."""
    frame = results["dev_predictions"]
    per_dataset = []
    checked = []
    recorded = {(int(row["seed"]), row["head"]): float(row["best_macro"]) for row in results["records"]}
    for (head, seed), part in frame.groupby(["head", "seed"], sort=False):
        table, macro = score_frame(part)
        expected = recorded[(int(seed), head)]
        if abs(float(macro) - expected) > 1e-5:
            raise RuntimeError(f"{head} seed {seed} frame score {macro} does not match the training score {expected}.")
        table.insert(0, "seed", int(seed))
        table.insert(0, "head", head)
        per_dataset.append(table)
        checked.append({"head": head, "seed": int(seed), "macro_rmse": float(macro)})
    per_dataset = pd.concat(per_dataset, ignore_index=True)
    results["per_dataset"] = per_dataset
    run_dir = Path(results["run_dir"])
    per_dataset.to_csv(run_dir / "per_dataset_metrics.csv", index=False)
    results["comparison"].to_csv(run_dir / "head_comparison.csv", index=False)
    detail = build_dev_detail(frame[frame["head"] == results["selected"][0]])
    detail.to_csv(run_dir / "dev_prediction_detail.csv", index=False)
    detail.nlargest(20, "squared_error").to_csv(run_dir / "high_error_examples.csv", index=False)
    results["detail"] = detail
    results["checked_macros"] = pd.DataFrame(checked)
    if data is not None and data["config"]["mode"] == "full" and data.get("evaluator_path"):
        from src.submission import export_split

        head = results["selected"][0]
        seed = int(results["config"]["seeds"][0])
        part = frame[(frame["head"] == head) & (frame["seed"] == seed)]
        official_dir = run_dir / "official_dev" / head
        export_split(data, part, official_dir, split="dev")
        rows, macro = score_prediction_dir(data["bundles"], official_dir, data["evaluator_path"])
        pd.DataFrame(rows).to_csv(official_dir / "official_metrics.csv", index=False)
        results["official_dev_macro"] = macro
    else:
        results["official_dev_macro"] = None
    print(results["comparison"].to_string(index=False))
    print("Selected heads:", results["selected"])
    return results
