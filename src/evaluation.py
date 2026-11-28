"""Official Subtask 1 metrics (two-dimensional VA distance, macro over datasets)."""
import ast
import math
import re
import subprocess
import sys
import numpy as np
import pandas as pd
from src.data import DATASET_ORDER, VA_HIGH, VA_LOW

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









def metric_row_from_contract(name, contract):
    gv, ga = np.asarray(contract['gold_v']), np.asarray(contract['gold_a'])
    pv, pa = np.asarray(contract['pred_v']), np.asarray(contract['pred_a'])
    cv, _ = safe_pearson(pv, gv)
    ca, _ = safe_pearson(pa, ga)
    return {'dataset': name, 'rmse_va': contract['rmse_va'], 'instances': contract['instances'],
            'rmse_v': float(np.sqrt(np.mean((pv-gv)**2))), 'rmse_a': float(np.sqrt(np.mean((pa-ga)**2))),
            'pearson_v': cv if math.isfinite(cv) else None, 'pearson_a': ca if math.isfinite(ca) else None}
