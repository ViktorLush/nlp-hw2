"""Equal-weight averaging of predictions that share a row and a fold."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import score_frame


def average_predictions(frame, config=None):
    """Average raw predictions of every head on the same row_key.

    Heads must cover the same rows and the same fold ids. Weights are equal and
    are not learned on these labels.
    """
    if frame.empty:
        raise RuntimeError("There are no predictions to average.")
    heads = sorted(frame["head"].unique())
    indexed = []
    order = None
    fold = None
    for head in heads:
        part = frame[frame["head"] == head].sort_values("row_key")
        if part["row_key"].duplicated().any():
            raise RuntimeError(f"{head} has more than one prediction for a row.")
        keys = part["row_key"].tolist()
        folds = part["fold"].tolist()
        if order is None:
            order = keys
            fold = folds
        elif keys != order or folds != fold:
            raise RuntimeError("Ensemble heads do not share row keys and fold assignments.")
        indexed.append(part)
    base = indexed[0].copy()
    stack = np.stack([part[["pred_v_raw", "pred_a_raw"]].to_numpy(dtype=float) for part in indexed], axis=0)
    mean = stack.mean(axis=0)
    base["head"] = "ensemble"
    base["seed"] = int(base["seed"].iloc[0])
    base["pred_v_raw"] = mean[:, 0]
    base["pred_a_raw"] = mean[:, 1]
    if "gold_v" in base.columns:
        base["residual_v"] = base["gold_v"] - base["pred_v_raw"]
        base["residual_a"] = base["gold_a"] - base["pred_a_raw"]
    base["ensemble_heads"] = ",".join(heads)
    base["ensemble_weight"] = 1.0 / len(heads)
    macro = None
    if "gold_v" in base.columns and base["split"].iloc[0] != "test":
        _table, macro = score_frame(base)
    if config is not None:
        destination = Path(config["run_dir"]) / "oof" / "ensemble_predictions.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        base.to_csv(destination, index=False)
        pd.DataFrame([{"heads": ",".join(heads), "weight": 1.0 / len(heads), "macro_rmse": macro}]).to_csv(
            Path(config["run_dir"]) / "oof" / "ensemble_metrics.csv", index=False
        )
    print("Equal-weight ensemble", heads, "macro", macro)
    return base
