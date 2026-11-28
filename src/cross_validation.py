"""Grouped out-of-fold predictions. The outer fold is not used for early stopping."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import prediction_frame
from src.correction import grouped_validation_split
from src.training import fit_head, predict_from_checkpoint


def run_grouped_oof(features, results, config=None):
    """Predict every outer fold with a fresh head; optional early stopping is fold-local."""
    config = config or results["config"]
    rows = features["rows"]["train"]
    matrix = features["features"]["train"]
    folds = features.get("folds")
    if folds is None:
        raise RuntimeError("Grouped OOF needs the fold table stored on the prepared data.")
    fold_of = dict(zip(folds["row_key"], folds["fold"].astype(int)))
    group_of = dict(zip(folds["row_key"], folds["group"].astype(int)))
    fold_ids = np.array([int(fold_of[row["row_key"]]) for row in rows])
    group_ids = np.array([int(group_of[row["row_key"]]) for row in rows])
    if len(fold_ids) != len(rows) or len(matrix) != len(rows):
        raise RuntimeError("OOF rows, features and folds are not aligned.")
    frames = []
    for head_id in results["selected"]:
        table = _one_head(head_id, rows, matrix, fold_ids, group_ids, features, config)
        frames.append(table)
    combined = pd.concat(frames, ignore_index=True)
    destination = Path(config["run_dir"]) / "oof" / "predictions.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(destination, index=False)
    print(
        f"OOF used at most {config['oof_epochs']} epochs. "
        "The outer fold was not used for early stopping."
    )
    return combined


def _one_head(head_id, rows, matrix, fold_ids, group_ids, features, config):
    predictions = np.full((len(rows), 2), np.nan, dtype=np.float32)
    manifest = []
    seen = np.zeros(len(rows), dtype=bool)
    out_dir = Path(config["run_dir"]) / "oof" / head_id
    for fold in sorted(set(fold_ids.tolist())):
        outer = np.flatnonzero(fold_ids == fold)
        inner = np.flatnonzero(fold_ids != fold)
        if set(group_ids[outer]) & set(group_ids[inner]):
            raise RuntimeError(f"Fold {fold} shares a connected group with its training rows.")
        train_indices = inner
        validation_indices = None
        if config.get("oof_inner_early_stop"):
            meta = pd.DataFrame({"group_id": group_ids[inner], "dataset": [rows[i]["dataset"] for i in inner]})
            try:
                held = grouped_validation_split(meta, 0.2, int(config.get("oof_split_seed", 42)) + int(fold))
                mask = meta.group_id.isin(held).to_numpy()
                train_indices, validation_indices = inner[~mask], inner[mask]
            except RuntimeError:
                if config.get("mode") == "full":
                    raise
                print("Small subset cannot support inner group validation; using fixed schedule.")
        result = fit_head(
            head_id,
            [rows[index] for index in train_indices],
            matrix[train_indices],
            None if validation_indices is None else [rows[i] for i in validation_indices],
            None if validation_indices is None else matrix[validation_indices],
            seed=config["oof_seed"],
            epochs=config["oof_epochs"],
            batch_size=config["batch_size"],
            patience=config["patience"] if validation_indices is not None else 10**9,
            out_dir=out_dir / f"fold{fold}",
            encoder_dim=features["encoder_dim"],
            early_stop=validation_indices is not None,
            alpha=config["alpha"],
            head_lr=config["head_lr"],
            logsigma_lr=config["logsigma_lr"],
            weight_decay=config["weight_decay"],
            warmup_ratio=config["warmup_ratio"],
            max_grad_norm=config["max_grad_norm"],
            min_delta=config.get("min_delta", 0.0),
            fingerprint=features["fingerprint"],
            config=config,
        )
        if validation_indices is None and result["epochs_ran"] != int(config["oof_epochs"]):
            raise RuntimeError(f"Outer fold {fold} stopped after {result['epochs_ran']} epochs.")
        split_manifest = pd.DataFrame({"row_key": [r["row_key"] for r in rows], "group_id": group_ids, "partition": np.where(fold_ids == fold, "outer", "fit")})
        if validation_indices is not None:
            split_manifest.loc[validation_indices, "partition"] = "inner_valid"
        split_manifest.to_csv(out_dir / f"fold{fold}" / "split.csv", index=False)
        outer_rows = [rows[index] for index in outer]
        predictions[outer] = predict_from_checkpoint(
            out_dir / f"fold{fold}" / "best_head.pt", matrix[outer], outer_rows, config["batch_size"]
        )
        seen[outer] = True
        manifest.append(
            {
                "fold": int(fold),
                "head": head_id,
                "train_rows": int(len(train_indices)),
                "inner_valid_rows": 0 if validation_indices is None else int(len(validation_indices)),
                "best_epoch": result["best_epoch"],
                "outer_rows": int(len(outer)),
                "epochs_ran": result["epochs_ran"],
            }
        )
    if not seen.all() or not np.isfinite(predictions).all():
        raise RuntimeError("OOF predictions do not cover every training row.")
    frame = prediction_frame(rows, predictions, head_id, config["oof_seed"], features["fingerprint"], features.get("folds"))
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(manifest).to_csv(out_dir / "fold_manifest.csv", index=False)
    return frame
