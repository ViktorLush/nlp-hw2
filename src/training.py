"""One trainer for H1–H5, plus the mmBERT-base fine-tuning stage."""

import gc
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import DATASET_ORDER, balanced_sampler, gold_from_rows, ids_from_rows
from src.encoder import (
    EncodedAspectDataset,
    TinyEncoder,
    _encodings_for,
    _matrix_from_encodings,
    build_encoder,
    make_collate,
    pool_hidden,
)
from src.evaluation import prediction_frame, score_rows
from src.heads import build_head, parameter_count
from src.losses import GlobalLogSigma, GroupLogSigma, batch_objective, consistency_loss
from src.utils import release_cached_memory, save_json, select_device, set_seed


class ArrayRows(Dataset):
    def __init__(self, features, dataset_id, language_id, labels=None):
        self.features = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        self.dataset_id = torch.as_tensor(np.asarray(dataset_id), dtype=torch.long)
        self.language_id = torch.as_tensor(np.asarray(language_id), dtype=torch.long)
        self.labels = None if labels is None else torch.as_tensor(np.asarray(labels), dtype=torch.float32)

    def __len__(self):
        return int(self.features.shape[0])

    def __getitem__(self, index):
        item = {
            "features": self.features[index],
            "dataset_id": int(self.dataset_id[index]),
            "language_id": int(self.language_id[index]),
            "index": int(index),
        }
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def no_decay(name, param):
    return param.ndim <= 1 or name.endswith("bias") or "norm" in name or "log_var" in name


def make_optimizer(modules, learning_rates, weight_decay=0.01, logsigma=None, logsigma_lr=1e-3):
    """modules is a list of (module, learning_rate). LogSigma never decays."""
    groups = []
    for module, learning_rate in modules:
        decay, plain = [], []
        for name, param in module.named_parameters():
            if param.requires_grad:
                (plain if no_decay(name, param) else decay).append(param)
        if decay:
            groups.append({"params": decay, "weight_decay": weight_decay, "lr": learning_rate})
        if plain:
            groups.append({"params": plain, "weight_decay": 0.0, "lr": learning_rate})
    if logsigma is not None:
        groups.append({"params": [logsigma.log_vars], "weight_decay": 0.0, "lr": logsigma_lr})
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def build_scheduler(optimizer, total_steps, warmup_ratio=0.05):
    total_steps = max(1, int(total_steps))
    warmup = max(1, math.ceil(total_steps * warmup_ratio))

    def lr_lambda(step):
        if step >= total_steps:
            return 0.0
        if step < warmup:
            return float(step + 1) / float(warmup)
        span = total_steps - warmup
        if span <= 0:
            return 1.0
        return max(1.0 / total_steps, 1.0 - (step - warmup) / span)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), lr_lambda


def apply_step(optimizer, scheduler, parameters, max_norm=1.0):
    """Clip model parameters. A non-finite gradient skips the optimizer and the scheduler."""
    owned = [param for param in parameters if param.grad is not None]
    finite = bool(owned) and all(torch.isfinite(param.grad).all() for param in owned)
    norm = None
    if finite:
        norm = torch.nn.utils.clip_grad_norm_(owned, max_norm)
        finite = bool(torch.isfinite(norm))
    if not finite:
        optimizer.zero_grad(set_to_none=True)
        return False, norm
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return True, norm


def apply_scaled_step(scaler, optimizer, scheduler, parameters, max_norm, window, nominal):
    """AMP step. The scaler is not asked to step when the gradient is non-finite."""
    owned = [param for param in parameters if param.grad is not None]
    if scaler is not None and scaler.is_enabled():
        scaler.unscale_(optimizer)
    if owned and window != nominal:
        torch._foreach_mul_([param.grad for param in owned], float(nominal) / float(window))
    finite = bool(owned) and all(torch.isfinite(param.grad).all() for param in owned)
    norm = None
    if finite:
        norm = torch.nn.utils.clip_grad_norm_(owned, max_norm)
        finite = bool(torch.isfinite(norm))
    if not finite:
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and scaler.is_enabled():
            scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
        return False, norm
    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return True, norm


def _logged_sigma(logsigma, axis):
    values = logsigma.log_vars.detach().float()
    if values.ndim == 1:
        return float(values[axis])
    return float(values[:, axis].mean())


def clone_state(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _device(config):
    return select_device(config)


def _triplet_penalty(head, features, dataset_id, language_id, triplets, generator, n_draw):
    if not triplets:
        return features.new_zeros(())
    choice = torch.randint(0, len(triplets), (min(int(n_draw), len(triplets)),), generator=generator)
    selected = [triplets[int(index)] for index in choice.tolist()]
    flat = torch.tensor(selected, dtype=torch.long, device=features.device).reshape(-1)
    prediction = head(features[flat], dataset_id[flat], language_id[flat]).predictions
    return consistency_loss(prediction.view(len(selected), 3, 2))


@torch.no_grad()
def predict_head(head, features, dataset_id, language_id, batch_size=128):
    head.eval()
    device = next(head.parameters()).device
    data = ArrayRows(features, dataset_id, language_id)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)
    output = np.zeros((len(data), 2), dtype=np.float32)
    for batch in loader:
        prediction = head(
            batch["features"].to(device),
            batch["dataset_id"].to(device),
            batch["language_id"].to(device),
        ).predictions
        output[batch["index"].numpy()] = prediction.float().cpu().numpy()
    return output


def fit_head(
    head_id,
    train_rows,
    train_x,
    dev_rows,
    dev_x,
    seed,
    epochs,
    batch_size,
    patience,
    out_dir,
    encoder_dim,
    early_stop=True,
    triplets=None,
    lambda_cl=0.0,
    consistency_passes=False,
    head_lr=3e-4,
    logsigma_lr=1e-3,
    weight_decay=0.01,
    warmup_ratio=0.05,
    max_grad_norm=1.0,
    min_delta=0.0,
    triplets_per_step=8,
    alpha=0.5,
    head_state=None,
    logsigma_state=None,
    fingerprint="uncached",
    folds=None,
    config=None,
    objective="logsigma",
    logsigma_groups="global",
    ccc_lambda_v=0.0,
    ccc_lambda_a=0.0,
):
    if len(train_rows) != len(train_x):
        raise RuntimeError("Training rows and features are not aligned.")
    if len({row["row_key"] for row in train_rows}) != len(train_rows):
        raise RuntimeError("Training row keys are not unique.")
    if early_stop and dev_rows is None:
        raise RuntimeError("Early stopping needs a development set. OOF must disable it.")
    set_seed(int(seed))
    device = _device(config)
    head = build_head(head_id, encoder_dim).to(device)
    if logsigma_groups == "global":
        logsigma = GlobalLogSigma()
    elif logsigma_groups == "language":
        logsigma = GroupLogSigma(6)
    elif logsigma_groups == "dataset":
        logsigma = GroupLogSigma(10)
    else:
        raise ValueError(f"Unknown LogSigma grouping {logsigma_groups}.")
    logsigma = logsigma.to(device)
    if head_state is not None:
        head.load_state_dict(head_state)
    if logsigma_state is not None:
        logsigma.load_state_dict(logsigma_state)
    head_params = parameter_count(head)
    trained_sigma = None if objective == "mse" else logsigma
    optimizer = make_optimizer([(head, head_lr)], head_lr, weight_decay, trained_sigma, logsigma_lr)
    steps_per_epoch = math.ceil(len(train_rows) / batch_size)
    scheduler, _lambda = build_scheduler(optimizer, epochs * steps_per_epoch, warmup_ratio)
    dataset_id, language_id = ids_from_rows(train_rows)
    labels = gold_from_rows(train_rows)
    data = ArrayRows(train_x, dataset_id, language_id, labels)
    feature_tensor = data.features.to(device)
    dataset_tensor = data.dataset_id.to(device)
    language_tensor = data.language_id.to(device)
    best_macro = math.inf
    best_epoch = None
    stale = 0
    best_head = None
    best_sigma = None
    history = []
    coverage_rows = []
    updates = skipped = 0
    observed = Counter()
    wall_start = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        head.train()
        logsigma.train()
        sampler = balanced_sampler(train_rows, alpha=alpha, seed=int(seed), epoch=epoch - 1)
        loader = DataLoader(data, batch_size=batch_size, sampler=sampler)
        loss_total = 0.0
        seen = 0
        ccc_penalty = {"v": 0.0, "a": 0.0}
        ccc_groups = {"v": 0, "a": 0}
        ccc_seen = {"v": 0, "a": 0}
        ccc_steps = 0
        consistency_total = 0.0
        consistency_steps = 0
        ccc_active = Counter()
        coverage = {}
        observed = Counter()
        drawn = []
        grad_norms = []
        epoch_updates = 0
        learning_rate = float(optimizer.param_groups[0]["lr"])
        for step, batch in enumerate(loader):
            prediction = head(
                batch["features"].to(device),
                batch["dataset_id"].to(device),
                batch["language_id"].to(device),
            ).predictions
            batch_dataset = batch["dataset_id"].to(device)
            batch_language = batch["language_id"].to(device)
            loss, ccc_stats = batch_objective(
                logsigma,
                prediction,
                batch["labels"].to(device),
                batch_dataset,
                batch_language,
                objective,
                ccc_lambda_v,
                ccc_lambda_a,
            )
            ccc_penalty["v"] += ccc_stats["penalty_v"]
            ccc_penalty["a"] += ccc_stats["penalty_a"]
            ccc_groups["v"] += ccc_stats["groups_v"]
            ccc_groups["a"] += ccc_stats["groups_a"]
            ccc_seen["v"] += ccc_stats["seen_v"]
            ccc_seen["a"] += ccc_stats["seen_a"]
            ccc_steps += 1
            for axis in ("v", "a"):
                ccc_active[axis] += int(ccc_stats[f"groups_{axis}"] > 0)
                for dataset, value in ccc_stats[f"detail_{axis}"].items():
                    rec = coverage.setdefault((dataset, axis), [0, 0, 0.0])
                    rec[0] += 1
                    if value is not None:
                        rec[1] += 1
                        rec[2] += value
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                skipped += 1
                continue
            loss.backward()
            if consistency_passes and float(lambda_cl) != 0.0:
                generator = torch.Generator()
                generator.manual_seed(int(seed) + 10007 * epoch + step)
                # Keep the supervised dropout stream independent of the extra pass.
                devices = [device.index or 0] if device.type == "cuda" else []
                mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
                try:
                    with torch.random.fork_rng(devices=devices):
                        penalty = _triplet_penalty(head, feature_tensor, dataset_tensor, language_tensor, triplets or [], generator, triplets_per_step)
                finally:
                    if mps_state is not None:
                        torch.mps.set_rng_state(mps_state)
                if not torch.isfinite(penalty):
                    optimizer.zero_grad(set_to_none=True)
                    skipped += 1
                    continue
                (float(lambda_cl) * penalty).backward()
                consistency_total += float(penalty.detach())
                consistency_steps += 1
                loss = loss.detach() + float(lambda_cl) * penalty.detach()
            owned = list(head.parameters()) + ([] if trained_sigma is None else list(trained_sigma.parameters()))
            ok, norm = apply_step(optimizer, scheduler, owned, max_grad_norm)
            if ok:
                updates += 1
                epoch_updates += 1
                if norm is not None:
                    grad_norms.append(float(norm))
            else:
                skipped += 1
            loss_total += float(loss.detach()) * len(batch["labels"])
            seen += len(batch["labels"])
            observed.update(train_rows[int(index)]["dataset"] for index in batch["index"].tolist())
            drawn.extend(int(index) for index in batch["index"].tolist())
        if epoch_updates == 0:
            raise RuntimeError(f"{head_id} seed {seed} epoch {epoch} made no finite optimizer update.")
        dev_macro = None
        dev_raw = None
        if dev_rows is not None:
            dev_raw = predict_head(head, dev_x, *ids_from_rows(dev_rows), batch_size=batch_size)
            _table, dev_macro = score_rows(dev_rows, dev_raw)
            if dev_macro < best_macro - min_delta:
                best_macro = float(dev_macro)
                best_epoch = epoch
                stale = 0
                best_head = clone_state(head)
                best_sigma = clone_state(logsigma)
            else:
                stale += 1
        for (dataset, axis), (n, valid, total) in coverage.items():
            coverage_rows.append(dict(epoch=epoch, dataset=DATASET_ORDER[dataset], axis=axis, seen_batches=n, valid_batches=valid, coverage=valid/n, mean_ccc_loss=total/valid if valid else None))
        history.append(
            {
                "head": head_id,
                "seed": int(seed),
                "epoch": epoch,
                "train_loss": loss_total / max(seen, 1),
                "dev_macro_rmse": dev_macro,
                "lr": learning_rate,
                "grad_norm": float(np.mean(grad_norms)) if grad_norms else None,
                "log_v": _logged_sigma(logsigma, 0),
                "log_a": _logged_sigma(logsigma, 1),
                "updates": updates,
                "skipped": skipped,
                "unique_draws": len(set(drawn)),
                "stale_epochs": stale,
                "ccc_penalty_v": ccc_penalty["v"] / max(ccc_steps, 1),
                "ccc_penalty_a": ccc_penalty["a"] / max(ccc_steps, 1),
                "ccc_groups_v": ccc_groups["v"],
                "ccc_groups_a": ccc_groups["a"],
                "ccc_seen_v": ccc_seen["v"],
                "ccc_seen_a": ccc_seen["a"],
                "ccc_active_fraction_v": ccc_active["v"] / max(ccc_steps, 1),
                "ccc_active_fraction_a": ccc_active["a"] / max(ccc_steps, 1),
                "ccc_weighted_v": ccc_lambda_v * ccc_penalty["v"] / max(ccc_steps, 1),
                "ccc_weighted_a": ccc_lambda_a * ccc_penalty["a"] / max(ccc_steps, 1),
                "consistency_loss": consistency_total / max(consistency_steps, 1),
                "consistency_weighted": lambda_cl * consistency_total / max(consistency_steps, 1),
            }
        )
        print(
            f"{head_id} seed={seed} epoch={epoch} loss={history[-1]['train_loss']:.4f} "
            f"dev={dev_macro} lr={learning_rate:.3e} skipped={skipped}"
        )
        if early_stop and dev_rows is not None and stale >= patience:
            break
    if best_head is not None:
        head.load_state_dict(best_head)
        logsigma.load_state_dict(best_sigma)
    per_dataset = None
    dev_frame = None
    if dev_rows is not None:
        dev_raw = predict_head(head, dev_x, *ids_from_rows(dev_rows), batch_size=batch_size)
        per_dataset, confirmed = score_rows(dev_rows, dev_raw)
        if best_epoch is not None and abs(float(confirmed) - float(best_macro)) > 1e-5:
            raise RuntimeError(f"Reloaded {head_id} dev score {confirmed} != saved {best_macro}")
        best_macro = float(confirmed)
        dev_frame = prediction_frame(dev_rows, dev_raw, head_id, seed, fingerprint, folds)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "format": 1,
            "head_id": head_id,
            "encoder_dim": int(encoder_dim),
            "seed": int(seed),
            "epoch": best_epoch,
            "macro": None if best_macro is math.inf else best_macro,
            "parameters": head_params,
            "head": clone_state(head),
            "logsigma": clone_state(logsigma),
        },
        out_dir / "best_head.pt",
    )
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(out_dir / "history.csv", index=False)
    pd.DataFrame(coverage_rows, columns=["epoch", "dataset", "axis", "seen_batches", "valid_batches", "coverage", "mean_ccc_loss"]).to_csv(out_dir / "ccc_coverage.csv", index=False)
    if config and config.get("mode") == "full":
        for axis, weight in (("v", ccc_lambda_v), ("a", ccc_lambda_a)):
            if weight and not history_frame[f"ccc_groups_{axis}"].sum():
                raise RuntimeError(f"CCC {axis} never activated; check batch size and sampling.")
    counts = Counter(row["dataset"] for row in train_rows)
    weight = {key: float(value) ** float(alpha) for key, value in counts.items()}
    total = sum(weight.values())
    expected = {key: len(train_rows) * weight[key] / total for key in counts}
    pd.DataFrame(
        [
            {
                "dataset": key,
                "rows": counts[key],
                "expected_draws_per_epoch": expected[key],
                "observed_draws_last_epoch": observed.get(key, 0),
            }
            for key in sorted(counts)
        ]
    ).to_csv(out_dir / "sampling.csv", index=False)
    if per_dataset is not None:
        table = per_dataset.copy()
        table.insert(0, "seed", int(seed))
        table.insert(0, "head", head_id)
        table.to_csv(out_dir / "metrics.csv", index=False)
    if dev_frame is not None:
        dev_frame.to_csv(out_dir / "dev_predictions.csv", index=False)
    seconds = time.perf_counter() - wall_start
    payload = {
        "head": head_id,
        "seed": int(seed),
        "parameters": head_params,
        "best_epoch": best_epoch,
        "best_macro": None if best_macro is math.inf else best_macro,
        "epochs_ran": int(len(history)),
        "updates": updates,
        "skipped": skipped,
        "seconds": seconds,
        "history": history_frame,
        "per_dataset": per_dataset,
        "dev_raw": None if dev_frame is None else dev_frame[["pred_v_raw", "pred_a_raw"]].to_numpy(dtype=np.float32),
        "dev_frame": dev_frame,
        "log_v": _logged_sigma(logsigma, 0),
        "log_a": _logged_sigma(logsigma, 1),
        "log_variances": logsigma.log_vars.detach().float().cpu().tolist(),
        "loss_weights": torch.exp(-logsigma.log_vars.detach().float()).cpu().tolist(),
        "head_state": clone_state(head),
        "logsigma_state": clone_state(logsigma),
    }
    del head, logsigma, optimizer, scheduler, feature_tensor
    gc.collect()
    release_cached_memory()
    return payload


def predict_from_checkpoint(path, features, rows, batch_size=128):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    head = build_head(blob["head_id"], blob["encoder_dim"])
    head.load_state_dict(blob["head"])
    return predict_head(head, features, *ids_from_rows(rows), batch_size=batch_size)


def select_heads(summary, tie_delta=0.005):
    """Keep H1 and the best one or two other heads. A gap below tie_delta prefers fewer parameters."""
    rows = summary.to_dict("records")

    def better(left, right):
        if abs(left["mean_rmse"] - right["mean_rmse"]) < tie_delta:
            return left["parameters"] < right["parameters"]
        return left["mean_rmse"] < right["mean_rmse"]

    others = [row for row in rows if row["head"] != "H1"]
    ordered = []
    for row in others:
        placed = False
        for index, chosen in enumerate(ordered):
            if better(row, chosen):
                ordered.insert(index, row)
                placed = True
                break
        if not placed:
            ordered.append(row)
    selected = ["H1"] + [row["head"] for row in ordered[:2]]
    return selected, {"tie_delta": tie_delta, "order": [row["head"] for row in ordered]}


def summarize_runs(records):
    frame = pd.DataFrame(records)
    rows = []
    for head, part in frame.groupby("head", sort=False):
        scores = part["best_macro"].astype(float)
        rows.append(
            {
                "head": head,
                "seeds": int(len(part)),
                "mean_rmse": float(scores.mean()),
                "std_rmse": float(scores.std(ddof=1)) if len(part) > 1 else None,
                "parameters": int(part["parameters"].iloc[0]),
                "seconds": float(part["seconds"].sum()),
            }
        )
    return pd.DataFrame(rows)


def run_head_benchmark(features, config=None):
    """Train every requested head on the shared cache. One seed list, one schedule."""
    config = config or features["config"]
    encoder_dim = int(features["encoder_dim"])
    train_rows = features["rows"]["train"]
    dev_rows = features["rows"]["dev"]
    if features["features"]["train"].shape[0] != len(train_rows) or features["features"]["dev"].shape[0] != len(dev_rows):
        raise RuntimeError("Cached features are not aligned with the active rows.")
    records, histories, frames = [], [], []
    print(f"Head training device: {select_device(config).type}")
    for head_id in config["heads"]:
        for seed in config["seeds"]:
            result = fit_head(
                head_id,
                train_rows,
                features["features"]["train"],
                dev_rows,
                features["features"]["dev"],
                seed=seed,
                epochs=config["epochs"],
                batch_size=config["batch_size"],
                patience=config["patience"],
                out_dir=Path(config["run_dir"]) / "heads" / head_id / f"seed{seed}",
                encoder_dim=encoder_dim,
                head_lr=config["head_lr"],
                logsigma_lr=config["logsigma_lr"],
                weight_decay=config["weight_decay"],
                warmup_ratio=config["warmup_ratio"],
                max_grad_norm=config["max_grad_norm"],
                min_delta=config["min_delta"],
                fingerprint=features["fingerprint"],
                config=config,
            )
            records.append(
                {key: result[key] for key in (
                    "head", "seed", "parameters", "best_epoch", "best_macro", "epochs_ran",
                    "updates", "skipped", "seconds", "log_v", "log_a",
                )}
            )
            histories.append(result["history"])
            frames.append(result["dev_frame"])
    comparison = summarize_runs(records)
    selected, tie = select_heads(comparison, config["tie_delta"])
    history = pd.concat(histories, ignore_index=True)
    dev_predictions = pd.concat(frames, ignore_index=True)
    history.to_csv(Path(config["run_dir"]) / "training_history.csv", index=False)
    dev_predictions.to_csv(Path(config["run_dir"]) / "dev_predictions.csv", index=False)
    return {
        "config": config,
        "run_dir": config["run_dir"],
        "encoder_dim": encoder_dim,
        "records": records,
        "comparison": comparison,
        "history": history,
        "dev_predictions": dev_predictions,
        "selected": selected,
        "tie": tie,
        "fingerprint": features["fingerprint"],
    }


def run_consistency(features, results, config=None):
    """Train H1 and the better of H4/H5 with lambda 0 and lambda 0.1 on the same supervised draws."""
    config = config or results["config"]
    data_triplets = features.get("triplets")
    if data_triplets is None:
        data_triplets = []
    run_dir = Path(config["run_dir"]) / "consistency"
    save_json(
        run_dir / "alignment.json",
        {"accepted": len(data_triplets), "note": "Triplets are indices into the active training rows."},
    )
    if not data_triplets:
        print("No verified triplet is inside the active training rows. Consistency training was not run.")
        return pd.DataFrame()
    records = results["records"]
    cross = [row for row in records if row["head"] in {"H4", "H5"}]
    if not cross:
        print("Consistency comparison needs a trained H4 or H5.")
        return pd.DataFrame()
    best_cross = min(cross, key=lambda row: (row["best_macro"], row["parameters"]))["head"]
    frames = []
    for head_id in ("H1", best_cross):
        for lam in (0.0, float(config["consistency_lambda"])):
            result = fit_head(
                head_id,
                features["rows"]["train"],
                features["features"]["train"],
                features["rows"]["dev"],
                features["features"]["dev"],
                seed=config["seeds"][0],
                epochs=config["epochs"],
                batch_size=config["batch_size"],
                patience=config["patience"],
                out_dir=run_dir / head_id / f"lambda_{lam}",
                encoder_dim=features["encoder_dim"],
                triplets=data_triplets,
                lambda_cl=lam,
                consistency_passes=True,
                triplets_per_step=config["triplets_per_step"],
                head_lr=config["head_lr"],
                logsigma_lr=config["logsigma_lr"],
                weight_decay=config["weight_decay"],
                warmup_ratio=config["warmup_ratio"],
                max_grad_norm=config["max_grad_norm"],
                fingerprint=features["fingerprint"],
                config=config,
            )
            frames.append(
                {
                    "head": head_id,
                    "lambda": lam,
                    "best_macro": result["best_macro"],
                    "updates": result["updates"],
                    "epochs_ran": result["epochs_ran"],
                }
            )
    table = pd.DataFrame(frames)
    table.to_csv(run_dir / "metrics.csv", index=False)
    print(table.to_string(index=False))
    return table


def _language_ids(dataset_id):
    from src.data import DATASET_ORDER, LANGUAGE_ORDER

    mapping = torch.tensor(
        [LANGUAGE_ORDER.index(name.split("_", 1)[0]) for name in DATASET_ORDER],
        device=dataset_id.device,
    )
    return mapping[dataset_id]


def _live_predictions(encoder, head, rows, tokenizer, config):
    device = next(encoder.parameters()).device
    encodings, _stats = _encodings_for(rows, config, tokenizer)
    matrix = _matrix_from_encodings(
        rows, encodings, encoder, tokenizer, int(tokenizer.cls_token_id), config, device
    )
    return predict_head(head, matrix, *ids_from_rows(rows), batch_size=int(config["finetune"]["eval_batch"]))


def _joint_optimizer(encoder, head, logsigma, config):
    tune = config["finetune"]
    return make_optimizer(
        [(encoder, tune["encoder_lr"]), (head, tune["head_lr"])],
        tune["head_lr"],
        config["weight_decay"],
        logsigma,
        tune["logsigma_lr"],
    )


def joint_finetune(encoder, tokenizer, warmup, train_rows, dev_rows, head_id, config):
    tune = config["finetune"]
    device = next(encoder.parameters()).device
    pretrained = clone_state(encoder)
    encoder.load_state_dict(pretrained)
    head = build_head(head_id, encoder.config.hidden_size).to(device)
    logsigma = GlobalLogSigma().to(device)
    head.load_state_dict(warmup["head_state"])
    logsigma.load_state_dict(warmup["logsigma_state"])
    warmup_raw = _live_predictions(encoder, head, dev_rows, tokenizer, config)
    _table, warmup_macro = score_rows(dev_rows, warmup_raw)
    encoder.requires_grad_(True)
    optimizer = _joint_optimizer(encoder, head, logsigma, config)
    encodings, _stats = _encodings_for(train_rows, config, tokenizer)
    data = EncodedAspectDataset(train_rows, encodings, include_labels=True)
    micro, accum = int(tune["micro_batch"]), int(tune["grad_accum"])
    updates_per_epoch = math.ceil(math.ceil(len(train_rows) / micro) / accum)
    scheduler, _lambda = build_scheduler(optimizer, tune["joint_epochs"] * updates_per_epoch, config["warmup_ratio"])
    use_amp = device.type == "cuda"
    if device.type == "mps":
        print("Joint fine-tuning on MPS uses FP32. The CUDA FP16 scaler is not used.")
    scaler = torch.amp.GradScaler("cuda", init_scale=256, growth_interval=2000) if use_amp else None
    parameters = [
        param
        for param in list(encoder.parameters()) + list(head.parameters()) + list(logsigma.parameters())
        if param.requires_grad
    ]
    best_macro = math.inf
    best_state = None
    stale = 0
    nominal = micro * accum
    encoder_before = clone_state(encoder)
    for epoch in range(int(tune["joint_epochs"])):
        encoder.train()
        head.train()
        loader = DataLoader(
            data,
            batch_size=micro,
            sampler=balanced_sampler(train_rows, alpha=config["alpha"], seed=config["seeds"][0], epoch=epoch),
            collate_fn=make_collate(tokenizer.pad_token_id),
        )
        optimizer.zero_grad(set_to_none=True)
        window = micros = epoch_updates = 0
        for batch in loader:
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                hidden = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
            features, _empty = pool_hidden(hidden.float(), batch, int(tokenizer.cls_token_id))
            prediction = head(features, batch["dataset_id"], _language_ids(batch["dataset_id"])).predictions
            loss = logsigma.loss(prediction, batch["labels"].float()) * (batch["input_ids"].shape[0] / nominal)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                window = 0
                continue
            (scaler.scale(loss) if use_amp else loss).backward()
            window += int(batch["input_ids"].shape[0])
            micros += 1
            if micros % accum == 0:
                ok, _norm = apply_scaled_step(scaler, optimizer, scheduler, parameters, config["max_grad_norm"], window, nominal)
                epoch_updates += int(ok)
                window = 0
        if window:
            ok, _norm = apply_scaled_step(scaler, optimizer, scheduler, parameters, config["max_grad_norm"], window, nominal)
            epoch_updates += int(ok)
        if epoch_updates == 0:
            raise RuntimeError(f"{head_id} joint epoch {epoch + 1} made no finite optimizer update.")
        raw = _live_predictions(encoder, head, dev_rows, tokenizer, config)
        _table, macro = score_rows(dev_rows, raw)
        print(f"{head_id} joint epoch {epoch + 1} live dev {macro:.6f}")
        if macro < best_macro:
            best_macro = float(macro)
            stale = 0
            best_state = (clone_state(encoder), clone_state(head), clone_state(logsigma), raw)
        else:
            stale += 1
            if stale >= int(tune["joint_patience"]):
                break
    encoder_changed = not _states_equal(encoder_before, clone_state(encoder))
    if best_state is not None and best_macro < float(warmup_macro):
        encoder.load_state_dict(best_state[0])
        head.load_state_dict(best_state[1])
        logsigma.load_state_dict(best_state[2])
        return {
            "stage": "joint",
            "macro": best_macro,
            "predictions": best_state[3],
            "head_state": best_state[1],
            "logsigma_state": best_state[2],
            "encoder_changed": encoder_changed,
        }
    encoder.load_state_dict(pretrained)
    head.load_state_dict(warmup["head_state"])
    logsigma.load_state_dict(warmup["logsigma_state"])
    return {
        "stage": "warmup",
        "macro": float(warmup_macro),
        "predictions": warmup_raw,
        "head_state": warmup["head_state"],
        "logsigma_state": warmup["logsigma_state"],
        "encoder_changed": encoder_changed,
    }


def _states_equal(left, right):
    return all(torch.equal(left[key], right[key]) for key in left)


def finetune_base(data, config=None, heads=None):
    """Warm up a fresh head on a frozen encoder, then joint-tune with a new optimizer.

    The frozen-small cache is not reused. Smoke and synthetic use the tiny stand-in,
    so this does not download mmBERT-base. A corrector fit on small residuals is not applied.
    """
    config = dict(config or data["config"])
    tune = config["finetune"]
    if config["finetune_encoder"] == "tiny":
        tokenizer, encoder, provenance = build_encoder(config, which="tiny")
        # build_encoder(tiny) follows encoder_kind for the benchmark. Force the finetune width.
        if int(encoder.config.hidden_size) != int(config["finetune_hidden"]):
            tokenizer_hidden = int(config["finetune_hidden"])
            encoder = TinyEncoder(hidden=tokenizer_hidden).eval().requires_grad_(False)
            provenance = {"which": "tiny", "revision": "tiny", "hidden_size": tokenizer_hidden, "real_mmbert_loaded": False}
    elif config["finetune_encoder"] == "mmbert-base":
        select_device(config)
        tokenizer, encoder, provenance = build_encoder(config, which="base")
    else:
        raise ValueError(f"Unknown finetune encoder {config['finetune_encoder']}.")
    device = torch.device("cpu" if provenance.get("which") == "tiny" else _device(config))
    encoder.to(device)
    save_json(Path(config["run_dir"]) / "base" / "encoder_provenance.json", provenance)
    train_rows = list(data["active_rows"]["train"])
    holdout = tune["holdout_fold"]
    if holdout is not None:
        held = set(data["folds"].loc[data["folds"]["fold"] == int(holdout), "row_key"])
        train_rows = [row for row in train_rows if row["row_key"] not in held]
        print(f"Reserved fold {holdout}: {len(held)} rows are excluded from encoder and head fitting.")
    requested = list(heads or ("H1",))
    original = clone_state(encoder)
    summaries = []
    dev_frames = []
    for head_id in requested:
        encoder.load_state_dict(original)
        encoder.eval().requires_grad_(False)
        before = clone_state(encoder)
        train_x = _matrix_from_encodings(
            train_rows,
            _encodings_for(train_rows, config, tokenizer)[0],
            encoder,
            tokenizer,
            int(tokenizer.cls_token_id),
            config,
            device,
        )
        dev_x = _matrix_from_encodings(
            data["active_rows"]["dev"],
            _encodings_for(data["active_rows"]["dev"], config, tokenizer)[0],
            encoder,
            tokenizer,
            int(tokenizer.cls_token_id),
            config,
            device,
        )
        if not _states_equal(before, clone_state(encoder)):
            raise RuntimeError("Frozen feature extraction changed the encoder.")
        warmup = fit_head(
            head_id,
            train_rows,
            train_x,
            data["active_rows"]["dev"],
            dev_x,
            seed=config["seeds"][0],
            epochs=int(tune["warmup_epochs"]),
            batch_size=128 if config["mode"] == "full" else config["batch_size"],
            patience=int(tune["warmup_patience"]),
            out_dir=Path(config["run_dir"]) / "base" / head_id / "warmup",
            encoder_dim=encoder.config.hidden_size,
            head_lr=float(tune["warmup_head_lr"]),
            logsigma_lr=float(tune["logsigma_lr"]),
            fingerprint="base-warmup",
            config=config,
        )
        if not _states_equal(before, clone_state(encoder)):
            raise RuntimeError("Head warmup changed the frozen encoder.")
        del train_x, dev_x
        result = joint_finetune(encoder, tokenizer, warmup, train_rows, data["active_rows"]["dev"], head_id, config)
        if tune["refinement"]:
            result = _maybe_refine(encoder, tokenizer, result, train_rows, data["active_rows"]["dev"], head_id, config)
        out = Path(config["run_dir"]) / "base" / head_id
        torch.save(
            {
                "head": result["head_state"],
                "logsigma": result["logsigma_state"],
                "encoder": clone_state(encoder),
                "stage": result["stage"],
                "macro": result["macro"],
            },
            out / "selected.pt",
        )
        frame = prediction_frame(
            data["active_rows"]["dev"], result["predictions"], head_id, config["seeds"][0], "base"
        )
        frame.to_csv(out / "dev_predictions.csv", index=False)
        dev_frames.append(frame)
        summaries.append(
            {
                "head": head_id,
                "stage": result["stage"],
                "dev_macro_rmse": result["macro"],
                "real_mmbert_loaded": bool(provenance.get("real_mmbert_loaded")),
                "encoder_changed_during_joint": bool(result["encoder_changed"]),
            }
        )
        print(head_id, "selected stage", result["stage"], "dev", result["macro"])
    summary = pd.DataFrame(summaries)
    summary.to_csv(Path(config["run_dir"]) / "base" / "stage_comparison.csv", index=False)
    test_predictions = None
    if config["export_submission"]:
        best_name = summary.sort_values("dev_macro_rmse").iloc[0]["head"]
        blob = torch.load(Path(config["run_dir"]) / "base" / best_name / "selected.pt", map_location="cpu", weights_only=False)
        encoder.load_state_dict(blob["encoder"])
        head = build_head(best_name, encoder.config.hidden_size).to(device)
        head.load_state_dict(blob["head"])
        raw = _live_predictions(encoder, head, data["active_rows"]["test"], tokenizer, config)
        test_predictions = prediction_frame(data["active_rows"]["test"], raw, best_name, config["seeds"][0], "base-test")
        test_predictions.to_csv(Path(config["run_dir"]) / "base" / "test_predictions.csv", index=False)
        print(f"Test predictions for {best_name} are ready. They were not used to choose the head or the corrector.")
    return {
        "summary": summary,
        "dev_predictions": pd.concat(dev_frames, ignore_index=True),
        "test_predictions": test_predictions,
        "provenance": provenance,
        "config": config,
    }


def _maybe_refine(encoder, tokenizer, result, train_rows, dev_rows, head_id, config):
    """Continue the selected head on frozen features. A new optimizer is created by fit_head."""
    tune = config["finetune"]
    encoder.requires_grad_(False)
    device = next(encoder.parameters()).device
    train_x = _matrix_from_encodings(
        train_rows, _encodings_for(train_rows, config, tokenizer)[0], encoder, tokenizer,
        int(tokenizer.cls_token_id), config, device,
    )
    dev_x = _matrix_from_encodings(
        dev_rows, _encodings_for(dev_rows, config, tokenizer)[0], encoder, tokenizer,
        int(tokenizer.cls_token_id), config, device,
    )
    refined = fit_head(
        head_id,
        train_rows,
        train_x,
        dev_rows,
        dev_x,
        seed=config["seeds"][0],
        epochs=int(tune["refinement_epochs"]),
        batch_size=config["batch_size"],
        patience=int(tune["refinement_patience"]),
        out_dir=Path(config["run_dir"]) / "base" / head_id / "refinement",
        encoder_dim=encoder.config.hidden_size,
        head_lr=float(tune["refinement_head_lr"]),
        logsigma_lr=float(tune["logsigma_lr"]),
        head_state=result["head_state"],
        logsigma_state=result["logsigma_state"],
        fingerprint="base-refinement",
        config=config,
    )
    raw = refined["dev_raw"]
    _table, macro = score_rows(dev_rows, raw)
    if macro < result["macro"]:
        result = dict(result)
        result["stage"] = "refinement"
        result["macro"] = float(macro)
        result["predictions"] = raw
        result["head_state"] = refined["head_state"]
        result["logsigma_state"] = refined["logsigma_state"]
    return result
