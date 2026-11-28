"""Seeds, paths, checkpoints and the shared configuration."""

import json
import math
import os
import random
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def set_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def gpu_is_available():
    mps = getattr(torch.backends, "mps", None)
    return torch.cuda.is_available() or (mps is not None and mps.is_available())


def select_device(config=None):
    """CUDA, then Apple MPS, then CPU.

    Synthetic data and the tiny stand-in stay on CPU so a wiring run does not
    occupy the GPU. A mode with require_gpu stops when neither CUDA nor MPS exists.
    """
    if config is not None and (config.get("mode") == "synthetic" or config.get("encoder_kind") == "tiny"):
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    if config is not None and config.get("require_gpu"):
        raise RuntimeError(
            "This mode expects a GPU, and neither CUDA nor MPS is available. "
            "Smoke and synthetic can run on CPU."
        )
    return torch.device("cpu")


def release_cached_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def file_sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if not math.isfinite(value) else value
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def package_versions(names):
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def _pick(overlay, section, key):
    if key in overlay:
        return overlay[key]
    if key in section:
        return section[key]
    raise KeyError(key)


def load_config(mode=None, work_root=None, config_path=None):
    """Load configs/default.yaml and apply one mode overlay.

    An explicit `mode` wins, then the DIMASR_MODE environment variable, then
    the file. The returned dict is the only configuration the experiment reads.
    """
    path = Path(config_path) if config_path else CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    chosen = mode or os.environ.get("DIMASR_MODE") or raw["mode"]
    if chosen not in raw["modes"]:
        known = ", ".join(raw["modes"])
        raise ValueError(f"Unknown mode {chosen!r}. Expected one of: {known}.")
    overlay = dict(raw["modes"][chosen])
    training = raw["training"]
    features = raw["features"]
    correction = raw["correction"]
    finetune = raw["finetune"]
    oof = raw["oof"]
    consistency = raw["consistency"]

    if work_root:
        root = Path(work_root)
    elif os.environ.get("DIMASR_WORK_ROOT"):
        root = Path(os.environ["DIMASR_WORK_ROOT"])
    elif Path("/kaggle/working").is_dir():
        root = Path("/kaggle/working/dimasr_runs")
    else:
        root = Path(raw["paths"]["work_root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    config = {
        "mode": chosen,
        "project_root": PROJECT_ROOT,
        "config_path": path,
        "work_root": root,
        "official_repo": PROJECT_ROOT / raw["paths"]["official_repo"],
        "pins": dict(raw["pins"]),
        "data_contract": dict(raw["data_contract"]),
        "epochs": int(_pick(overlay, training, "epochs")),
        "seeds": tuple(int(seed) for seed in _pick(overlay, training, "seeds")),
        "batch_size": int(_pick(overlay, training, "batch_size")),
        "patience": int(_pick(overlay, training, "patience")),
        "min_delta": float(_pick(overlay, training, "min_delta")),
        "head_lr": float(_pick(overlay, training, "head_lr")),
        "logsigma_lr": float(_pick(overlay, training, "logsigma_lr")),
        "weight_decay": float(_pick(overlay, training, "weight_decay")),
        "warmup_ratio": float(_pick(overlay, training, "warmup_ratio")),
        "max_grad_norm": float(_pick(overlay, training, "max_grad_norm")),
        "alpha": float(training["alpha"]),
        "tie_delta": float(training["tie_delta"]),
        "heads": tuple(_pick(overlay, training, "heads")),
        "max_length": int(_pick(overlay, features, "max_length")),
        "compare_length": int(features["compare_length"]),
        "eval_batch": int(_pick(overlay, features, "eval_batch")),
        "pooling": features["pooling"],
        "precision": features["precision"],
        "dataset_dim": int(features["dataset_dim"]),
        "consistency_lambda": float(consistency["lambda"]),
        "triplets_per_step": int(consistency["triplets_per_step"]),
        "oof_folds": int(overlay.get("oof_folds", oof["folds"])),
        "oof_epochs": int(overlay.get("oof_epochs", oof["epochs"])),
        "oof_seed": int(oof["seed"]),
        "encoder_kind": overlay["encoder_kind"],
        "finetune_encoder": overlay["finetune_encoder"],
        "benchmark_hidden": int(overlay["benchmark_hidden"]),
        "finetune_hidden": int(overlay["finetune_hidden"]),
        "records_per_dataset": overlay.get("records_per_dataset"),
        "export_submission": bool(overlay["export_submission"]),
        "require_gpu": bool(overlay["require_gpu"]),
        "correction": {
            "eta": tuple(float(value) for value in correction["eta"]),
            "shrink": float(correction["shrink"]),
            "ridge_alpha": float(correction["ridge_alpha"]),
            "forest_trees": int(correction["forest_trees"]),
            "forest_depth": int(correction["forest_depth"]),
            "forest_min_leaf": int(correction["forest_min_leaf"]),
            "catboost_iterations": int(_pick(overlay, correction, "catboost_iterations")),
            "catboost_depth": int(correction["catboost_depth"]),
            "catboost_lr": float(correction["catboost_lr"]),
            "catboost_l2": float(correction["catboost_l2"]),
            "early_stopping_rounds": int(correction["early_stopping_rounds"]),
            "thread_count": int(correction["thread_count"]),
            "seed": int(correction["seed"]),
        },
        "finetune": {
            "warmup_epochs": int(overlay.get("finetune_warmup_epochs", finetune["warmup_epochs"])),
            "warmup_patience": int(finetune["warmup_patience"]),
            "warmup_head_lr": float(finetune["warmup_head_lr"]),
            "joint_epochs": int(overlay.get("finetune_joint_epochs", finetune["joint_epochs"])),
            "joint_patience": int(finetune["joint_patience"]),
            "encoder_lr": float(finetune["encoder_lr"]),
            "head_lr": float(finetune["head_lr"]),
            "logsigma_lr": float(finetune["logsigma_lr"]),
            "micro_batch": int(overlay.get("finetune_micro_batch", finetune["micro_batch"])),
            "grad_accum": int(finetune["grad_accum"]),
            "eval_batch": int(finetune["eval_batch"]),
            "refinement": bool(finetune["refinement"]),
            "refinement_epochs": int(finetune["refinement_epochs"]),
            "refinement_patience": int(finetune["refinement_patience"]),
            "refinement_head_lr": float(finetune["refinement_head_lr"]),
            "holdout_fold": finetune["holdout_fold"],
        },
    }
    return config


def zip_analysis(run_dir):
    """Pack the small tables and figures. Checkpoints and feature caches stay out."""
    import zipfile

    run_dir = Path(run_dir)
    destination = run_dir / "analysis_bundle.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(run_dir.rglob("*")):
            if not path.is_file() or path == destination:
                continue
            if path.suffix.lower() not in {".csv", ".json", ".png"}:
                continue
            if "features" in path.parts:
                continue
            archive.write(path, path.relative_to(run_dir).as_posix())
    return destination


def create_run_dir(config):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    run_dir = Path(config["work_root"]) / f"mmbert_{config['mode']}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    config = dict(config)
    config["run_dir"] = run_dir
    return config
