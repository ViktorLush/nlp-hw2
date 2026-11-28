"""Configuration, reproducibility, artifact identity and device handling."""
import copy
import hashlib
import json
import os
import random
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 'mmoe-rc-1'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [json_ready(v) for v in sorted(obj, key=str)]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def fingerprint(value):
    return hashlib.sha256(json.dumps(json_ready(value), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(json_ready(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def package_versions():
    result = {}
    for name in ('torch', 'transformers', 'tokenizers', 'huggingface-hub', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'catboost', 'pyyaml'):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def load_config(mode=None, work_root=None, device=None, config_path=None):
    config = yaml.safe_load(Path(config_path or PROJECT_ROOT / 'configs/final.yaml').read_text())
    config['mode'] = mode or os.getenv('DIMASR_MODE') or config['mode']
    config['device'] = device or os.getenv('DIMASR_DEVICE') or config['device']
    config['paths']['official_repo'] = str((PROJECT_ROOT / os.getenv('DIMASR_DATA_ROOT', config['paths']['official_repo'])).resolve())
    config['paths']['work_root'] = str((PROJECT_ROOT / (work_root or os.getenv('DIMASR_WORK_ROOT') or config['paths']['work_root'])).resolve())
    if config['mode'] not in ('smoke', 'full'):
        raise ValueError('Use smoke (real mmBERT-base subset) or full. Test doubles exist only in tests.')
    if config['mode'] == 'smoke':
        for stage in config['training']['stages'].values():
            stage.update(epochs=1, patience=None, effective_batch=8)
        config['correction'].update(iterations=config['smoke']['correction_iterations'], folds=config['smoke']['correction_folds'])
    validate_config(config)
    return copy.deepcopy(config)


def validate_config(config):
    if config['model']['name'] != 'jhu-clsp/mmBERT-base' or config['model']['hidden_size'] != 768:
        raise ValueError('The final architecture requires mmBERT-base with hidden size 768.')
    if tuple(config['training']['seeds']) != (42, 123):
        raise ValueError('Both independent seeds 42 and 123 are required.')
    if config['precision'] not in ('fp32', 'fp16'):
        raise ValueError('Supported precision: fp32 or CUDA fp16.')
    if config['training']['micro_batch'] < 1 or config['training']['eval_batch'] < 1:
        raise ValueError('Batch sizes must be positive.')
    for name, stage in config['training']['stages'].items():
        if stage['epochs'] < 1 or stage['effective_batch'] < config['training']['micro_batch']:
            raise ValueError(f'Invalid stage {name} batch or epoch budget.')
    fractions = config['partition']['fractions']
    if len(fractions) != 3 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
        raise ValueError('Expected three positive partition fractions summing to one.')
    if config['correction']['folds'] < 2 or config['correction']['iterations'] < 1:
        raise ValueError('Correction requires at least two folds and one iteration.')
    if 0 not in config['correction']['eta_grid']:
        raise ValueError('Correction must include eta zero.')


def select_device(config):
    name = config['device']
    mps = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else ('mps' if mps else 'cpu')
    device = torch.device(name)
    if device.type not in ('cpu', 'mps', 'cuda'):
        raise ValueError(f'Unsupported device {device}')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    if device.type == 'mps' and not mps:
        raise RuntimeError('MPS requested but unavailable.')
    if config['precision'] == 'fp16' and device.type != 'cuda':
        raise ValueError('FP16 requires CUDA; select fp32 for MPS/CPU.')
    return device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def rng_state():
    result = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        result['cuda'] = torch.cuda.get_rng_state_all()
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        result['mps'] = torch.mps.get_rng_state()
    return result


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])
    if 'mps' in state:
        torch.mps.set_rng_state(state['mps'].cpu())


def atomic_torch_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def module_digest(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def run_identity(config, data):
    return fingerprint({'schema': SCHEMA_VERSION, 'config': config, 'data': data['provenance'],
                        'partition': data['partition_fingerprint'], 'versions': package_versions(),
                        'device': str(select_device(config)),
                        'code': {p.name: file_sha256(p) for p in sorted((PROJECT_ROOT / 'src').glob('*.py'))}})
