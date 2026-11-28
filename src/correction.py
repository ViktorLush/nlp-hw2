"""Grouped calibration CV for optional, checkpoint-bound CatBoost residual correction."""
import json
import pickle
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.data import connected_groups, gold_from_rows, grouped_folds
from src.evaluation import score_rows
from src.utils import file_sha256, fingerprint, save_json

CATEGORICAL = ['language', 'dataset', 'domain']
BASIC = ['raw_v', 'raw_a']
STRUCTURAL = ['sentence_chars', 'aspect_chars', 'sentence_words', 'aspect_words', 'supplied_aspects',
              'tokens', 'aspect_tokens', 'sentence_tokens', 'fragmentation', 'aspect_occurrences', 'truncated']
GATES = [f'gate_{axis}_{i}' for axis in ('v', 'a') for i in range(8)]
SUMMARIES = [f'gate_{axis}_{stat}' for axis in ('v', 'a') for stat in ('entropy', 'max', 'gap')]


def feature_bundle(rows, inference, encodings, checkpoint):
    if inference['row_keys'] != [r['row_key'] for r in rows] or len(rows) != len(encodings):
        raise RuntimeError('Correction features are not aligned with the exact inference rows.')
    counts = Counter((r['dataset'], r['sample_id']) for r in rows)
    table = []
    for i, (row, enc) in enumerate(zip(rows, encodings)):
        sentence_tokens = sum(enc['sentence_mask'])
        words = len(row['text'].split()) if row['language'] not in ('zho', 'jpn') else np.nan
        item = {k: str(row[k]) for k in CATEGORICAL}
        item.update(raw_v=float(inference['raw'][i, 0]), raw_a=float(inference['raw'][i, 1]),
                    sentence_chars=len(row['text']), aspect_chars=len(row['aspect']), sentence_words=words,
                    aspect_words=len(row['aspect'].split()) if row['language'] not in ('zho', 'jpn') else np.nan,
                    supplied_aspects=counts[(row['dataset'], row['sample_id'])], tokens=len(enc['input_ids']),
                    aspect_tokens=sum(enc['aspect_mask']), sentence_tokens=sentence_tokens,
                    fragmentation=sentence_tokens / words if words > 0 else np.nan,
                    aspect_occurrences=row['text'].casefold().count(row['aspect'].casefold()), truncated=enc['truncated'])
        for axis in ('v', 'a'):
            gates = np.asarray(inference[f'gates_{axis}'][i], dtype=float)
            if gates.shape != (8,) or not np.isclose(gates.sum(), 1, atol=1e-5) or (gates < 0).any():
                raise RuntimeError('Invalid MMoE gate features.')
            item.update({f'gate_{axis}_{j}': float(g) for j, g in enumerate(gates)})
            item[f'gate_{axis}_entropy'] = float(-(gates * np.log(np.maximum(gates, 1e-12))).sum())
            item[f'gate_{axis}_max'] = float(gates.max())
            item[f'gate_{axis}_gap'] = float(np.sort(gates)[-1] - np.sort(gates)[-2])
        table.append(item)
    contextual = np.asarray(inference['contextual'], dtype=np.float32)
    if contextual.ndim != 2 or len(contextual) != len(rows) or not np.isfinite(contextual).all():
        raise RuntimeError('Invalid contextual correction representation.')
    return {'frame': pd.DataFrame(table), 'contextual': contextual, 'checkpoint': checkpoint,
            'row_keys': inference['row_keys']}


def take(bundle, indices):
    return {**bundle, 'frame': bundle['frame'].iloc[indices].reset_index(drop=True),
            'contextual': bundle['contextual'][indices], 'row_keys': [bundle['row_keys'][i] for i in indices]}


class Design:
    def __init__(self, name, components=32):
        if name not in ('F1', 'F2', 'F3'):
            raise ValueError(name)
        self.name, self.components, self.pca = name, components, None
        self.columns = BASIC + CATEGORICAL + (STRUCTURAL if name in ('F2', 'F3') else []) + (GATES + SUMMARIES if name == 'F3' else [])
        self.input_columns = None
        self.fit_row_keys = []

    def fit(self, bundle):
        self.input_columns = list(bundle['frame'].columns)
        self.fit_row_keys = list(bundle['row_keys'])  # provenance only, never passed to CatBoost
        if self.name == 'F3':
            size = min(self.components, len(bundle['frame'])-1, bundle['contextual'].shape[1])
            if size < 1:
                raise ValueError('PCA requires at least two fitting examples.')
            self.pca = PCA(n_components=size, svd_solver='randomized', random_state=2026)
            self.pca.fit(bundle['contextual'])
        return self

    def transform(self, bundle):
        if list(bundle['frame'].columns) != self.input_columns:
            raise RuntimeError('Training/inference categorical or numeric schema drift.')
        values = bundle['frame'][self.columns].copy()
        for key in CATEGORICAL:
            values[key] = values[key].fillna('__MISSING__').astype(str)
        if self.pca is not None:
            matrix = self.pca.transform(bundle['contextual'])
            for j in range(matrix.shape[1]):
                values[f'pca_{j:02d}'] = matrix[:, j]
        return values


def fit_weights(datasets, balanced):
    if not balanced:
        return None, None
    counts = Counter(datasets)
    mapping = {d: 1.0/n for d, n in counts.items()}
    norm = np.mean([mapping[d] for d in datasets])
    mapping = {d: w/norm for d, w in mapping.items()}
    return np.array([mapping[d] for d in datasets]), mapping


def bias_fit(rows, residual):
    datasets = np.array([r['dataset'] for r in rows])
    return {'global': residual.mean(0).tolist(),
            'datasets': {d: residual[datasets == d].mean(0).tolist() for d in sorted(set(datasets))}}


def bias_predict(model, rows):
    return np.array([model['datasets'].get(r['dataset'], model['global']) for r in rows])


def apply_eta(raw, residual, eta):
    raw, residual = np.asarray(raw), np.asarray(residual)
    if raw.shape != residual.shape or raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(residual).all():
        raise RuntimeError('Invalid residual correction shape/values.')
    if tuple(eta) == (0, 0):
        return raw.copy()
    return np.clip(raw + np.asarray(eta) * residual, 1, 9)


def select_eta(rows, raw, residual, grid):
    best_eta, best_score = (0.0, 0.0), score_rows(rows, raw)[1]
    # Stable ordering prefers no/smaller correction on exact metric ties.
    for eta in sorted(product(grid, repeat=2), key=lambda p: (sum(p), p)):
        score = score_rows(rows, apply_eta(raw, residual, eta))[1]
        if score < best_score - 1e-12:
            best_eta, best_score = tuple(map(float, eta)), score
    return best_eta, best_score


def cat_model(config, seed, iterations):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(loss_function='RMSE', task_type='CPU', iterations=int(iterations),
        depth=config['depth'], learning_rate=config['learning_rate'], l2_leaf_reg=config['l2_leaf_reg'],
        random_seed=seed, thread_count=config['thread_count'], verbose=False, allow_writing_files=False,
        allow_const_label=True)


def fit_models(bundle, target, name, balanced, cfg, seed, iterations, validation=None):
    design = Design(name, cfg['pca_components']).fit(bundle)
    values = design.transform(bundle)
    weights, lookup = fit_weights(values['dataset'], balanced)
    models = []
    for axis in range(2):
        model = cat_model(cfg, seed, iterations[axis])
        kwargs = {}
        if validation is not None:
            from catboost import Pool
            vb, vy = validation
            vx = design.transform(vb)
            vw = None if lookup is None else [lookup[d] for d in vx['dataset']]
            kwargs.update(eval_set=Pool(vx, vy[:, axis], cat_features=CATEGORICAL, weight=vw),
                          early_stopping_rounds=cfg['early_stopping_rounds'])
        model.fit(values, target[:, axis], cat_features=CATEGORICAL, sample_weight=weights, **kwargs)
        models.append(model)
    return {'kind': 'catboost', 'design': design, 'models': models,
            'iterations': [max(1, int(m.tree_count_)) for m in models]}


def residual_predict(payload, bundle, rows):
    if payload['kind'] == 'raw':
        return np.zeros((len(rows), 2))
    if payload['kind'] == 'bias':
        return bias_predict(payload['bias'], rows)
    values = payload['design'].transform(bundle)
    return np.column_stack([m.predict(values) for m in payload['models']])


def calibrate(rows, bundle, config, seed, directory):
    """All fitting, eta/feature/weight/iteration selection uses calibration only."""
    cfg = config['correction']
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(r['split'] != 'train' for r in rows):
        raise RuntimeError('Corrector fitting accepts original-train calibration rows only.')
    raw = bundle['frame'][BASIC].to_numpy()
    residual = gold_from_rows(rows).astype(float) - raw
    if not cfg['enabled']:
        choice = {'candidate': 'raw', 'eta': [0, 0], 'macro_rmse': score_rows(rows, raw)[1], 'complexity': 0}
        payload = {'kind': 'raw', 'checkpoint': bundle['checkpoint'], 'eta': [0, 0],
                   'selection': choice, 'seed': seed, 'status': 'correction_disabled',
                   'calibration_rows': fingerprint(bundle['row_keys'])}
        save_corrector(directory / 'selected', payload)
        save_json(directory / 'selection.json', {'chosen': choice, 'candidates': [choice], 'folds': []})
        return payload
    folds = grouped_folds(rows, cfg['folds'], config['partition']['seed'], full=config['mode'] == 'full')
    groups = connected_groups(rows)
    pd.DataFrame({'row_key': bundle['row_keys'], 'group': groups, 'fold': folds}).to_csv(directory / 'folds.csv', index=False)
    oof = {'raw': np.zeros_like(raw), 'bias': np.zeros_like(raw)}
    candidates = [('F1', False), ('F1', True), ('F2', False), ('F2', True), ('F3', False), ('F3', True)] if cfg['enabled'] else []
    for name, balanced in candidates:
        oof[f'{name}_{"balanced" if balanced else "natural"}'] = np.full_like(raw, np.nan)
    iterations = {key: [] for key in oof}
    fold_audit = []
    for fold in sorted(set(folds)):
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        assert not set(groups[fit]) & set(groups[held])
        fit_rows = [rows[i] for i in fit]
        oof['bias'][held] = bias_predict(bias_fit(fit_rows, residual[fit]), [rows[i] for i in held])
        inner = None
        if candidates:
            try:
                inner_folds = grouped_folds(fit_rows, 5, config['partition']['seed']+int(fold)+1, full=config['mode'] == 'full')
                inner = (fit[inner_folds != 0], fit[inner_folds == 0])
            except (ValueError, RuntimeError):
                if config['mode'] == 'full':
                    raise
                print(f'Smoke fold {fold}: no valid inner groups; fixed CatBoost schedule.', flush=True)
        entry = {'fold': int(fold), 'outer_held': [bundle['row_keys'][i] for i in held],
                 'fit': [bundle['row_keys'][i] for i in fit], 'fixed_schedule': inner is None, 'pca': {}}
        if inner is not None:
            a, b = inner
            assert not set(groups[a]) & (set(groups[b]) | set(groups[held]))
            entry.update(inner_fit=[bundle['row_keys'][i] for i in a], inner_valid=[bundle['row_keys'][i] for i in b])
        for name, balanced in candidates:
            key = f'{name}_{"balanced" if balanced else "natural"}'
            trees = [cfg['iterations']] * 2
            if inner is not None:
                a, b = inner
                probe = fit_models(take(bundle, a), residual[a], name, balanced, cfg, seed, trees,
                                   validation=(take(bundle, b), residual[b]))
                trees = probe['iterations']
                if name == 'F3':
                    entry['pca'][key+'_inner_fit'] = probe['design'].fit_row_keys
            fitted = fit_models(take(bundle, fit), residual[fit], name, balanced, cfg, seed, trees)
            if name == 'F3':
                entry['pca'][key] = {'fit_row_keys': fitted['design'].fit_row_keys,
                                     'components': int(fitted['design'].pca.n_components_)}
            oof[key][held] = residual_predict(fitted, take(bundle, held), [rows[i] for i in held])
            iterations[key].append(trees)
        fold_audit.append(entry)
    report = []
    for complexity, (key, prediction) in enumerate(oof.items()):
        if not np.isfinite(prediction).all():
            raise RuntimeError(f'Incomplete held-out calibration predictions: {key}')
        eta, score = select_eta(rows, raw, prediction, cfg['eta_grid'])
        report.append({'candidate': key, 'eta': list(eta), 'macro_rmse': score, 'complexity': complexity})
        np.save(directory / f'{key}_heldout_residual.npy', prediction, allow_pickle=False)
    chosen = min(report, key=lambda r: (round(r['macro_rmse'], 12), r['complexity']))
    payload = {'kind': 'raw'}
    key = chosen['candidate']
    if key == 'bias' and any(chosen['eta']):
        payload = {'kind': 'bias', 'bias': bias_fit(rows, residual)}
    elif key not in ('raw', 'bias') and any(chosen['eta']):
        name, weighting = key.split('_')
        trees = np.maximum(1, np.rint(np.median(iterations[key], axis=0))).astype(int).tolist()
        payload = fit_models(bundle, residual, name, weighting == 'balanced', cfg, seed, trees)
        payload['weighting'] = weighting
    if payload['kind'] == 'raw':
        chosen = report[0]
    payload.update(checkpoint=bundle['checkpoint'], eta=chosen['eta'], selection=chosen,
                   calibration_rows=fingerprint(bundle['row_keys']), seed=seed,
                   folds=int(max(folds)+1), status='selected_on_calibration' if payload['kind'] != 'raw' else 'raw_retained')
    save_json(directory / 'selection.json', {'chosen': chosen, 'candidates': report, 'folds': fold_audit,
                                             'iteration_policy': 'median of fold-local inner-selected tree counts, refit on all calibration'})
    save_corrector(directory / 'selected', payload)
    reloaded = load_corrector(directory / 'selected', bundle['checkpoint'])
    np.testing.assert_allclose(apply_corrector(reloaded, bundle, rows), apply_corrector(payload, bundle, rows), rtol=0, atol=1e-8)
    return reloaded


def apply_corrector(payload, bundle, rows):
    if payload['checkpoint'] != bundle['checkpoint'] or bundle['row_keys'] != [r['row_key'] for r in rows]:
        raise RuntimeError('Corrector checkpoint or row identity mismatch.')
    return apply_eta(bundle['frame'][BASIC].to_numpy(), residual_predict(payload, bundle, rows), payload['eta'])


def save_corrector(directory, payload):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {k: v for k, v in payload.items() if k not in ('models', 'design')}
    metadata['artifacts'] = {}
    if payload['kind'] == 'catboost':
        design_path = directory / 'design.pkl'
        design_path.write_bytes(pickle.dumps(payload['design']))
        metadata['schema'] = {'features': payload['design'].columns, 'categorical': CATEGORICAL,
                              'pca_components': None if payload['design'].pca is None else int(payload['design'].pca.n_components_)}
        metadata['artifacts']['design.pkl'] = file_sha256(design_path)
        for axis, model in enumerate(payload['models']):
            path = directory / f'axis{axis}.cbm'
            model.save_model(str(path))
            metadata['artifacts'][path.name] = file_sha256(path)
    save_json(directory / 'metadata.json', metadata)


def load_corrector(directory, checkpoint):
    directory = Path(directory)
    payload = json.loads((directory / 'metadata.json').read_text())
    if payload['checkpoint'] != checkpoint:
        raise RuntimeError('Corrector belongs to a different neural checkpoint.')
    for name, expected in payload['artifacts'].items():
        if file_sha256(directory / name) != expected:
            raise RuntimeError(f'Corrector artifact hash mismatch: {name}')
    if payload['kind'] == 'catboost':
        from catboost import CatBoostRegressor
        # Only trusted locally generated preprocessing is loaded.
        payload['design'] = pickle.loads((directory / 'design.pkl').read_bytes())
        payload['models'] = []
        for axis in range(2):
            model = CatBoostRegressor()
            model.load_model(str(directory / f'axis{axis}.cbm'))
            payload['models'].append(model)
    return payload
