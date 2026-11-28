"""The sole notebook's modular execution path; also callable for smoke/verification."""
import argparse
import gc
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.correction import apply_corrector, calibrate, feature_bundle, load_corrector
from src.data import DATASET_ORDER, prepare_data
from src.encoder import tokenize_rows
from src.evaluation import run_official_evaluator, score_rows
from src.model import initialize_model
from src.submission import bundles_for_rows, export_predictions, make_submission, validate_archive, write_jsonl
from src.training import load_checkpoint, predict, train_neural
from src.utils import (file_sha256, fingerprint, module_digest, package_versions, run_identity,
                       save_json, select_device, set_seed)


def prepare_run(config, run_dir=None):
    data = prepare_data(config)
    identity = run_identity(config, data)
    directory = Path(run_dir) if run_dir else Path(config['paths']['work_root']) / f"{config['mode']}_{identity[:16]}"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / 'run.json'
    if marker.exists() and json.loads(marker.read_text())['identity'] != identity:
        raise RuntimeError('Run identity changed; choose a new directory. Stale artifacts cannot be reused.')
    data.update(run_dir=directory, identity=identity)
    save_json(marker, {'identity': identity, 'mode': config['mode'], 'config': config, 'data': data['provenance'],
                       'partition': data['partition_fingerprint'], 'versions': package_versions(), 'device': str(select_device(config))})
    data['manifest'].to_csv(directory / 'partition_manifest.csv', index=False)
    save_json(directory / 'data_audit.json', data['report'])
    save_json(directory / 'active_rows.json', {p: [r['row_key'] for r in rows] for p, rows in data['active'].items()})
    print(f"{config['mode']} | {select_device(config)} | {directory}\nActive rows: {data['report']['active_counts']}", flush=True)
    return data


def sanity_check(data):
    """Real model initialization and forward pass; no training starts here."""
    config = data['config']
    set_seed(42)
    tokenizer, model, provenance = initialize_model(config)
    model.to(select_device(config))
    rows = data['active']['neural_train'][:2]
    enc = tokenize_rows(rows, tokenizer, config['model']['max_length'])
    result = predict(model, tokenizer, rows, enc, config)
    if result['contextual'].shape != (len(rows), 1536):
        raise RuntimeError('Unexpected mmBERT-base contextual width.')
    save_json(data['run_dir'] / 'model_provenance.json', provenance)
    print('Real mmBERT-base sanity check: 768 hidden, 1568 head input, eight normalized experts.', flush=True)
    del model
    release_memory()
    return provenance


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def save_predictions(path, rows, raw, checkpoint, corrected=None):
    frame = pd.DataFrame({'row_key': [r['row_key'] for r in rows], 'dataset': [r['dataset'] for r in rows],
                          'sample_id': [r['sample_id'] for r in rows], 'aspect': [r['aspect'] for r in rows],
                          'raw_v': raw[:, 0], 'raw_a': raw[:, 1], 'checkpoint': checkpoint})
    if corrected is not None:
        frame['corrected_v'], frame['corrected_a'] = corrected[:, 0], corrected[:, 1]
    frame.to_csv(path, index=False)


def train_and_calibrate(data, action='train'):
    """Neural fitting never receives calibration/dev/test as train/validation data."""
    if action not in ('train', 'inference'):
        raise ValueError('action must be train or inference.')
    config = data['config']
    results = []
    for seed in config['training']['seeds']:
        directory = data['run_dir'] / f'seed{seed}'
        directory.mkdir(parents=True, exist_ok=True)
        set_seed(seed)
        tokenizer, model, provenance = initialize_model(config)
        model.to(select_device(config))
        seed_identity = fingerprint({'run': data['identity'], 'seed': seed, 'model': provenance})
        # Fixed tokenizer is pretrained; no vocabulary/preprocessing is learned from calibration.
        encodings = {p: tokenize_rows(rows, tokenizer, config['model']['max_length']) for p, rows in data['active'].items() if p != 'test'}
        selected = directory / 'selected.pt'
        if action == 'inference':
            if not selected.exists():
                raise FileNotFoundError(f'Inference requires completed neural checkpoints: {selected}')
            summary = load_checkpoint(selected, model, seed_identity, select_device(config))['summary']
            model.encoder_trainable = False
            model.eval().requires_grad_(False)
        else:
            summary = train_neural(model, tokenizer, data, encodings, config, seed, directory, seed_identity)
        checkpoint = file_sha256(selected)
        if module_digest(model) != summary['frozen_model_digest']:
            raise RuntimeError('Frozen neural checkpoint state mismatch.')
        save_json(directory / 'model_provenance.json', provenance)
        corrector_path = directory / 'correction' / 'selected'
        if (corrector_path / 'metadata.json').exists():
            corrector = load_corrector(corrector_path, checkpoint)
        elif action == 'inference':
            raise FileNotFoundError('Inference requires a completed calibration-selected corrector artifact.')
        else:
            calibration = data['active']['calibration']
            inference = predict(model, tokenizer, calibration, encodings['calibration'], config)
            features = feature_bundle(calibration, inference, encodings['calibration'], checkpoint)
            corrector = calibrate(calibration, features, config, seed, directory / 'correction')
        dev = data['active']['dev']
        inference = predict(model, tokenizer, dev, encodings['dev'], config)
        features = feature_bundle(dev, inference, encodings['dev'], checkpoint)
        corrected = apply_corrector(corrector, features, dev)
        save_predictions(directory / 'dev_predictions.csv', dev, inference['raw'], checkpoint, corrected)
        if module_digest(model) != summary['frozen_model_digest']:
            raise RuntimeError('Neural model changed after calibration began.')
        results.append({'seed': seed, 'checkpoint': checkpoint, 'identity': seed_identity, 'summary': summary,
                        'real_model': provenance['real_mmbert'], 'raw': inference['raw'], 'corrected': corrected,
                        'corrector_selected': corrector['kind'] != 'raw', 'correction': corrector['selection']})
        del model, corrector, encodings, inference, features
        release_memory()
    return results


def official_dev_score(data, predictions, directory):
    """Score every dataset with the immutable official CLI and assert local parity."""
    rows = data['active']['dev']
    directory = Path(directory)
    bundles, _ = export_predictions(rows, predictions, [r['row_key'] for r in rows], directory)
    table, local_macro = score_rows(rows, predictions)
    metrics = []
    for name in DATASET_ORDER:
        if data['config']['mode'] == 'full':
            gold = Path(data['bundles']['dev'][name]['source_path'])
        else:
            # Genuine dev subset, explicitly labeled as smoke; no test labels enter.
            gold = directory / f'smoke_gold_{name}.jsonl'
            bundle = bundles[name]
            gold_records = []
            for rec in bundle['records']:
                instances = [r for r in bundle['instances'] if r['sample_id'] == rec['sample_id']]
                gold_records.append({'ID': rec['sample_id'], 'Aspect_VA': [
                    {'Aspect': r['aspect'], 'VA': f"{r['valence']}#{r['arousal']}"} for r in instances]})
            write_jsonl(gold, gold_records)
        scored, log = run_official_evaluator(data['evaluator_path'], gold, directory / f'pred_{name}.jsonl')
        (directory / f'{name}_evaluator.txt').write_text(log)
        expected = float(table.set_index('dataset').loc[name, 'rmse_va'])
        if abs(scored['RMSE_VA'] - expected) > 1e-8:
            raise RuntimeError(f'Official/local metric disagreement for {name}.')
        metrics.append(scored['RMSE_VA'])
    macro = float(np.mean(metrics))
    if abs(macro - local_macro) > 1e-8:
        raise RuntimeError('Official macro parity failed.')
    table.to_csv(directory / 'per_dataset_metrics.csv', index=False)
    return macro


def evaluate_and_select(data, results):
    decisions = []
    for result in results:
        seed = result['seed']
        directory = data['run_dir'] / f'seed{seed}'
        raw = official_dev_score(data, result['raw'], directory / 'official_dev_raw')
        candidate = official_dev_score(data, result['corrected'], directory / 'official_dev_candidate') if result['corrector_selected'] else raw
        corrected = result['corrector_selected'] and candidate < raw - 1e-12
        decision = {'seed': seed, 'raw_macro': raw, 'candidate_macro': candidate,
                    'retained': 'corrected' if corrected else 'raw', 'retained_macro': candidate if corrected else raw,
                    'checkpoint': result['checkpoint'], 'identity': result['identity'], 'correction': result['correction'],
                    'real_model': result['real_model'], 'summary': result['summary']}
        decisions.append(decision)
        save_json(directory / 'dev_decision.json', decision)
    if {d['seed'] for d in decisions} != {42, 123}:
        raise RuntimeError('Final seed selection requires both independent seeds.')
    chosen = min(decisions, key=lambda d: (round(d['retained_macro'], 12), d['seed']))
    selection = {'mode': data['config']['mode'], 'chosen': chosen, 'seeds': decisions,
                 'policy': 'calibration selects one candidate per seed; corrected only if better on same-seed official dev; best retained seed, ties seed 42; no ensemble',
                 'dev_is_selection_data': True}
    save_json(data['run_dir'] / 'selection.json', selection)
    print(pd.DataFrame([{k: d[k] for k in ('seed', 'raw_macro', 'candidate_macro', 'retained', 'retained_macro')} for d in decisions]).to_string(index=False), flush=True)
    return selection


def export_test(data, selection):
    """Reload each frozen checkpoint, preserve raw/candidate artifacts, export only full data."""
    config = data['config']
    artifacts = {}
    for decision in selection['seeds']:
        seed = decision['seed']
        directory = data['run_dir'] / f'seed{seed}'
        checkpoint = directory / 'selected.pt'
        if file_sha256(checkpoint) != decision['checkpoint']:
            raise RuntimeError('Selected checkpoint changed after development selection.')
        set_seed(seed)
        tokenizer, model, provenance = initialize_model(config)
        model.to(select_device(config))
        load_checkpoint(checkpoint, model, decision['identity'], select_device(config))
        model.encoder_trainable = False
        model.eval().requires_grad_(False)
        corrector = load_corrector(directory / 'correction' / 'selected', decision['checkpoint'])
        rows = data['active']['test']
        enc = tokenize_rows(rows, tokenizer, config['model']['max_length'])
        inference = predict(model, tokenizer, rows, enc, config)
        features = feature_bundle(rows, inference, enc, decision['checkpoint'])
        candidate = apply_corrector(corrector, features, rows) if corrector['kind'] != 'raw' else None
        save_predictions(directory / 'test_predictions.csv', rows, inference['raw'], decision['checkpoint'], candidate)
        if module_digest(model) != decision['summary']['frozen_model_digest']:
            raise RuntimeError('Test inference altered the frozen neural model.')
        if config['mode'] == 'full':
            for name, prediction in [('raw', inference['raw'])] + ([('corrected', candidate)] if candidate is not None else []):
                path = make_submission(data, prediction, inference['row_keys'], data['run_dir'] / 'submissions' / f'seed{seed}_{name}', decision['summary'], provenance['real_mmbert'])
                artifacts[f'seed{seed}_{name}'] = str(path)
        del model, inference, features, corrector
        release_memory()
    chosen = selection['chosen']
    manifest = {'mode': config['mode'], 'data': data['provenance'], 'partition': data['partition_fingerprint'],
                'run_identity': data['identity'], 'seed': chosen['seed'], 'checkpoint': chosen['checkpoint'],
                'retained': chosen['retained'], 'correction': chosen['correction'], 'dev_macro': chosen['retained_macro'],
                'dev_is_selection_data': True, 'archives': artifacts, 'final_zip': None}
    if config['mode'] == 'full':
        recommended = artifacts[f"seed{chosen['seed']}_{chosen['retained']}"]
        final_path = data['run_dir'] / 'final_submission.zip'
        shutil.copyfile(recommended, final_path)
        manifest.update(final_zip=str(final_path), zip_sha256=file_sha256(final_path),
                        validation=validate_archive(final_path, bundles_for_rows(data['rows']['test'])))
    else:
        print('SMOKE: test subset predictions saved; no competition archive emitted.', flush=True)
    save_json(data['run_dir'] / 'submission_manifest.json', manifest)
    return manifest


def main():
    from src.utils import load_config
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--action', choices=['train', 'inference'], default='train')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--device', default=None)
    args = parser.parse_args()
    data = prepare_run(load_config(mode=args.mode, device=args.device), args.run_dir)
    sanity_check(data)
    results = train_and_calibrate(data, args.action)
    selection = evaluate_and_select(data, results)
    manifest = export_test(data, selection)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
