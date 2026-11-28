"""One three-stage trainer, epoch-boundary resume and live inference."""
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import balanced_sampler
from src.encoder import EncodedRows, make_collate
from src.evaluation import score_rows
from src.utils import (atomic_torch_save, module_digest, restore_rng, rng_state,
                       save_json, set_seed)


def make_optimizer(model, stage, config):
    groups = []
    rates = config['training']['stages'][stage]
    for module, lr in ((model.encoder, rates['encoder_lr']), (model.head, rates['head_lr'])):
        for decay in (True, False):
            params = [p for n, p in module.named_parameters() if p.requires_grad and
                      (p.ndim > 1 and not n.endswith('bias') and 'norm' not in n.lower()) == decay]
            if params:
                groups.append({'params': params, 'lr': lr,
                               'weight_decay': config['training']['weight_decay'] if decay else 0})
    groups.append({'params': list(model.logsigma.parameters()), 'lr': config['training']['logsigma_lr'], 'weight_decay': 0})
    return torch.optim.AdamW(groups, eps=1e-8)


def build_scheduler(optimizer, total_steps, warmup_ratio=.05):
    warmup = max(1, math.ceil(total_steps * warmup_ratio))
    def rate(step):
        if step >= total_steps:
            return 0.0
        if step < warmup:
            return (step + 1) / warmup
        return (total_steps - step) / max(1, total_steps - warmup)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def apply_step(optimizer, scheduler, parameters, window, nominal, max_norm, scaler=None):
    """Normalize by actual examples, then clip. Skips never advance scheduler."""
    owned = [p for p in parameters if p.grad is not None]
    if scaler is not None:
        scaler.unscale_(optimizer)
    for p in owned:
        p.grad.mul_(nominal / window)
    finite = bool(owned) and all(bool(torch.isfinite(p.grad).all()) for p in owned)
    norm = torch.nn.utils.clip_grad_norm_(owned, max_norm) if finite else torch.tensor(float('nan'))
    finite = finite and bool(torch.isfinite(norm))
    if finite:
        if scaler is not None:
            previous = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            finite = scaler.get_scale() >= previous
        else:
            optimizer.step()
        if finite:
            scheduler.step()
    elif scaler is not None:
        scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
    optimizer.zero_grad(set_to_none=True)
    return finite


def move(batch, device):
    return {key: val.to(device) for key, val in batch.items()}


@torch.inference_mode()
def predict(model, tokenizer, rows, encodings, config):
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(EncodedRows(rows, encodings), batch_size=config['training']['eval_batch'],
                        shuffle=False, collate_fn=make_collate(tokenizer.pad_token_id))
    pieces = {key: [] for key in ('raw', 'gates_v', 'gates_a', 'contextual')}
    offset = 0
    for batch in loader:
        if batch['index'].tolist() != list(range(offset, offset + len(batch['index']))):
            raise RuntimeError('Inference ordering changed.')
        output = model(move(batch, device))
        for key in pieces:
            pieces[key].append(output[key].float().cpu().numpy())
        offset += len(batch['index'])
    result = {key: np.concatenate(values) for key, values in pieces.items()}
    if any(not np.isfinite(value).all() for value in result.values()):
        raise RuntimeError('Nonfinite inference outputs.')
    if result['raw'].shape != (len(rows), 2) or np.any((result['raw'] < 1) | (result['raw'] > 9)):
        raise RuntimeError('Invalid neural predictions.')
    result['row_keys'] = [r['row_key'] for r in rows]
    return result


def load_checkpoint(path, model, identity, device='cpu'):
    # Only load checkpoints produced locally by this pipeline.
    blob = torch.load(path, map_location=device, weights_only=False)
    if blob.get('identity') != identity:
        raise RuntimeError(f'Incompatible checkpoint identity: {path}')
    model.load_state_dict(blob['model'])
    return blob


def train_stage(model, tokenizer, train_rows, valid_rows, train_enc, valid_enc,
                config, seed, stage, directory, identity, resume=True, stop_after_epoch=None):
    """Checkpoint the latest optimizer/RNG state and best model at every epoch.

    A process interrupted within an epoch restarts that epoch from its previous
    boundary. No gradients or sampler draws from a partially finished epoch persist.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    latest, best = directory / 'latest.pt', directory / 'best.pt'
    cfg = config['training']
    rates = cfg['stages'][stage]
    device = next(model.parameters()).device
    model.set_stage(stage)
    expected = {n for n, p in model.encoder.named_parameters() if p.requires_grad}
    if stage == 'B' and expected != {n for n, _ in model.encoder.named_parameters()}:
        raise RuntimeError('Stage B did not unfreeze every encoder parameter.')
    optimizer = make_optimizer(model, stage, config)
    micro = cfg['micro_batch']
    accumulation = max(1, round(rates['effective_batch'] / micro))
    nominal = micro * accumulation
    updates_per_epoch = math.ceil(math.ceil(len(train_rows) / micro) / accumulation)
    scheduler = build_scheduler(optimizer, updates_per_epoch * rates['epochs'], cfg['warmup_ratio'])
    use_amp = config['precision'] == 'fp16'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    before = module_digest(model.encoder)
    start, best_score, stale, updates, history, grads_seen = 0, math.inf, 0, 0, [], set()
    if resume and latest.exists():
        saved = load_checkpoint(latest, model, identity, device)
        if saved['stage'] != stage:
            raise RuntimeError('Resume stage mismatch.')
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        if scaler is not None:
            scaler.load_state_dict(saved['scaler'])
        restore_rng(saved['rng'])
        start, best_score, stale, updates, history = (saved[k] for k in ('epoch', 'best_score', 'stale', 'updates', 'history'))
        before = saved['encoder_before']
        grads_seen = set(saved['grads_seen'])
        if saved['done']:
            chosen = load_checkpoint(best, model, identity, device)
            return chosen['summary']
    elif latest.exists() or best.exists():
        raise RuntimeError('Existing stage artifacts require resume=True or a fresh run directory.')
    dataset = EncodedRows(train_rows, train_enc, labels=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    for epoch in range(start, rates['epochs']):
        model.train()
        assert model.encoder.training == (stage == 'B')
        loader = DataLoader(dataset, batch_size=micro, sampler=balanced_sampler(train_rows, cfg['alpha'], seed, epoch),
                            collate_fn=make_collate(tokenizer.pad_token_id))
        optimizer.zero_grad(set_to_none=True)
        window = micros = epoch_updates = skipped = 0
        losses = []
        for batch in loader:
            batch = move(batch, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                output = model(batch)
            n = len(batch['index'])
            loss = model.logsigma.loss(output['raw'], batch['labels'])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss during stage {stage}; no frozen-model fallback.')
            scaled_loss = loss * (n / nominal)
            (scaler.scale(scaled_loss) if scaler is not None else scaled_loss).backward()
            if stage == 'B':
                grads_seen.update(n for n, p in model.encoder.named_parameters() if p.grad is not None)
            losses.append(float(loss.detach()))
            window += n
            micros += 1
            if micros == accumulation:
                ok = apply_step(optimizer, scheduler, parameters, window, nominal, cfg['max_grad_norm'], scaler)
                epoch_updates += int(ok)
                skipped += int(not ok)
                window = micros = 0
        if window:
            ok = apply_step(optimizer, scheduler, parameters, window, nominal, cfg['max_grad_norm'], scaler)
            epoch_updates += int(ok)
            skipped += int(not ok)
        if not epoch_updates:
            raise RuntimeError(f'Stage {stage} made no finite updates.')
        updates += epoch_updates
        raw = predict(model, tokenizer, valid_rows, valid_enc, config)['raw']
        _, score = score_rows(valid_rows, raw)
        improved = score < best_score - 1e-12
        stale = 0 if improved else stale + 1
        if improved:
            best_score = score
        changed = module_digest(model.encoder) != before
        if stage != 'B' and changed:
            raise RuntimeError(f'Frozen stage {stage} changed the encoder.')
        if stage == 'B' and (not changed or grads_seen != expected):
            raise RuntimeError(f'Stage B encoder update/gradient check failed; missing {sorted(expected-grads_seen)}')
        summary = {'stage': stage, 'best_neural_valid_macro': best_score, 'epoch': epoch+1,
                   'encoder_changed': changed, 'encoder_before': before, 'updates': updates,
                   'encoder_gradient_parameters': len(grads_seen), 'effective_batch': nominal}
        history.append({'epoch': epoch+1, 'neural_valid_macro': score, 'loss': float(np.mean(losses)),
                        'updates': updates, 'skipped': skipped, 'log_vars': model.logsigma.log_vars.detach().cpu().tolist(),
                        'lr': [g['lr'] for g in optimizer.param_groups]})
        done = epoch+1 == rates['epochs'] or (rates['patience'] is not None and stale >= rates['patience'])
        payload = {'identity': identity, 'stage': stage, 'model': model.state_dict(), 'summary': summary}
        if improved:
            atomic_torch_save(best, payload)
        atomic_torch_save(latest, {**payload, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': None if scaler is None else scaler.state_dict(), 'rng': rng_state(), 'epoch': epoch+1,
            'best_score': best_score, 'stale': stale, 'updates': updates, 'history': history,
            'encoder_before': before, 'grads_seen': sorted(grads_seen), 'done': done})
        save_json(directory / 'history.json', history)
        print(f'seed={seed} stage={stage} epoch={epoch+1} neural-valid={score:.6f} updates={updates} skipped={skipped}', flush=True)
        if stop_after_epoch is not None and epoch+1 >= stop_after_epoch and not done:
            return {'interrupted_for_test': True}
        if done:
            break
    selected = load_checkpoint(best, model, identity, device)
    live_score = score_rows(valid_rows, predict(model, tokenizer, valid_rows, valid_enc, config)['raw'])[1]
    if abs(live_score - selected['summary']['best_neural_valid_macro']) > 1e-8:
        raise RuntimeError('Live selected-checkpoint inference disagrees with saved validation score.')
    if stage == 'B' and module_digest(model.encoder) == before:
        raise RuntimeError('Selected Stage B checkpoint did not update the encoder.')
    return selected['summary']


def train_neural(model, tokenizer, data, encodings, config, seed, directory, identity, resume=True):
    directory = Path(directory)
    selected_path = directory / 'selected.pt'
    device = next(model.parameters()).device
    if selected_path.exists() and resume:
        blob = load_checkpoint(selected_path, model, identity, device)
        if not blob['summary']['stage_b']['encoder_changed']:
            raise RuntimeError('Saved model has no verified Stage B update.')
        model.encoder_trainable = False
        model.eval().requires_grad_(False)
        return blob['summary']
    stages = {}
    for stage in ('A', 'B', 'C'):
        if stage == 'C' and not config['training']['refinement']:
            break
        stages[stage] = train_stage(model, tokenizer, data['active']['neural_train'], data['active']['neural_valid'],
            encodings['neural_train'], encodings['neural_valid'], config, seed, stage, directory / stage, identity, resume)
    retained = 'B'
    if 'C' in stages and stages['C']['best_neural_valid_macro'] < stages['B']['best_neural_valid_macro'] - 1e-12:
        retained = 'C'
    load_checkpoint(directory / retained / 'best.pt', model, identity, device)
    summary = {'stage_b': stages['B'], 'stages': stages, 'retained_stage': retained,
               'stage_b_worse_than_a': stages['B']['best_neural_valid_macro'] > stages['A']['best_neural_valid_macro']}
    if summary['stage_b_worse_than_a']:
        print('Stage B was worse than Stage A on neural validation; retaining the fully fine-tuned Stage B/C pipeline.', flush=True)
    model.encoder_trainable = False
    model.eval().requires_grad_(False)
    summary['frozen_model_digest'] = module_digest(model)
    atomic_torch_save(selected_path, {'identity': identity, 'model': model.state_dict(), 'summary': summary})
    save_json(directory / 'training_summary.json', summary)
    return summary
