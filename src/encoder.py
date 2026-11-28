"""Pinned real mmBERT-base loading and aspect-first paired tokenization."""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data import LANGUAGE_ORDER
from src.utils import file_sha256


def load_encoder(config):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    spec = config['model']
    kwargs = dict(repo_id=spec['name'], revision=spec['revision'],
                  allow_patterns=['config.json', 'tokenizer*', 'special_tokens_map.json', '*.model', 'pytorch_model.bin', 'model.safetensors'])
    try:
        snapshot = Path(snapshot_download(**kwargs, local_files_only=True))
    except FileNotFoundError:
        if config['offline']:
            raise RuntimeError('Pinned mmBERT-base is not cached. Disable offline to download it.')
        snapshot = Path(snapshot_download(**kwargs))
    # A cached snapshot may contain tokenizer files but no weights.
    if not any((snapshot / n).is_file() for n in ('model.safetensors', 'pytorch_model.bin')):
        if config['offline']:
            raise RuntimeError('Pinned mmBERT-base weights are absent from the local snapshot.')
        snapshot = Path(snapshot_download(**kwargs))
    if snapshot.name != spec['revision']:
        raise RuntimeError('Model revision mismatch.')
    raw = json.loads((snapshot / 'config.json').read_text())
    if raw['model_type'] != 'modernbert' or raw['hidden_size'] != 768:
        raise RuntimeError('Expected ModernBERT mmBERT-base, hidden size 768.')
    if raw['global_rope_theta'] != 160000 or raw['local_rope_theta'] != 160000:
        raise RuntimeError('Unexpected pinned RoPE configuration.')
    resolved = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    # Transformers 5 converts legacy configs and otherwise loses the local theta.
    if hasattr(resolved, 'rope_parameters'):
        resolved.rope_parameters = {kind: {'rope_type': 'default', 'rope_theta': 160000.0}
                                    for kind in ('full_attention', 'sliding_attention')}
    resolved.reference_compile = False
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id) != (2, 1, 0):
        raise RuntimeError('Unexpected tokenizer special tokens; require fast CLS=2 SEP=1 PAD=0.')
    tokenizer.padding_side = 'right'
    encoder, loading = AutoModel.from_pretrained(snapshot, config=resolved, local_files_only=True,
        use_safetensors=(snapshot / 'model.safetensors').is_file(), attn_implementation=spec['attention'], output_loading_info=True)
    unexpected = loading.get('unexpected_keys') or []
    bad = [k for k in unexpected if not k.startswith(('head.', 'decoder.', 'lm_head.', 'cls.'))]
    if bad or any(loading.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs')):
        raise RuntimeError(f'Incompatible checkpoint loading: {loading}')
    if encoder.config.hidden_size != spec['hidden_size'] or encoder.config._attn_implementation != spec['attention']:
        raise RuntimeError('Resolved model does not match the configuration.')
    rope = getattr(encoder.config, 'rope_parameters', None)
    if rope and any(rope[k]['rope_theta'] != 160000 for k in ('full_attention', 'sliding_attention')):
        raise RuntimeError('Resolved RoPE configuration lost the pinned theta.')
    if spec['gradient_checkpointing']:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    # Verify the actual first special token and pair convention, not config.cls_token_id (which is stale).
    probe = tokenize_rows([{'aspect': 'service', 'text': 'The service was excellent.'}], tokenizer, spec['max_length'])[0]
    provenance = {'name': spec['name'], 'revision': spec['revision'], 'hidden_size': encoder.config.hidden_size,
                  'attention': encoder.config._attn_implementation, 'special_tokens': {'cls': tokenizer.cls_token_id, 'sep': tokenizer.sep_token_id, 'pad': tokenizer.pad_token_id},
                  'pair_probe': probe, 'config_sha256': file_sha256(snapshot / 'config.json'),
                  'tokenizer_sha256': file_sha256(snapshot / 'tokenizer.json'),
                  'loading': {k: loading.get(k, []) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')},
                  'resolved_config': encoder.config.to_dict(), 'real_mmbert': True}
    return tokenizer, encoder.float(), provenance


def tokenize_rows(rows, tokenizer, max_length=192):
    result = []
    for row in rows:
        aspect, text = row['aspect'], row['text']
        expected = tokenizer(aspect, add_special_tokens=False)['input_ids']
        sentence_ids = tokenizer(text, add_special_tokens=False)['input_ids']
        if not expected or len(expected) + tokenizer.num_special_tokens_to_add(pair=True) + 1 > max_length:
            raise ValueError(f'Aspect cannot be preserved with sentence context at max_length={max_length}: {aspect!r}')
        encoded = tokenizer(aspect, text, truncation='only_second', max_length=max_length,
                            return_attention_mask=True, return_token_type_ids=False, return_special_tokens_mask=True)
        sequences = encoded.sequence_ids()
        specials = encoded['special_tokens_mask']
        aspect_mask = [int(s == 0 and not special) for s, special in zip(sequences, specials)]
        sentence_mask = [int(s == 1 and not special) for s, special in zip(sequences, specials)]
        if [t for t, m in zip(encoded['input_ids'], aspect_mask) if m] != expected:
            raise RuntimeError('Tokenizer truncated or altered the supplied aspect.')
        if encoded['input_ids'][0] != tokenizer.cls_token_id or specials[0] != 1 or not any(sentence_mask):
            raise RuntimeError('Unexpected paired input convention or empty sentence context.')
        result.append({'input_ids': list(encoded['input_ids']), 'attention_mask': list(encoded['attention_mask']),
                       'aspect_mask': aspect_mask, 'sentence_mask': sentence_mask,
                       'truncated': int(sum(sentence_mask) < len(sentence_ids))})
    return result


class EncodedRows(Dataset):
    def __init__(self, rows, encodings, labels=False):
        if len(rows) != len(encodings):
            raise ValueError('Rows/encodings differ in length.')
        self.rows, self.encodings, self.labels = rows, encodings, labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        item = {**self.encodings[i], 'dataset_id': row['dataset_id'],
                'language_id': LANGUAGE_ORDER.index(row['language']), 'index': i}
        if self.labels:
            if row['split'] != 'train' or row['valence'] is None or row['arousal'] is None:
                raise ValueError('Neural fitting only accepts labeled original-train rows.')
            item['labels'] = [row['valence'], row['arousal']]
        return item


def make_collate(pad_id):
    def collate(items):
        width = max(len(i['input_ids']) for i in items)
        batch = {}
        for name in ('input_ids', 'attention_mask', 'aspect_mask', 'sentence_mask'):
            pad = pad_id if name == 'input_ids' else 0
            batch[name] = torch.tensor([i[name] + [pad] * (width - len(i[name])) for i in items], dtype=torch.long)
        for name in ('dataset_id', 'language_id', 'index'):
            batch[name] = torch.tensor([i[name] for i in items], dtype=torch.long)
        if 'labels' in items[0]:
            batch['labels'] = torch.tensor([i['labels'] for i in items], dtype=torch.float32)
        return batch
    return collate


def pool_hidden(hidden, batch, cls_id):
    if not torch.all(batch['input_ids'][:, 0] == cls_id):
        raise RuntimeError('The first token is not the verified contextual special token.')
    mask = batch['aspect_mask'].bool() & batch['attention_mask'].bool()
    if not mask.any(1).all():
        raise RuntimeError('Empty aspect mask; do not silently substitute CLS.')
    hidden = hidden.float()
    aspect = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return torch.cat([hidden[:, 0], aspect], dim=-1)
