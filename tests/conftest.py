import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from src.data import DATASET_ORDER, grouped_partition
from src.model import MMoERC
from src.utils import load_config


def fixture_rows(per_dataset=12, split='train'):
    result = []
    for dataset in DATASET_ORDER:
        language, domain = dataset.split('_', 1)
        for i in range(per_dataset):
            result.append(dict(split=split, dataset=dataset, dataset_id=DATASET_ORDER.index(dataset), language=language,
                domain=domain, sample_id=f'{split}-{dataset}-{i}', row_key=f'{split}|{dataset}|{i}', source_index=0,
                record_index=i, aspect_index=0, text=f'{split} {dataset} sentence {i} service food', aspect='service',
                valence=None if split == 'test' else 2.0+i%5, arousal=None if split == 'test' else 3.0+i%4))
    return result


class FixtureTokenizer:
    pad_token_id, cls_token_id, sep_token_id = 0, 2, 1
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 3 if pair else 2

    def __call__(self, first, second=None, add_special_tokens=True, **kwargs):
        def tokens(s):
            return [4+int(hashlib.sha256(p.encode()).hexdigest()[:4],16)%60 for p in s.split()]
        a = tokens(first)
        if second is None:
            return {'input_ids': a}
        b = tokens(second)
        b = b[:kwargs.get('max_length', 192)-len(a)-3]
        ids = [2]+a+[1]+b+[1]
        sequences = [None]+[0]*len(a)+[None]+[1]*len(b)+[None]
        class Encoded(dict):
            def sequence_ids(self):
                return sequences
        return Encoded(input_ids=ids, attention_mask=[1]*len(ids), special_tokens_mask=[int(s is None) for s in sequences])


class FixtureEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(64, 8)
        self.proj = nn.Linear(8, 8)
        self.drop = nn.Dropout(.2)
        self.config = SimpleNamespace(hidden_size=8)

    def forward(self, input_ids, attention_mask):
        x = self.embed(input_ids)
        context = (x * attention_mask.unsqueeze(-1)).sum(1, keepdim=True) / attention_mask.sum(1)[:,None,None]
        return SimpleNamespace(last_hidden_state=self.drop(self.proj(x+context)))


@pytest.fixture
def config(tmp_path):
    cfg = load_config('smoke', work_root=str(tmp_path), device='cpu')
    cfg['training'].update(micro_batch=3, eval_batch=32)
    cfg['correction'].update(iterations=3, thread_count=1)
    return cfg


@pytest.fixture
def model():
    return MMoERC(FixtureEncoder(), 2)


@pytest.fixture
def tokenizer():
    return FixtureTokenizer()


@pytest.fixture(autouse=True, scope='session')
def single_thread():
    torch.set_num_threads(1)
