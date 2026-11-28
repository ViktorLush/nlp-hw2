import os
from pathlib import Path

import numpy as np
import pytest
import torch
from src.encoder import EncodedRows, make_collate, pool_hidden, tokenize_rows
from src.heads import LanguageMoEHead
from src.losses import GlobalLogSigma
from src.model import initialize_model
from conftest import fixture_rows


def test_h5_preserves_prior_independent_gates_and_range():
    head=LanguageMoEHead(1568,10,6)
    output=head(torch.randn(6,1536),torch.arange(6),torch.arange(6),return_aux=True)
    assert output.predictions.shape==(6,2)
    assert ((output.predictions>=1)&(output.predictions<=9)).all()
    for axis in ('v','a'):
        gates=output.aux[f'gates_{axis}']
        torch.testing.assert_close(gates.sum(1),torch.ones(6))
        assert torch.all(gates[torch.arange(6),torch.arange(6)+2]>gates[:,0])
    assert head.gate_v.weight is not head.gate_a.weight
    output.predictions.sum().backward()
    assert all(e.proj.weight.grad is not None for e in head.experts)
    assert head.gate_v.weight.grad.abs().sum()>0


def test_logsigma_formula_and_both_gradients():
    loss=GlobalLogSigma()
    prediction=torch.tensor([[2.,7.],[3.,8.]],requires_grad=True)
    gold=torch.tensor([[5.,4.],[5.,4.]])
    loss.log_vars.data[:]=torch.tensor([.2,-.3])
    expected=.5*(torch.exp(-loss.log_vars)*(prediction-gold).square().mean(0)+loss.log_vars).sum()
    torch.testing.assert_close(loss.loss(prediction,gold),expected)
    loss.loss(prediction,gold).backward()
    assert loss.log_vars.grad.shape==(2,) and torch.isfinite(loss.log_vars.grad).all()
    assert (loss.log_vars.grad!=0).all()


def test_aspect_masks_preservation_and_empty_guard(tokenizer):
    rows=fixture_rows(1)[:1]
    rows[0]['text']='service ' * 100
    enc=tokenize_rows(rows,tokenizer,16)
    assert enc[0]['truncated'] and sum(enc[0]['aspect_mask'])==1
    batch=make_collate(0)([EncodedRows(rows,enc)[0]])
    hidden=torch.arange(batch['input_ids'].numel()*4,dtype=torch.float32).reshape(1,-1,4)
    pooled=pool_hidden(hidden,batch,2)
    torch.testing.assert_close(pooled[:,:4],hidden[:,0])
    batch['aspect_mask'].zero_()
    with pytest.raises(RuntimeError,match='Empty aspect'):
        pool_hidden(hidden,batch,2)
    rows[0]['aspect']='long '*40
    with pytest.raises(ValueError,match='preserved'):
        tokenize_rows(rows,tokenizer,16)


def test_cached_real_tokenizer_six_languages(config):
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    try:
        snapshot=snapshot_download(config['model']['name'],revision=config['model']['revision'],local_files_only=True,
                                   allow_patterns=['tokenizer*', 'config.json', 'special_tokens_map.json'])
    except LocalEntryNotFoundError:
        pytest.skip('Pinned tokenizer is not cached.')
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    probes=[('service','The service was excellent.'),('服务','食物很好，服务很差。'),('接客','接客が悪いです。'),
            ('сервис','Еда вкусная, сервис плохой.'),('сервіс','Їжа смачна, сервіс поганий.'),('хезмәт','Ашамлык тәмле, хезмәт начар.')]
    for aspect,text in probes:
        enc=tokenize_rows([dict(aspect=aspect,text=text)],tokenizer)[0]
        assert sum(enc['aspect_mask'])>0 and sum(enc['sentence_mask'])>0
        assert enc['input_ids'][0]==2


@pytest.mark.real_model
def test_real_mmbert_base_forward_backward(config):
    if os.getenv('DIMASR_TEST_REAL_MODEL')!='1':
        pytest.skip('Set DIMASR_TEST_REAL_MODEL=1 for cached real-model forward/backward.')
    config['offline']=True
    tokenizer,model,provenance=initialize_model(config)
    rows=fixture_rows(1)[:1]
    enc=tokenize_rows(rows,tokenizer)
    batch=make_collate(0)([EncodedRows(rows,enc,True)[0]])
    model.set_stage('B')
    output=model(batch)
    model.logsigma.loss(output['raw'],batch['labels']).backward()
    assert provenance['real_mmbert'] and output['contextual'].shape==(1,1536)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.encoder.parameters())
