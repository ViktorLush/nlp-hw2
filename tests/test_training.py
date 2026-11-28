import copy
import numpy as np
import pytest
import torch
from torch import nn

from conftest import fixture_rows
from src.encoder import tokenize_rows
from src.training import apply_step, build_scheduler, predict, train_stage, train_neural
from src.utils import module_digest, select_device, set_seed


def test_stage_transitions_and_selected_checkpoint(model,tokenizer,config,tmp_path):
    rows=fixture_rows(2)
    valid=fixture_rows(1)
    enc=tokenize_rows(rows,tokenizer)
    venc=tokenize_rows(valid,tokenizer)
    data={'active':{'neural_train':rows,'neural_valid':valid}}
    encodings={'neural_train':enc,'neural_valid':venc}
    before=module_digest(model.encoder)
    summary=train_neural(model,tokenizer,data,encodings,config,42,tmp_path/'trained','identity')
    assert summary['stages']['A']['encoder_changed'] is False
    assert summary['stage_b']['encoder_changed'] is True
    assert summary['stages']['C']['encoder_changed'] is False
    assert module_digest(model.encoder)!=before
    assert summary['retained_stage'] in ('B','C')
    raw=predict(model,tokenizer,valid,venc,config)['raw']
    reused=train_neural(model,tokenizer,data,encodings,config,42,tmp_path/'trained','identity')
    assert reused==summary
    np.testing.assert_array_equal(predict(model,tokenizer,valid,venc,config)['raw'],raw)
    with pytest.raises(RuntimeError,match='identity'):
        train_neural(model,tokenizer,data,encodings,config,42,tmp_path/'trained','different')


def test_epoch_resume_preserves_rng_optimizer_sampler_and_scheduler(model,tokenizer,config,tmp_path):
    config['training']['stages']['B'].update(epochs=2,patience=None)
    rows,valid=fixture_rows(1),fixture_rows(1)
    enc=tokenize_rows(rows,tokenizer)
    initial=copy.deepcopy(model.state_dict())
    def run(folder,stop=None):
        return train_stage(model,tokenizer,rows,valid,enc,enc,config,123,'B',folder,'resume',True,stop)
    set_seed(123); run(tmp_path/'continuous')
    expected=copy.deepcopy(model.state_dict())
    model.load_state_dict(initial); set_seed(123)
    assert run(tmp_path/'resumed',1)['interrupted_for_test']
    set_seed(999)  # resume must restore checkpoint RNG
    run(tmp_path/'resumed')
    for k,v in expected.items():
        torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)


def test_final_partial_window_matches_average_and_skips_scheduler():
    p=nn.Parameter(torch.tensor([1.]))
    opt=torch.optim.SGD([p],lr=.1)
    scheduler=build_scheduler(opt,4,.5)
    lr=opt.param_groups[0]['lr']
    p.grad=torch.tensor([.5])  # sum normalized to nominal=4 for actual window=2
    assert apply_step(opt,scheduler,[p],2,4,10)
    torch.testing.assert_close(p,torch.tensor([1-lr]))
    state=scheduler.last_epoch
    old=p.detach().clone()
    p.grad=torch.tensor([float('nan')])
    assert not apply_step(opt,scheduler,[p],2,4,10)
    assert scheduler.last_epoch==state and torch.equal(p,old)


def test_amp_skip_keeps_scheduler():
    p=nn.Parameter(torch.tensor([1.]))
    opt=torch.optim.SGD([p],lr=.1)
    scheduler=build_scheduler(opt,4)
    scaler=torch.amp.GradScaler('cpu',init_scale=16)
    scaler.scale(p.sum()).backward(); p.grad.fill_(float('inf'))
    before=scheduler.last_epoch
    assert not apply_step(opt,scheduler,[p],1,1,1,scaler)
    assert scheduler.last_epoch==before and scaler.get_scale()==8


def test_device_override_and_fp32_fallback(config,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:True)
    config['device']='auto'
    assert select_device(config).type=='mps'
    config['device']='cpu'
    assert select_device(config).type=='cpu'
    config['precision']='fp16'
    with pytest.raises(ValueError,match='CUDA'):
        select_device(config)
