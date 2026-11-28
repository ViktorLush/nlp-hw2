"""Exercise Kaggle bootstrap/storage without installing packages or launching training."""
import os
import subprocess
import sys
from types import SimpleNamespace

import nbformat
import pytest
import torch

from src.utils import PROJECT_ROOT


def notebooks():
    return (nbformat.read(PROJECT_ROOT/'notebooks/final_solution.ipynb',as_version=4),
            nbformat.read(PROJECT_ROOT/'notebooks/kaggle_training.ipynb',as_version=4))


def test_kaggle_reuses_canonical_pipeline_cells():
    local,kaggle=notebooks()
    sources=[c.source for c in kaggle.cells if c.cell_type=='code']
    for cell in local.cells[2:]:
        if cell.cell_type=='code' and cell.source!='results = train_and_calibrate(data, action=ACTION)':
            assert cell.source in sources
    assert sum('results = train_and_calibrate(data, action=ACTION)' in s for s in sources)==1
    assert all(not c.get('outputs') for c in kaggle.cells if c.cell_type=='code')


@pytest.fixture
def bootstrap(tmp_path,monkeypatch):
    _,notebook=notebooks()
    namespace={}
    for key in ('GIT_TERMINAL_PROMPT','HF_HOME','DIMASR_DATA_ROOT','DIMASR_WORK_ROOT','TOKENIZERS_PARALLELISM'):
        monkeypatch.setenv(key,os.environ.get(key,''))
    monkeypatch.setattr(sys,'path',sys.path.copy())
    exec(notebook.cells[1].source,namespace)
    scratch=tmp_path/'scratch'
    namespace.update(SCRATCH_ROOT=scratch,OUTPUT_ROOT=tmp_path/'output',CHECKOUT_DIR=scratch/'nlp-hw2',
                     WORK_ROOT=scratch/'runs',DATA_ROOT=scratch/'DimABSA2026')
    monkeypatch.setenv('DIMASR_DATA_ROOT',str(namespace['DATA_ROOT']))
    monkeypatch.setenv('DIMASR_WORK_ROOT',str(namespace['WORK_ROOT']))
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        if command[:2]==['git','clone']:
            repo=namespace['CHECKOUT_DIR']
            (repo/'.git').mkdir(parents=True)
            (repo/'configs').mkdir()
            (repo/'configs/final.yaml').write_text('fixture')
            (repo/'src').mkdir()
            (repo/'src/pipeline.py').write_text('fixture')
        return SimpleNamespace(returncode=0)
    def output(command,**kwargs):
        if command[-1]=='origin': return namespace['REPO_URL']+'\n'
        if command[-1]=='HEAD': return namespace['REPO_REVISION']+'\n'
        return ''
    monkeypatch.setattr(subprocess,'run',run)
    monkeypatch.setattr(subprocess,'check_output',output)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda i:'fixture GPU')
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda i:SimpleNamespace(total_memory=16*2**30))
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    return notebook,namespace,calls


def test_clone_is_pinned_and_idempotent(bootstrap):
    notebook,namespace,calls=bootstrap
    exec(notebook.cells[3].source,namespace)
    assert calls[0]==['git','clone','https://github.com/ViktorLush/nlp-hw2.git',str(namespace['CHECKOUT_DIR'])]
    assert calls[1][-3:]==['checkout','--detach','a117e40957001e798bd68a77b3cc22ac3182ae19']
    assert namespace['ROOT']==namespace['CHECKOUT_DIR'].resolve()
    calls.clear()
    exec(notebook.cells[3].source,namespace)
    assert calls==[]


def test_installer_preserves_cuda_and_snapshot_keeps_resume_state(bootstrap):
    notebook,namespace,calls=bootstrap
    exec(notebook.cells[3].source,namespace)
    exec(notebook.cells[5].source,namespace)
    installer=calls[-1]
    assert installer[:4]==[sys.executable,'-m','pip','install']
    assert '-c' in installer
    assert not any(spec.startswith('torch') for spec in namespace['KAGGLE_REQUIREMENTS'])
    assert namespace['constraints_path'].read_text()==f'torch=={torch.__version__}\n'
    exec(notebook.cells[7].source,namespace)
    run=namespace['WORK_ROOT']/'full_fixture'
    for file in ('seed42/selected.pt','seed42/A/latest.pt','seed42/A/best.pt','seed42/A/history.json',
                 'seed123/B/latest.pt','seed123/B/best.pt','submission_manifest.json'):
        path=run/file; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(file)
    namespace['data']={'run_dir':run}
    # Remove only superseded stage copies that this helper previously persisted.
    stale=namespace['OUTPUT_ROOT']/run.name/'seed42/A/latest.pt'
    stale.parent.mkdir(parents=True); stale.write_text('stale')
    output=namespace['persist_outputs']()
    assert (output/'seed42/selected.pt').is_file()
    assert (output/'seed42/A/history.json').is_file()
    assert not (output/'seed42/A/latest.pt').exists()
    assert not (output/'seed42/A/best.pt').exists()
    assert (output/'seed123/B/latest.pt').is_file()
    assert (output/'seed123/B/best.pt').is_file()
    assert (output/'kaggle_environment.json').is_file()
