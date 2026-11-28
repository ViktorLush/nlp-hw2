import json
from pathlib import Path
import nbformat
import numpy as np
import pytest

from conftest import FixtureEncoder,FixtureTokenizer
from src.model import MMoERC
from src.pipeline import prepare_run,train_and_calibrate,evaluate_and_select,export_test
from src.utils import PROJECT_ROOT,run_identity


def test_module_pipeline_two_seeds_and_inference_resume(config,tmp_path,monkeypatch):
    def initialize(_config):
        return FixtureTokenizer(),MMoERC(FixtureEncoder(),2),{'real_mmbert':False,'revision':'test-fixture'}
    monkeypatch.setattr('src.pipeline.initialize_model',initialize)
    data=prepare_run(config,tmp_path/'run')
    results=train_and_calibrate(data)
    selection=evaluate_and_select(data,results)
    manifest=export_test(data,selection)
    assert {r['seed'] for r in results}=={42,123}
    assert manifest['final_zip'] is None and not list(data['run_dir'].rglob('*.zip'))
    again=train_and_calibrate(data,action='inference')
    for before,after in zip(results,again):
        np.testing.assert_array_equal(before['raw'],after['raw'])
        np.testing.assert_array_equal(before['corrected'],after['corrected'])
    changed={**config,'model':{**config['model'],'max_length':128}}
    with pytest.raises(RuntimeError,match='identity changed'):
        prepare_run(changed,tmp_path/'run')


def test_notebook_entrypoints_and_no_embedded_implementation():
    paths=list((PROJECT_ROOT/'notebooks').glob('*.ipynb'))
    assert {p.name for p in paths}=={'final_solution.ipynb','kaggle_training.ipynb'}
    notebook=nbformat.read(PROJECT_ROOT/'notebooks/final_solution.ipynb',as_version=4)
    nbformat.validate(notebook)
    source='\n'.join(c.source for c in notebook.cells if c.cell_type=='code')
    assert 'MODE = os.getenv("DIMASR_MODE", "smoke")' in source
    assert all(name in source for name in ['prepare_run','sanity_check','train_and_calibrate','evaluate_and_select','export_test'])
    assert not any(line.startswith(('class ','def ')) for line in source.splitlines())
    for path in paths:
        other=nbformat.read(path,as_version=4)
        nbformat.validate(other)
        for c in other.cells:
            if c.cell_type=='code':
                compile(c.source,str(path),'exec')
