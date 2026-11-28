import json
import zipfile
import numpy as np
import pytest

from conftest import fixture_rows
from src.data import DATASET_ORDER, prepare_data
from src.evaluation import run_official_evaluator, score_rows
from src.pipeline import official_dev_score
from src.submission import export_predictions,make_submission,validate_archive,write_jsonl,write_zip


def test_official_score_rounding_duplicates_and_original_aspects(config,tmp_path):
    rows=fixture_rows(2,'dev')
    rows[0].update(aspect='Food',source_index=0,valence=5.,arousal=5.)
    rows.insert(1,{**rows[0],'aspect':'food','source_index':1,'row_key':'second','valence':7.,'arousal':7.})
    predictions=np.full((len(rows),2),5.)
    predictions[0]=[8.,8.]; predictions[1]=[6.004,6.004]
    table,macro=score_rows(rows,predictions)
    source=prepare_data(config)
    source['active']['dev']=rows
    source['run_dir']=tmp_path
    assert official_dev_score(source,predictions,tmp_path/'scoring')==pytest.approx(macro,abs=1e-8)
    records=[json.loads(l) for l in (tmp_path/'scoring/pred_eng_restaurant.jsonl').read_text().splitlines()]
    assert [a['Aspect'] for a in records[0]['Aspect_VA']]==['Food','food']
    assert records[0]['Aspect_VA'][-1]['VA']=='6.00#6.00'


def test_complete_official_archive_contract_and_reopen(config,tmp_path):
    data=prepare_data(config)
    rows=data['rows']['test']
    prediction=np.full((len(rows),2),5.12345)
    keys=[r['row_key'] for r in rows]
    bundles,checked=export_predictions(rows,prediction,keys,tmp_path/'files')
    path=write_zip(tmp_path/'files',bundles,tmp_path/'contract_fixture.zip')
    assert validate_archive(path,bundles)=={'files':10,'records':9658,'aspects':16186}
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==[f'subtask_1/pred_{d}.jsonl' for d in DATASET_ORDER]
        assert 'gold' not in z.read(z.namelist()[0]).decode()
    # This is a temporary contract fixture, never a model submission artifact.


def test_smoke_and_untrained_model_submission_guards(config,tmp_path):
    data={'config':config}
    with pytest.raises(RuntimeError,match='Smoke'):
        make_submission(data,None,None,tmp_path,None,False)
    config['mode']='full'
    with pytest.raises(RuntimeError,match='verified real'):
        make_submission(data,None,None,tmp_path,{'stage_b':{'encoder_changed':False}},False)


def test_order_nonfinite_and_archive_tamper_guards(tmp_path):
    rows=fixture_rows(1,'test'); keys=[r['row_key'] for r in rows]
    pred=np.full((len(rows),2),5.)
    with pytest.raises(RuntimeError,match='aligned'):
        export_predictions(rows,pred,keys[::-1],tmp_path/'bad')
    bad=pred.copy(); bad[0,0]=np.nan
    with pytest.raises(RuntimeError,match='finite'):
        export_predictions(rows,bad,keys,tmp_path/'bad')
    bundles,_=export_predictions(rows,pred,keys,tmp_path/'files')
    path=write_zip(tmp_path/'files',bundles,tmp_path/'fixture.zip')
    with zipfile.ZipFile(path,'a') as z:
        z.writestr('extra.txt','invalid')
    with pytest.raises(RuntimeError,match='ZIP'):
        validate_archive(path,bundles)


def test_actual_complete_official_dev_scorer_parity(config,tmp_path):
    data=prepare_data(config)
    data['config']['mode']='full'
    data['active']['dev']=data['rows']['dev']
    raw=np.random.default_rng(42).uniform(1,9,(len(data['rows']['dev']),2))
    expected=score_rows(data['rows']['dev'],raw)[1]
    assert official_dev_score(data,raw,tmp_path/'complete_dev_contract')==pytest.approx(expected,abs=1e-8)
