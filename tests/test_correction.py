import json
import numpy as np
import pytest

from conftest import fixture_rows
from src.correction import (BASIC,CATEGORICAL,Design,apply_corrector,apply_eta,calibrate,
    feature_bundle,fit_models,fit_weights,load_corrector,save_corrector,select_eta,take)
from src.encoder import tokenize_rows
from src.utils import fingerprint


def make_features(rows,tokenizer):
    rng=np.random.default_rng(42)
    raw=np.array([[r['valence']-.4,r['arousal']+.2] for r in rows])
    infer={'row_keys':[r['row_key'] for r in rows],'raw':raw,
           'contextual':rng.normal(size=(len(rows),48)).astype(np.float32),
           'gates_v':np.full((len(rows),8),.125),'gates_a':np.full((len(rows),8),.125)}
    bundle=feature_bundle(rows,infer,tokenize_rows(rows,tokenizer),'checkpoint')
    return bundle


def test_eta_sign_independent_axes_and_zero_equivalence():
    rows=fixture_rows(3)
    gold=np.array([[r['valence'],r['arousal']] for r in rows])
    raw=gold+np.array([.5,-.5])
    residual=gold-raw
    eta,score=select_eta(rows,raw,residual,[0,.25,.5,.75,1])
    assert eta==(1.,1.) and score==0
    assert np.array_equal(apply_eta(raw,np.ones_like(raw),[0,0]),raw)
    eta,_=select_eta(rows,raw,np.column_stack((residual[:,0],-residual[:,1])),[0,1])
    assert eta==(1.,0.)


def test_feature_allowlist_row_order_and_fold_local_pca(tokenizer):
    rows=fixture_rows(4)
    bundle=make_features(rows,tokenizer)
    assert not set(bundle['frame']) & {'row_key','sample_id','source_index','valence','arousal','fold','group','category','opinion'}
    fit,held=np.arange(30),np.arange(30,40)
    design=Design('F3',32).fit(take(bundle,fit))
    assert design.pca.n_components_==29
    assert set(design.fit_row_keys).isdisjoint(take(bundle,held)['row_keys'])
    shifted=take(bundle,held); shifted['contextual'][:]=1e6
    before=design.pca.mean_.copy(); design.transform(shifted)
    np.testing.assert_array_equal(design.pca.mean_,before)
    bad={**bundle,'frame':bundle['frame'].assign(forbidden_gold=1)}
    with pytest.raises(RuntimeError,match='schema'):
        design.transform(bad)


def test_actual_catboost_serialization_and_checkpoint_binding(tokenizer,config,tmp_path):
    rows=fixture_rows(4); bundle=make_features(rows,tokenizer)
    target=np.tile([.4,-.2],(len(rows),1))
    payload=fit_models(bundle,target,'F3',True,config['correction'],42,[3,3])
    payload.update(checkpoint='checkpoint',eta=[.5,1.],seed=42)
    expected=apply_corrector(payload,bundle,rows)
    save_corrector(tmp_path,payload)
    loaded=load_corrector(tmp_path,'checkpoint')
    np.testing.assert_allclose(apply_corrector(loaded,bundle,rows),expected,rtol=0,atol=1e-8)
    assert loaded['schema']['pca_components']==32
    with pytest.raises(RuntimeError,match='different neural'):
        load_corrector(tmp_path,'other')
    weights,lookup=fit_weights(bundle['frame']['dataset'],True)
    assert weights.mean()==pytest.approx(1)
    for dataset in bundle['frame']['dataset'].unique():
        assert weights[bundle['frame']['dataset']==dataset].sum()==pytest.approx(4)


def test_grouped_calibration_cv_and_inner_pca_are_disjoint(tokenizer,config,tmp_path):
    rows=fixture_rows(12); bundle=make_features(rows,tokenizer)
    result=calibrate(rows,bundle,config,42,tmp_path)
    report=json.loads((tmp_path/'selection.json').read_text())
    assert {r['candidate'] for r in report['candidates']}=={'raw','bias','F1_natural','F1_balanced','F2_natural','F2_balanced','F3_natural','F3_balanced'}
    for fold in report['folds']:
        held=set(fold['outer_held'])
        assert held.isdisjoint(fold['fit'])
        if not fold['fixed_schedule']:
            assert set(fold['inner_fit']).isdisjoint(fold['inner_valid'])
            assert held.isdisjoint(fold['inner_fit']) and held.isdisjoint(fold['inner_valid'])
        for key,fit in fold['pca'].items():
            keys=fit if isinstance(fit,list) else fit['fit_row_keys']
            assert held.isdisjoint(keys)
    assert report['chosen']['macro_rmse']<=report['candidates'][0]['macro_rmse']
    assert result['checkpoint']=='checkpoint'
