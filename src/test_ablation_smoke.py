"""CPU-only integration checks. Run from repository root: python test_ablation_smoke.py."""
import json
import tempfile
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import torch
from src import data, encoder, ablation, losses, correction, translation, cross_validation, submission, evaluation
from src.training import fit_head
from src.utils import set_seed


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = dict(mode='synthetic', work_root=root,
            pins=dict(data_commit=data.PINNED_DATA_COMMIT, data_fingerprint=data.DATA_FINGERPRINT,
                      evaluator_sha256=data.EVALUATOR_SHA256),
            data_contract=dict(reference_counts=data.REFERENCE_COUNTS, test_records=data.EXPECTED_TEST_RECORDS,
                               test_aspects=data.EXPECTED_TEST_ASPECTS),
            oof_folds=2, oof_seed=42, encoder_kind='tiny', benchmark_hidden=8,
            max_length=32, compare_length=16, eval_batch=16, pooling='cls+aspect', precision='fp32',
            seeds=(42,123), epochs=1, batch_size=16, patience=1, head_lr=3e-4, logsigma_lr=1e-3,
            weight_decay=.01, warmup_ratio=.05, max_grad_norm=1., min_delta=0., alpha=.5,
            triplets_per_step=2, export_submission=False,
            correction=dict(eta=(0,.5,1), shrink=30, ridge_alpha=1., forest_trees=3, forest_depth=3,
                            forest_min_leaf=1, catboost_iterations=3, catboost_depth=2, catboost_lr=.03,
                            catboost_l2=10, early_stopping_rounds=2, thread_count=1, seed=42))
        d = data.prepare_data(config)
        c = d['config']
        set_seed(42)
        f = encoder.extract_features(d,c,splits=('train','dev','test'))
        for fn, n in [(ablation.run_loss_ablation,6), (ablation.run_logsigma_ablation,3),
                      (ablation.run_consistency_experiment,2),(ablation.run_correction_experiment,20),
                      (ablation.run_translation_experiment,8)]:
            result = fn(d,f,c)
            assert len(result)==n, (fn.__name__,len(result))
            print('PASS',fn.__name__,n)
        run = Path(c['run_dir'])
        assert len(list((run/'correction').glob('seed*/*_test.csv')))==20
        assert len(list((run/'correction').glob('seed*/*/*.cbm')))==16
        assert not list(run.rglob('*.zip'))
        for seed in (42,123):
            split = pd.read_csv(run/'correction'/f'seed{seed}'/'meta_split.csv')
            assert split.groupby('group_id').partition.nunique().max()==1
            inner = pd.read_csv(run/'correction'/f'seed{seed}'/'catboost_inner_split.csv')
            assert inner.groupby('group_id').partition.nunique().max()==1
            assert inner.groupby('partition').dataset.nunique().eq(10).all()
        assert pd.read_csv(run/'correction/seed42/meta_split.csv').equals(pd.read_csv(run/'correction/seed123/meta_split.csv'))
        print('PASS correction artifacts, saved-model round trips (runner asserts), matched group splits')
        # Mathematical equivalence, including gradients; CCC skips too-small and constant targets.
        p=torch.tensor([[3.,5.],[4.,6.],[6.,7.]],requires_grad=True)
        y=torch.tensor([[5.,6.],[6.,7.],[6.,6.]])
        x=losses.GlobalLogSigma(); z=losses.GroupLogSigma(6)
        with torch.no_grad():
            x.log_vars.copy_(torch.tensor([.2,-.4])); z.log_vars.copy_(x.log_vars.repeat(6,1))
        a=x.loss(p,y); b=z.loss(p,y,torch.tensor([0,1,1]))
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a,p,retain_graph=True)[0],torch.autograd.grad(b,p)[0])
        u=torch.arange(8,dtype=torch.float32).requires_grad_()
        assert losses.concordance_coefficient(u[:7],u[:7]) is None
        assert losses.concordance_coefficient(u,torch.ones_like(u)) is None
        losses.concordance_coefficient(u,u.detach().flip(0)).backward()
        assert torch.isfinite(u.grad).all()
        assert np.isclose(correction.dataset_balanced_weights(['a','a','b']).mean(),1.)
        print('PASS LogSigma parity, CCC math, weights')
        # Actual fit_head with batch 128, sufficient varying labels per dataset.
        rows=[]; matrices=[]
        for i in range(8):
            for row, vector in zip(f['rows']['train'],f['features']['train']):
                copied={**row,'sample_id':f'{row["sample_id"]}_{i}', 'row_key':f'{row["row_key"]}_{i}', 'text':f'{row["text"]} replica {i}'}
                rows.append(copied); matrices.append(vector)
        mat=np.asarray(matrices)
        result=fit_head('H5',rows,mat,f['rows']['dev'],f['features']['dev'],42,1,128,1,run/'ccc128',8,config=c,ccc_lambda_v=.1,ccc_lambda_a=.1)
        coverage=pd.read_csv(run/'ccc128/ccc_coverage.csv')
        assert coverage.groupby('axis').valid_batches.sum().gt(0).all()
        assert set(coverage.dataset)==set(data.DATASET_ORDER)
        print('PASS CCC active in actual batch-128 training:',coverage.groupby('axis').valid_batches.sum().to_dict())
        # Five-fold OOF with true fold-local early stopping; no outer groups cross partitions.
        ff={**f,'rows':{**f['rows'],'train':rows},'features':{**f['features'],'train':mat},'folds':data.grouped_folds(rows,5,42)}
        cc={**c,'run_dir':run/'oof5','oof_epochs':1,'oof_inner_early_stop':True,'oof_split_seed':42,'batch_size':128}
        oof=cross_validation.run_grouped_oof(ff,{'selected':['H5'],'config':cc},cc)
        assert len(oof)==len(rows) and oof.row_key.is_unique
        for path in (run/'oof5/oof/H5').glob('fold*/split.csv'):
            split=pd.read_csv(path)
            assert set(split.partition)=={'outer','fit','inner_valid'}
            assert split.groupby('group_id').partition.nunique().max()==1
        print('PASS five-fold OOF with inner validation')
        # Reuse identity changes with LR, data, and cached feature values.
        identity=ablation._training_identity(f,c,42,{})
        assert identity!=ablation._training_identity(f,{**c,'head_lr':.01},42,{})
        changed=f['features']['train'].copy(); changed[0,0]+=1
        assert identity!=ablation._training_identity({**f,'features':{**f['features'],'train':changed}},c,42,{})
        assert ablation._matching_checkpoint(c,identity,run/'new') is not None
        assert ablation._matching_checkpoint(c,ablation._training_identity(f,{**c,'head_lr':.01},42,{}),run/'new') is None
        print('PASS checkpoint reuse identity')
        # Accepted translation and conservative fallback; infrastructure errors propagate.
        row=dict(text='плохой сервис',aspect='сервис',language='rus',dataset='rus_restaurant',dataset_id=4,row_key='x',sample_id='x',source_index=0)
        class Good:
            def translate(self,text,*args): return 'Bad service' if text==row['text'] else 'service'
        class Bad:
            def translate(self,text,*args): return 'Food is delicious' if text==row['text'] else 'service'
        class Broken:
            def translate(self,*args): raise RuntimeError('CUDA out of memory')
        translated,_,report=translation.translate_rows([row],Good())
        assert translated[0]['language']=='eng' and translated[0]['row_key']=='x' and report['translated']==1
        assert translation.translate_rows([row],Bad())[0][0]==row
        try: translation.translate_rows([row],Broken())
        except RuntimeError as exc: assert 'out of memory' in str(exc)
        else: raise AssertionError('OOM swallowed')
        assert json.loads((run/'translation/provenance.json').read_text())['dev']['translated']>0
        print('PASS translation routing, fallback and infrastructure error')
        # ZIP structure only, using the low-level writer with fake data in temporary storage.
        frame=evaluation.prediction_frame(f['rows']['test'],np.full((len(f['rows']['test']),2),5.),'H5',42,'synthetic')
        assert 'gold_v' not in frame
        assert ablation._export_zip(d,{**c,'export_submission':True},frame,'smoke_guard') is None
        try: ablation._require_test({'export_submission':True},None,None)
        except RuntimeError: pass
        else: raise AssertionError('missing test accepted')
        checked=submission.export_split(d,frame,run/'test_fixture_files','test')
        path=submission.write_submission_zip(run/'test_fixture_files',checked,run/'test_fixture.zip')
        with zipfile.ZipFile(path) as zf:
            assert len(zf.namelist())==10 and zf.testzip() is None
        try: ablation._export_zip(d,{**c,'mode':'full','export_submission':True},frame,'wrong_counts')
        except RuntimeError as exc: assert '20 records' in str(exc)
        else: raise AssertionError('wrong full counts accepted')
        print('PASS test-label guard, ZIP structure, smoke/full-count guards')
        print('ALL CHECKS PASSED (synthetic CPU only)')

if __name__=='__main__':
    main()
