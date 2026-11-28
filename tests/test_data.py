import json
import numpy as np
import pytest

from src.data import (DATASET_ORDER, connected_groups, grouped_partition, grouped_folds,
                      load_split_file, prepare_data, row_sampling_weights)
from src.utils import load_config
from conftest import fixture_rows


def test_test_gold_is_never_parsed_and_annotations_are_not_features(tmp_path):
    path=tmp_path/'eng_restaurant_test_task1.jsonl'
    path.write_text(json.dumps({'ID':'x','Text':'Good service','Aspect_VA':[{'Aspect':'service','VA':{'invalid':'must not be parsed'},'Opinion':'forbidden'}]})+'\n')
    row=load_split_file(path,'eng','restaurant','test')['instances'][0]
    assert row['valence'] is row['arousal'] is None
    assert 'opinion' not in row


def test_train_filtering_preserves_duplicate_aspects(tmp_path):
    path=tmp_path/'eng_restaurant_train_task1.jsonl'
    path.write_text(json.dumps({'ID':'x','Text':'service','Aspect_VA':[
        {'Aspect':'NULL','VA':'5#5'}, {'Aspect':'service','VA':'5#16.5'},
        {'Aspect':'service','VA':'4#6'}, {'Aspect':'service','VA':'6#7'}]})+'\n')
    bundle=load_split_file(path,'eng','restaurant','train')
    assert len(bundle['instances'])==2
    assert bundle['diagnostics']['null_skipped']==1
    assert len(bundle['diagnostics']['quarantined'])==1


def test_groups_connect_records_normalized_duplicates_and_verified_translations():
    rows=fixture_rows(1)[:4]
    rows[1].update(text=' Ｓｅｒｖｉｃｅ   IS GOOD ')
    rows[0].update(text='service is good')
    rows[2].update(alignment_key='translated-x')
    rows[3].update(alignment_key='translated-x')
    groups=connected_groups(rows)
    assert groups[0]==groups[1] and groups[2]==groups[3]
    # Equal IDs alone in unrelated datasets do not imply parallel records.
    rows[2].pop('alignment_key'); rows[3].pop('alignment_key')
    rows[3]['sample_id']=rows[2]['sample_id']
    assert connected_groups(rows)[2]!=connected_groups(rows)[3]


def test_partition_and_folds_are_reproducible_and_cover_datasets():
    rows=fixture_rows(30)
    table=grouped_partition(rows)
    assert table.equals(grouped_partition(rows))
    assert table.groupby('group').partition.nunique().max()==1
    assert table.groupby('partition').dataset.nunique().eq(10).all()
    counts=table.partition.value_counts(normalize=True)
    assert abs(counts['neural_train']-.8)<.04
    assert abs(counts['calibration']-.15)<.04
    folds=grouped_folds(rows,5)
    assert np.array_equal(folds,grouped_folds(rows,5))
    for f in set(folds):
        assert {rows[i]['dataset'] for i in np.flatnonzero(folds==f)}==set(DATASET_ORDER)


def test_sampler_counts_only_fitting_partition():
    rows=fixture_rows(1)+fixture_rows(4)[:4]
    weights,counts=row_sampling_weights(rows,.5)
    assert weights[0]==pytest.approx(counts[rows[0]['dataset']]**-.5)


def test_subsets_retain_transitive_full_corpus_groups():
    rows=fixture_rows(1)[:3]
    rows[1]['text']=rows[0]['text']
    rows[1]['alignment_key']=rows[2]['alignment_key']='bridge'
    groups=connected_groups(rows)
    assert len(set(groups))==1
    for row,group in zip(rows,groups):
        row['connected_group']=group
    # Removing the middle record must not separate its duplicate and translation.
    assert len(set(connected_groups([rows[0],rows[2]])))==1


def test_pinned_official_data_contract_and_overlap_policy(config):
    data=prepare_data(config)
    assert data['report']['totals']=={'train':36432,'dev':3267,'test':16186}
    assert data['report']['null_skipped']==2634
    assert len(data['report']['quarantine'])==3
    assert data['report']['overlap']['excluded_train_rows']==40
    assert data['manifest'].partition.value_counts().to_dict()=={'neural_train':29112,'calibration':5460,'neural_valid':1820}
    assert not any('category' in r or 'opinion' in r for rows in data['active'].values() for r in rows)
    assert all(r['valence'] is r['arousal'] is None for r in data['rows']['test'])
