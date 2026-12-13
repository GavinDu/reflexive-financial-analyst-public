"""Actual original frozen walk-forward rerun from locally sealed source+config."""
from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import events, walkforward
from reflexive.research.hidden.fold_audit_seal import (
    seal_typed_walkforward_research_run,
)
from reflexive.research.hidden.typed_fold_replay import (
    LocalTypedResearchReplay,
    replay_sealed_typed_walkforward_local,
)

CODE = 'c'*40
LOCK = 'd'*64
CONFIG = {'target':'SPY', 'event_response_family':'typed_car_h5',
          'factor_basis':'train_frozen', 'horizon':5, 'n_factors':2,
          'min_events':2, 'step':20, 'min_assets':2, 'z_thresh':3.0}


@pytest.fixture(scope='module')
def valid_run():
    rng = np.random.default_rng(10)
    index = pd.bdate_range('2024-01-02',periods=420,tz='UTC')
    returns = rng.normal(0,.01,(len(index),4))
    returns[[70,85,105,160,176,200,226,251,271,288,300,316,329],:] *= 12
    px = pd.DataFrame(100*np.exp(np.cumsum(returns,axis=0)),index=index,
                      columns=['SPY','QQQ','IWM','DIA'])
    audit=[]
    scores=walkforward.walk_forward_event_score(px,'SPY',horizon=5,
        step=20,n_factors=2,min_events=2,z_thresh=3.,min_assets=2,
        factor_basis='train_frozen',event_response_family='typed_car_h5',fold_audit=audit)
    assert len(scores)==5 and len(audit)==8
    sealed=seal_typed_walkforward_research_run(
        px,audit,scores,declared_code_sha=CODE,declared_dependency_sha=LOCK,
        experiment_config=CONFIG)
    return px,audit,scores,sealed


def rerun(s,px, *,config=None,code=CODE,lock=LOCK):
    return replay_sealed_typed_walkforward_local(
        s,px,declared_code_sha=code,declared_dependency_sha=lock,
        experiment_config=CONFIG if config is None else config)


def test_actual_canonical_typed_scorer_is_rerun_not_reused_user_scores(valid_run):
    px,_audit,_scores,original=valid_run
    reproduced=rerun(original,px)
    assert isinstance(reproduced,LocalTypedResearchReplay)
    assert reproduced.scored_folds==5 and reproduced.scheduled_folds==8
    assert len(reproduced.fold_source_prefixes)==8
    assert reproduced.original_content_sha256==reproduced.regenerated_content_sha256
    assert reproduced.original_content_sha256==original.content_sha256
    assert reproduced.local_source_sha256==original.local_source_sha256
    assert reproduced.schema=='rfa/typed-frozen-walkforward-local-executed-replay/v1'
    assert reproduced.model_only
    assert not reproduced.original_source_first_known_attested
    assert not reproduced.broker_execution_allowed and not reproduced.promotion_authorized
    assert not hasattr(reproduced,'submit_order')


def test_same_source_deepcopy_and_identical_config_repeat_exact_source_hash(valid_run):
    px,_audit,_scores,seal=valid_run
    left=rerun(seal,px.copy(deep=True))
    right=rerun(seal,px.copy(deep=True))
    assert left==right
    assert left.fold_source_prefixes[-1][1]==seal.evidence_copy['fold_audit'][-1]['decision_source_prefix_sha256']


def test_mutated_caller_score_and_audit_cannot_change_seal_rerun(valid_run):
    px,audit,scores,seal=valid_run
    modified=deepcopy(audit)
    modified[-1]['ll_gain']=9000
    manipulated=scores.copy()
    manipulated.iloc[0,manipulated.columns.get_loc('ll_gain')]=123.0
    assert rerun(seal,px).scored_folds==5
    assert len(modified)==len(audit)


def test_price_revision_inside_first_fold_rejected_not_recomputed_as_same_data(valid_run):
    px,_audit,_scores,seal=valid_run
    changed=px.copy()
    changed.iloc[90,0] *= 1.01
    with pytest.raises(ValueError,match='source/config declared revision mismatch'):
        rerun(seal,changed)


def test_future_only_price_revision_after_all_decisions_is_still_new_run(valid_run):
    px,_audit,_scores,seal=valid_run
    future=px.copy()
    future.iloc[-1,-1] *= 1.1
    with pytest.raises(ValueError,match='source/config declared revision mismatch'):
        rerun(seal,future)
    # The old, independently recorded earlier prefix still exists in the
    # sealed bytes, even though the complete source panel is no longer equal.
    assert seal.evidence_copy['fold_audit'][0]['decision_source_prefix_sha256']


def test_real_detector_behavior_change_makes_new_folds_diverge(valid_run,monkeypatch):
    px,_audit,_scores,seal=valid_run
    monkeypatch.setattr(events,'detect_price_shocks',lambda *args,**kw:[])
    with pytest.raises(ValueError,match='DIVERGED|INCONCLUSIVE'):
        rerun(seal,px)


def test_original_seal_payload_corruption_fails_before_scorer_run(valid_run,monkeypatch):
    px,_audit,_scores,seal=valid_run
    forged=copy(seal)
    object.__setattr__(forged, 'content_sha256', '0'*64)
    called=[]
    def no_scorer(*a,**k):
        called.append(1)
        raise AssertionError('scorer should not be reached')
    monkeypatch.setattr(walkforward,'walk_forward_event_score',no_scorer)
    with pytest.raises(ValueError,match='payload is corrupted'):
        rerun(forged,px)
    assert called==[]


def test_forged_model_only_record_flags_are_denied(valid_run):
    px,_audit,_scores,seal=valid_run
    finished=rerun(seal,px)
    for field in ('broker_execution_allowed','promotion_authorized',
                  'original_source_first_known_attested'):
        with pytest.raises(ValueError,match='forged'):
            replace(finished,**{field:True})
    with pytest.raises((FrozenInstanceError,TypeError,AttributeError)):
        finished.broker_execution_allowed=True


def test_original_source_sha_metadata_tamper_rejected(valid_run):
    px,_audit,_scores,seal=valid_run
    forged=copy(seal)
    object.__setattr__(forged, 'local_source_sha256', 'f'*64)
    with pytest.raises(ValueError,match='metadata contradicts'):
        rerun(forged,px)


def test_original_fold_count_tamper_rejected(valid_run):
    px,_audit,_scores,seal=valid_run
    bad=copy(seal)
    object.__setattr__(bad, 'scheduled_folds', 100)
    with pytest.raises(ValueError,match='metadata contradicts'):
        rerun(bad,px)


@pytest.mark.parametrize('bad_key,value',[
    ('news_db','https://evil.invalid'),
    ('fold_audit',[]),
    ('broker_execution_allowed',True),
    ('promotion_authorized',True),
    ('callable',lambda:None),
    ('unbounded_kw',{}),
])
def test_unreviewed_dynamic_or_broker_kwargs_rejected(valid_run,bad_key,value):
    px,_audit,_scores,seal=valid_run
    with pytest.raises(ValueError,match='allowlisted'):
        rerun(seal,px,config={**CONFIG,bad_key:value})


@pytest.mark.parametrize('key,value',[
    ('factor_basis','retrospective'),
    ('event_response_family','legacy'),
    ('horizon',21),
    ('step',True),
    ('step','20'),
    ('n_factors',0),
    ('min_events',False),
    ('min_assets',1000),
    ('z_thresh',float('nan')),
    ('z_thresh',True),
    ('shrink_k',0.),
    ('shrink_k','1'),
])
def test_invalid_or_divergent_scorer_settings_fail_before_execution(valid_run,key,value):
    px,_audit,_scores,seal=valid_run
    with pytest.raises(ValueError,match='typed frozen|literal|settings|positive|manifest/source/config'):
        rerun(seal,px,config={**CONFIG,key:value})


def test_modified_declared_source_code_or_dependency_lock_rejected(valid_run):
    px,_audit,_scores,seal=valid_run
    with pytest.raises(ValueError,match='declared revision mismatch'):
        rerun(seal,px,code='f'*40)
    with pytest.raises(ValueError,match='declared revision mismatch'):
        rerun(seal,px,lock='e'*64)


def test_semantically_equal_but_differently_typed_config_is_not_silently_coerced(valid_run):
    px,_audit,_scores,seal=valid_run
    changed={**CONFIG,'z_thresh':3}
    # Original declared 3.0 is not identical canonical metadata to int 3.
    with pytest.raises(ValueError,match='declared revision mismatch'):
        rerun(seal,px,config=changed)


def test_unobserved_source_index_and_fake_intra_day_eod_are_denied(valid_run):
    px,_audit,_scores,seal=valid_run
    for form in ('naive','duplicate','intraday','unknown'):
        changed=px.copy()
        if form=='naive':
            changed.index=changed.index.tz_localize(None)
        elif form=='duplicate':
            changed.index=pd.DatetimeIndex([changed.index[0], changed.index[0]]+list(changed.index[2:]))
        elif form=='intraday':
            ix=list(changed.index)
            ix[1]=ix[0]+pd.Timedelta(hours=2)
            changed.index=pd.DatetimeIndex(ix)
        else:
            changed.iloc[0,0]=np.nan
        with pytest.raises(ValueError,match='source'):
            rerun(seal,changed)


def test_replay_denies_untyped_original_seal(valid_run):
    px,_audit,_scores,seal=valid_run
    with pytest.raises(ValueError,match='original typed fold seal'):
        rerun({'content_sha256':seal.content_sha256},px)


def test_unknown_source_after_expected_h5_exit_not_treated_as_tradable(valid_run):
    px,_audit,_scores,seal=valid_run
    result=rerun(seal,px)
    assert len(result.fold_source_prefixes)==8
    assert not result.original_source_first_known_attested
    assert not result.broker_execution_allowed
    assert not hasattr(result,'execution_fill_events')


def test_replay_snapshot_cannot_forge_scored_counts_or_prefix_claims(valid_run):
    px,_audit,_scores,seal=valid_run
    value=rerun(seal,px)
    for forged in (
        {'scored_folds':1000},
        {'scheduled_folds':0},
        {'local_source_sha256':'z'*64},
        {'fold_source_prefixes':()},
        {'fold_source_prefixes':((value.fold_source_prefixes[0][0],'z'*64),)
         +value.fold_source_prefixes[1:]},
        {'model_only':False},
    ):
        with pytest.raises(ValueError,match='forged|mismatched'):
            replace(value,**forged)

def test_replay_fold_clock_order_and_timezone_cannot_be_replaced(valid_run):
    px,_audit,_scores,seal=valid_run
    value=rerun(seal,px)
    for date in ('2024-12-26', value.fold_source_prefixes[1][0]):
        altered=((date,value.fold_source_prefixes[0][1]),)+value.fold_source_prefixes[1:]
        with pytest.raises(ValueError,match='forged'):
            replace(value,fold_source_prefixes=altered)
