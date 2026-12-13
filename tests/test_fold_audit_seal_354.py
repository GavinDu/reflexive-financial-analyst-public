"""#354 local research evidence seal: authentic SOURCE must be independently held.

No native broker, append-only signed source receipts, or human release in a hash.
"""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import walkforward
from reflexive.research.hidden.fold_audit_seal import (
    TypedFoldAuditSeal,
    seal_typed_walkforward_research_run,
    verify_typed_walkforward_research_run,
)

CODE = 'a' * 40
LOCK = 'b' * 64
CONFIG = {'target':'SPY', 'event_response_family':'typed_car_h5',
          'factor_basis':'train_frozen', 'horizon':5, 'n_factors':2,
          'min_events':2, 'step':20, 'min_assets':2, 'z_thresh':3.0}


@pytest.fixture(scope='module')
def completed():
    rng = np.random.default_rng(10)
    index = pd.bdate_range('2024-01-02', periods=420, tz='UTC')
    returns = rng.normal(0, .01, (len(index), 4))
    returns[[70,85,105,160,176,200,226,251,271,288,300,316,329],:] *= 12
    px = pd.DataFrame(100 * np.exp(np.cumsum(returns,axis=0)),index=index,
                      columns=['SPY','QQQ','IWM','DIA'])
    audit = []
    scores = walkforward.walk_forward_event_score(
        px,'SPY',horizon=5,step=20,n_factors=2,min_events=2,
        z_thresh=3.,min_assets=2,factor_basis='train_frozen',
        event_response_family='typed_car_h5',fold_audit=audit)
    assert len(scores)==5 and len(audit)==8
    assert [r['status'] for r in audit].count('scored') == 5
    return px,audit,scores


def seal(px,audit,scores,*,code=CODE,lock=LOCK,config=None):
    return seal_typed_walkforward_research_run(
        px,audit,scores,declared_code_sha=code,
        declared_dependency_sha=lock,
        experiment_config=CONFIG if config is None else config)


def verify(s,px,audit,scores,*,code=CODE,lock=LOCK,config=None):
    return verify_typed_walkforward_research_run(
        s,px,audit,scores,declared_code_sha=code,
        declared_dependency_sha=lock,
        experiment_config=CONFIG if config is None else config)


def test_true_unmocked_typed_canonical_run_seals_every_fold_with_value_digest(completed):
    px,audit,scores = completed
    result=seal(px,audit,scores)
    assert isinstance(result,TypedFoldAuditSeal)
    assert len(result.local_source_sha256)==64
    assert len(result.content_sha256)==64
    assert result.scored_folds==5 and result.scheduled_folds==8
    evidence=result.evidence_copy
    assert evidence['schema']=='rfa/typed-frozen-walkforward-local-fold-seal/v1'
    assert evidence['source_assets']==['SPY','QQQ','IWM','DIA']
    assert len(evidence['scored'])==5
    assert evidence['fold_audit'][-1]['status']=='scored'
    assert all(len(row['decision_source_prefix_sha256'])==64
               for row in evidence['fold_audit'])
    assert all(row['realized_price_exit']>row['decision_date']
               for row in evidence['scored'])
    assert verify(result,px,audit,scores) is True
    assert not result.original_source_first_known_attested
    assert not result.broker_execution_allowed and not result.promotion_authorized


def test_duplicate_identical_replay_generates_exact_same_seal(completed):
    px,audit,scores=completed
    a,b=seal(px,audit,scores),seal(px.copy(),deepcopy(audit),scores.copy())
    assert a==b and a.content_sha256==b.content_sha256
    assert a.evidence_copy==b.evidence_copy


def test_source_price_change_even_after_last_scored_cutoff_breaks_full_run_seal(completed):
    px,audit,scores=completed
    old=seal(px,audit,scores)
    changed=px.copy()
    changed.iloc[-1,0] += 1
    assert old.local_source_sha256!=seal(changed,audit,scores).local_source_sha256
    with pytest.raises(ValueError,match='mismatch'):
        verify(old,changed,audit,scores)
    # Prefix source for a PRIOR decision is unaffected by later source edits.
    before=old.evidence_copy['fold_audit'][-1]['decision_source_prefix_sha256']
    after=seal(changed,audit,scores).evidence_copy['fold_audit'][-1]['decision_source_prefix_sha256']
    assert before==after


def test_source_value_edited_inside_earlier_decision_changes_fold_prefix_digest(completed):
    px,audit,scores=completed
    old=seal(px,audit,scores)
    new=px.copy()
    new.loc[new.index[10],'SPY']+=0.5
    changed=seal(new,audit,scores)
    assert changed.evidence_copy['fold_audit'][3]['decision_source_prefix_sha256'] != old.evidence_copy['fold_audit'][3]['decision_source_prefix_sha256']
    with pytest.raises(ValueError,match='mismatch'):
        verify(old,new,audit,scores)


def test_score_log_gain_tamper_fails_closed_even_if_price_hash_same(completed):
    px,audit,scores=completed
    previous=seal(px,audit,scores)
    modified=scores.copy()
    modified.loc[0,'ll_gain']+=0.0001
    # Difference within rounding may be arithmetically possible but must
    # change the full result digest, never preserve a prior signed-looking hash.
    with pytest.raises(ValueError,match='mismatch|cumulative'):
        verify(previous,px,audit,modified)
    modified.loc[0,'ll_gain']=123.0
    with pytest.raises(ValueError,match='contradicts'):
        verify(previous,px,audit,modified)


def test_audit_eligibility_change_breaks_seal_and_cannot_change_past_snapshot(completed):
    px,audit,scores=completed
    sealed=seal(px,audit,scores)
    changed=deepcopy(audit)
    changed[-1]['eligible_events']+=1
    with pytest.raises(ValueError,match='contradicts'):
        verify(sealed,px,changed,scores)
    assert sealed.evidence_copy['fold_audit'][-1]['eligible_events']==audit[-1]['eligible_events']


def test_source_fold_hash_returned_manifest_copy_is_defensive(completed):
    px,audit,scores=completed
    sealed=seal(px,audit,scores)
    content=sealed.content_sha256
    result=sealed.evidence_copy
    result['scored'][0]['ll_cond']=99999
    result['fold_audit'][0]['status']='scored'
    result['experiment_config']['horizon']=21
    assert sealed.content_sha256==content
    assert sealed.evidence_copy['scored'][0]['ll_cond']!=99999
    assert verify(sealed,px,audit,scores) is True
    with pytest.raises((ValueError,TypeError)):
        replace(sealed,broker_execution_allowed=True)
    with pytest.raises((FrozenInstanceError,AttributeError,TypeError)):
        sealed.promotion_authorized=True


def test_declared_code_lock_and_config_revision_are_hash_bound_not_verified(completed):
    px,audit,scores=completed
    sealed=seal(px,audit,scores)
    for code,lock,conf in [ ('c'*40,LOCK,None), (CODE,'d'*64,None),
            (CODE,LOCK,{**CONFIG,'z_thresh':4.0}) ]:
        with pytest.raises(ValueError,match='mismatch'):
            verify(sealed,px,audit,scores,code=code,lock=lock,config=conf)
    for bad in ('','z'*40,'a'*39,True):
        with pytest.raises(ValueError,match='declared'):
            seal(px,audit,scores,code=bad)


def test_wrong_response_family_and_source_origin_refuse_mislabeled_folds(completed):
    px,audit,scores=completed
    for key,value in [('event_response_schema','raw_price'),
                      ('density_label_schema','arithmetic_residual'),
                      ('promotion_authorized',True),
                      ('broker_execution_allowed',True),
                      ('original_source_first_known_attested',True)]:
        mutated=deepcopy(audit)
        mutated[-1][key]=value
        with pytest.raises(ValueError,match='mixed|authority'):
            seal(px,mutated,scores)


def test_scheduled_unresolved_and_skipped_scored_report_cohort_refused(completed):
    px,audit,scores=completed
    mutated=deepcopy(audit)
    mutated[0]['status']='scheduled_unresolved'
    with pytest.raises(ValueError,match='terminal'):
        seal(px,mutated,scores)
    mutated=deepcopy(audit)
    mutated[3]['status']='insufficient_density_support'
    with pytest.raises(ValueError,match='do not match'):
        seal(px,mutated,scores)


def test_forged_frozen_training_sha_or_time_order_refused(completed):
    px,audit,scores=completed
    for key,value in [('fold_training_sha256','f'*63),
                      ('fold_train_end',audit[-1]['decision_date']),
                      ('beta_ready_source_start',audit[-1]['decision_date']),
                      ('fold_factor_columns',['LF2','LF1'])]:
        changed=deepcopy(audit)
        changed[-1][key]=value
        with pytest.raises(ValueError,match='training digest|chronology|factor model'):
            seal(px,changed,scores)


def test_no_score_cannot_be_manufactured_from_empty_decision_evidence(completed):
    px,audit,scores=completed
    with pytest.raises(ValueError,match='match'):
        seal(px,audit,scores.iloc[:0])
    scores2=scores.copy()
    scores2.loc[0,'date']=scores2.loc[1,'date']
    with pytest.raises(ValueError,match='ordered|unique'):
        seal(px,audit,scores2)


def test_wrong_price_source_clocks_missing_values_or_broker_claims_refused(completed):
    px,audit,scores=completed
    for field in ('naive','reversed','missing','intraday'):
        changed=px.copy()
        if field=='naive':changed.index=changed.index.tz_localize(None)
        if field=='reversed':changed=changed.iloc[::-1]
        if field=='missing':changed.iloc[20,0]=np.nan
        if field=='intraday':
            dates=changed.index.to_list();dates[1]=dates[0]+pd.Timedelta(hours=1)
            changed.index=pd.DatetimeIndex(dates)
        with pytest.raises(ValueError,match='source'):
            seal(changed,audit,scores)


def test_nonliteral_authorizations_in_config_are_refused(completed):
    px,audit,scores=completed
    for key in ('broker_execution_allowed','source_first_known_attested',
                'promotion_authorized','paper_trading_allowed'):
        with pytest.raises(ValueError,match='authorization'):
            seal(px,audit,scores,config={**CONFIG,key:True})


def test_numeric_car_is_not_part_of_raw_price_realized_label(completed):
    px,audit,scores=completed
    sealed=seal(px,audit,scores)
    row=sealed.evidence_copy['scored'][0]
    t=pd.Timestamp(row['decision_date']);e=pd.Timestamp(row['realized_price_exit'])
    assert row['realized_raw_price_h5']==pytest.approx(px.loc[e,'SPY']/px.loc[t,'SPY']-1)
    assert 'arithmetic_event_car' not in row
    assert sealed.evidence_copy['fold_audit'][-1]['event_response_schema'].endswith('arithmetic-residual-car/v1')
    assert sealed.evidence_copy['fold_audit'][-1]['density_label_schema'].endswith('raw-price-geometric-h5-decision-exclusive/v1')


def test_cumulative_log_score_cannot_be_edited_without_failing_seal(completed):
    px,audit,scores=completed
    sealed=seal(px,audit,scores)
    corrupt=scores.copy()
    corrupt.loc[0,'cum_ll_gain']=999.0
    with pytest.raises(ValueError,match='cumulative|mismatch'):
        verify(sealed,px,audit,corrupt)


def test_unrecognized_terminal_status_cannot_hide_unscored_fold(completed):
    px,audit,scores=completed
    bad=deepcopy(audit)
    bad[0]['status']='profitable_and_verified'
    with pytest.raises(ValueError,match='status'):
        seal(px,bad,scores)


def test_forged_summary_fields_cannot_change_stored_seal_evidence(completed):
    px,audit,scores=completed
    result=seal(px,audit,scores)
    object.__setattr__(result,'scored_folds',999)
    with pytest.raises(ValueError,match='mismatch'):
        verify(result,px,audit,scores)
