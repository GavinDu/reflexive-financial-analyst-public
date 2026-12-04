"""Actual sealed typed walk-forward run in bounded local JSONL hash-chain store."""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
import os

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden import walkforward
from reflexive.research.hidden.fold_audit_seal import (
    seal_typed_walkforward_research_run, _canonical,
)
from reflexive.research.hidden.local_audit_chain import (
    append_sealed_typed_run, verify_local_audit_chain,
    LocalAuditChainSnapshot,
)

CONFIG={'target':'SPY','horizon':5,'step':20,'n_factors':2,'min_events':2,
        'min_assets':2,'z_thresh':3.0,'factor_basis':'train_frozen',
        'event_response_family':'typed_car_h5'}


@pytest.fixture(scope='module')
def evidence():
    rng=np.random.default_rng(10)
    ix=pd.bdate_range('2024-01-02',periods=420,tz='UTC')
    returns=rng.normal(0,.01,(420,4))
    returns[[70,85,105,160,176,200,226,251,271,288,300,316,329],:] *= 12
    px=pd.DataFrame(100*np.exp(np.cumsum(returns,axis=0)),index=ix,
                    columns=['SPY','QQQ','IWM','DIA'])
    audit=[]
    scores=walkforward.walk_forward_event_score(
        px,'SPY',horizon=5,step=20,n_factors=2,min_events=2,z_thresh=3.,
        min_assets=2,factor_basis='train_frozen',event_response_family='typed_car_h5',
        fold_audit=audit)
    assert len(scores)==5
    seal=seal_typed_walkforward_research_run(
        px,audit,scores,declared_code_sha='a'*40,
        declared_dependency_sha='b'*64,experiment_config=CONFIG)
    return px,audit,scores,seal


def test_real_original_typed_run_appends_private_model_only_hash_chain(tmp_path,evidence):
    px,audit,scores,seal=evidence
    path=tmp_path/'research-audit.jsonl'
    s=append_sealed_typed_run(path,'run-frozen-01',seal)
    assert isinstance(s,LocalAuditChainSnapshot)
    assert s.accepted_run_count==1
    assert s.most_recent_run_id=='run-frozen-01'
    assert len(s.chain_head_sha256)==64
    assert s.model_only
    assert not s.original_source_first_known_attested
    assert not s.broker_execution_allowed and not s.promotion_authorized
    assert verify_local_audit_chain(path,expected_chain_head=s.chain_head_sha256)==s
    mode=path.stat().st_mode & 0o777
    assert mode & 0o077 == 0
    raw=path.read_bytes()
    assert raw.endswith(b'\n')
    assert b'\"broker_execution_allowed\"' not in raw
    assert b'\"SPY\"' not in raw
    assert b'\"QQQ\"' not in raw
    assert b'\"ll_gain\"' not in raw
    rec=json.loads(raw)
    assert rec['sealed_content_sha256']==seal.content_sha256
    assert rec['source_sha256']==seal.local_source_sha256
    assert rec['scheduled_folds']==8 and rec['scored_folds']==5
    assert rec['previous_record_sha256']=='0'*64


def test_exact_duplicate_run_id_is_idempotent_after_other_runs(tmp_path,evidence):
    seal=evidence[-1]
    path=tmp_path/'log'
    first=append_sealed_typed_run(path,'r1',seal)
    second=append_sealed_typed_run(path,'r2',seal,expected_previous_head=first.chain_head_sha256)
    size=path.stat().st_size
    assert append_sealed_typed_run(path,'r1',seal)==second
    assert path.stat().st_size==size
    assert second.accepted_run_count==2
    assert verify_local_audit_chain(path)==second


def test_same_id_with_revised_source_sha_rejected_without_appending(tmp_path,evidence):
    px,audit,scores,seal=evidence
    path=tmp_path/'log'
    old=append_sealed_typed_run(path,'r1',seal)
    modified=px.copy();modified.iloc[-1,0] += .5
    new_seal=seal_typed_walkforward_research_run(
        modified,audit,scores,declared_code_sha='a'*40,
        declared_dependency_sha='b'*64,experiment_config=CONFIG)
    assert new_seal.content_sha256!=seal.content_sha256
    with pytest.raises(ValueError,match='conflicting duplicate'):
        append_sealed_typed_run(path,'r1',new_seal)
    assert verify_local_audit_chain(path)==old


def test_stale_expected_chain_head_fails_under_lock_not_overwrites(tmp_path,evidence):
    path=tmp_path/'log';seal=evidence[-1]
    initial=append_sealed_typed_run(path,'r1',seal)
    second=append_sealed_typed_run(path,'r2',seal)
    with pytest.raises(ValueError,match='stale expected'):
        append_sealed_typed_run(path,'r3',seal,expected_previous_head=initial.chain_head_sha256)
    assert verify_local_audit_chain(path)==second


def test_private_file_refuses_symlink_and_hardlinked_targets(tmp_path,evidence):
    seal=evidence[-1]
    path=tmp_path/'log'
    old=append_sealed_typed_run(path,'r1',seal)
    shortcut=tmp_path/'shortcut';shortcut.symlink_to(path)
    with pytest.raises((OSError,ValueError)):
        append_sealed_typed_run(shortcut,'r2',seal)
    with pytest.raises((OSError,ValueError)):
        verify_local_audit_chain(shortcut)
    hardlink=tmp_path/'alias'
    os.link(path,hardlink)
    with pytest.raises(ValueError,match='single-owner'):
        append_sealed_typed_run(path,'r2',seal)
    hardlink.unlink()
    assert verify_local_audit_chain(path)==old


def test_nonprivate_file_permissions_are_not_accepted(tmp_path,evidence):
    seal=evidence[-1];path=tmp_path/'log'
    append_sealed_typed_run(path,'r1',seal)
    path.chmod(0o644)
    with pytest.raises(ValueError,match='single-owner'):
        verify_local_audit_chain(path)
    with pytest.raises(ValueError,match='single-owner'):
        append_sealed_typed_run(path,'r2',seal)


def test_incomplete_crash_tail_is_fail_closed_without_repair(tmp_path,evidence):
    seal=evidence[-1];path=tmp_path/'log'
    append_sealed_typed_run(path,'r1',seal)
    data=path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError,match='truncated|corrupted'):
        verify_local_audit_chain(path)
    with pytest.raises(ValueError,match='truncated|corrupted'):
        append_sealed_typed_run(path,'r2',seal)
    assert path.read_bytes()==data[:-1]


def test_record_digest_and_previous_chain_link_tamper_denied(tmp_path,evidence):
    seal=evidence[-1];path=tmp_path/'log'
    append_sealed_typed_run(path,'r1',seal)
    append_sealed_typed_run(path,'r2',seal)
    data=path.read_bytes()
    for key,value in (('record_sha256','f'*64),
                      ('previous_record_sha256','f'*64),
                      ('sequence',42)):
        rows=[json.loads(x) for x in data.splitlines()]
        rows[1][key]=value
        path.write_bytes(b''.join(_canonical(r)+b'\n' for r in rows))
        with pytest.raises(ValueError,match='invalid|mismatched'):
            verify_local_audit_chain(path)
    path.write_bytes(data)
    assert verify_local_audit_chain(path).accepted_run_count==2


def test_rewritten_all_hashes_only_detectable_with_external_head(tmp_path,evidence):
    seal=evidence[-1];path=tmp_path/'log'
    old=append_sealed_typed_run(path,'r1',seal)
    record=json.loads(path.read_text())
    record['source_sha256']='f'*64
    record['record_sha256']=sha256(_canonical({k:v for k,v in record.items()
                                              if k!='record_sha256'})).hexdigest()
    path.write_bytes(_canonical(record)+b'\n')
    # A completely rewritten self-hashed chain CAN verify without an
    # independent anchor. This test explicitly documents the security limit.
    assert verify_local_audit_chain(path).chain_head_sha256!=old.chain_head_sha256
    with pytest.raises(ValueError,match='independently held head'):
        verify_local_audit_chain(path,expected_chain_head=old.chain_head_sha256)


def test_invalid_json_duplicate_key_and_noncanonical_format_rejected(tmp_path,evidence):
    seal=evidence[-1];path=tmp_path/'log'
    append_sealed_typed_run(path,'r1',seal)
    good=path.read_bytes()
    rec=json.loads(good)
    for corruption in (good.replace(b'\"run_id\":',b'\"run_id\":\"bogus\",\"run_id\":',1),
                       _canonical(rec)[:-1]+b', \"surprise\": true}\n',
                       json.dumps(rec,sort_keys=True).encode()+b'\n',
                       good+b'\n'):
        path.write_bytes(corruption)
        with pytest.raises(ValueError,match='corrupted|canonical|unknown|incomplete'):
            verify_local_audit_chain(path)
    path.write_bytes(good)
    assert verify_local_audit_chain(path).accepted_run_count==1


@pytest.mark.parametrize('bad',[None,True,123,'','with space','a\nline','x'*97])
def test_run_identity_is_bounded_not_llm_text_or_order_fields(tmp_path,evidence,bad):
    path=tmp_path/'log'
    with pytest.raises(ValueError,match='literal run'):
        append_sealed_typed_run(path,bad,evidence[-1])
    assert not path.exists()


def test_unknown_untyped_seal_is_refused_without_creating_file(tmp_path):
    path=tmp_path/'log'
    with pytest.raises(ValueError,match='typed original'):
        append_sealed_typed_run(path,'r1',{'authority':True})
    assert not path.exists()


def test_bogus_original_sha_and_source_metadata_rejected_without_creation(tmp_path,evidence):
    from copy import copy
    seal=evidence[-1]
    path=tmp_path/'log'
    for name,value in (('content_sha256','f'*64),('local_source_sha256','f'*64),
                       ('scored_folds',99)):
        forged=copy(seal)
        object.__setattr__(forged,name,value)
        with pytest.raises(ValueError,match='corrupted|inconsistent'):
            append_sealed_typed_run(path,'r1',forged)
    assert not path.exists()


def test_forged_result_flags_and_wrong_count_rejected(tmp_path,evidence):
    path=tmp_path/'log'
    snap=append_sealed_typed_run(path,'r1',evidence[-1])
    for forged in ({'broker_execution_allowed':True},
                   {'promotion_authorized':True},
                   {'model_only':False},
                   {'accepted_run_count':99999},
                   {'chain_head_sha256':'illegal'}):
        with pytest.raises(ValueError,match='forged'):
            replace(snap,**forged)
    assert not hasattr(snap,'submit_to_broker')


def test_externally_held_bad_expected_sha_shape_denied(tmp_path,evidence):
    path=tmp_path/'log'; seal=evidence[-1]
    with pytest.raises(ValueError,match='expected prior'):
        append_sealed_typed_run(path,'r1',seal,expected_previous_head=True)
    assert not path.exists()
    old=append_sealed_typed_run(path,'r1',seal)
    with pytest.raises(ValueError,match='expected head'):
        verify_local_audit_chain(path,expected_chain_head='zz')
    assert verify_local_audit_chain(path)==old


def test_untrusted_evidence_not_written_as_raw_price_or_custody_statement(tmp_path,evidence):
    path=tmp_path/'research.jsonl'
    append_sealed_typed_run(path,'untrusted-research',evidence[-1])
    blob=path.read_text()
    assert 'll_cond' not in blob
    assert 'first_known_verified' not in blob
    assert 'SPY' not in blob
    assert 'QQQ' not in blob
    assert 'model_response' not in blob
    assert 'broker_execution_allowed' not in blob
    assert '2024-01-02' not in blob


def test_existing_log_truncated_to_zero_is_not_silently_treated_as_new(tmp_path,evidence):
    path=tmp_path/'log';seal=evidence[-1]
    append_sealed_typed_run(path,'r1',seal)
    path.write_bytes(b'')
    with pytest.raises(ValueError,match='truncated|empty'):
        append_sealed_typed_run(path,'r2',seal)
    assert path.read_bytes()==b''
