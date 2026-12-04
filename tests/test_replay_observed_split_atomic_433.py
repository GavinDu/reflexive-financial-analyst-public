"""Direct OOS evaluator cannot bypass original manifest split/revision integrity."""
from __future__ import annotations

import importlib.util
import sys
from copy import deepcopy
from types import ModuleType

import pandas as pd
import pytest

module_name = 'reflexive.research.hidden.walkforward'
if module_name not in sys.modules and importlib.util.find_spec(module_name) is None:
    stub = ModuleType(module_name)
    stub.walk_forward_event_score = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('unavailable original scorer'))
    sys.modules[module_name] = stub

from test_replay_fold_schedule_atomic_431 import audit_fold, source_and_spec

import reflexive.research.hidden.walkforward_replay as replay


def _source_spec():
    data, spec, dates = source_and_spec()
    return data, deepcopy(spec), dates


def evaluate_bad(monkeypatch, spec, data):
    def must_not_score(*args, **kwargs):
        raise AssertionError('untrusted split reached the scorer before source validation')
    monkeypatch.setattr(replay, 'walk_forward_event_score', must_not_score)
    with pytest.raises(ValueError, match='source split|replay.*clock|revision.*identity'):
        replay.evaluate_hidden_oos_replay(spec, {'prices': data})


@pytest.mark.parametrize('which', [
    'equal_train_and_test', 'reversed_train_and_test', 'reversed_test_end',
    'test_end_before_source_end', 'missing_train_end', 'bad_train_end_type',
    'naive_test_start', 'naive_decision', 'non_source_train_time',
    'non_source_test_start', 'non_source_test_end',
])
def test_direct_evaluator_refuses_nonobserved_or_overlapping_split_clocks(monkeypatch, which):
    data, spec, dates = _source_spec()
    split=spec['train_test_split']
    if which == 'equal_train_and_test':
        split['train_end'] = split['test_start']
    elif which == 'reversed_train_and_test':
        split['train_end'] = dates[258].isoformat()
    elif which == 'reversed_test_end':
        split['test_end'] = dates[256].isoformat()
    elif which == 'test_end_before_source_end':
        split['test_end'] = dates[-2].isoformat()
    elif which == 'missing_train_end':
        split.pop('train_end')
    elif which == 'bad_train_end_type':
        split['train_end'] = 123456789
    elif which == 'naive_test_start':
        split['test_start'] = dates[257].tz_localize(None).isoformat()
    elif which == 'naive_decision':
        spec['decision_asof'] = dates[-1].tz_localize(None).isoformat()
    elif which == 'non_source_train_time':
        split['train_end'] = (dates[256] + pd.Timedelta(minutes=1)).isoformat()
    elif which == 'non_source_test_start':
        split['test_start'] = (dates[257] + pd.Timedelta(minutes=1)).isoformat()
    else:
        split['test_end'] = (dates[-1] - pd.Timedelta(minutes=1)).isoformat()
    evaluate_bad(monkeypatch, spec, data)


@pytest.mark.parametrize('revision', ['', '   ', None, [], True, 0])
def test_direct_replay_refuses_blank_or_coercive_source_revision_id(monkeypatch, revision):
    data, spec, _ = _source_spec()
    spec['source_revision_ids']['prices'] = revision
    evaluate_bad(monkeypatch, spec, data)


def test_direct_valid_observed_split_is_still_research_only(monkeypatch):
    data, spec, dates = _source_spec()
    def scorer(*args, fold_audit, **kwargs):
        fold_audit.extend([audit_fold(dates[257]), audit_fold(dates[262])])
        return pd.DataFrame(columns=['date','ll_cond','ll_uncond','ll_gain','n_events','ess'])
    monkeypatch.setattr(replay, 'walk_forward_event_score', scorer)
    report, evidence = replay.evaluate_hidden_oos_replay(spec, {'prices': data})
    assert report['n_scheduled'] == 2
    assert report['result_reason'] == 'NO_OOS_SCORES'
    assert report['performance_verdict'] == 'INCONCLUSIVE'
    assert report['broker_execution_allowed'] is False
    assert evidence['source_first_known_attested'] is False


def test_valid_source_split_can_use_equivalent_aware_utc_offset_spelling(monkeypatch):
    data, spec, dates = _source_spec()
    spec['train_test_split']['train_end'] = dates[256].isoformat().replace('+00:00','Z')
    spec['train_test_split']['test_start'] = dates[257].isoformat().replace('+00:00','Z')
    def scorer(*args, fold_audit, **kwargs):
        fold_audit.extend([audit_fold(dates[257]), audit_fold(dates[262])])
        return pd.DataFrame(columns=['date','ll_cond','ll_uncond','ll_gain','n_events','ess'])
    monkeypatch.setattr(replay, 'walk_forward_event_score', scorer)
    report, _ = replay.evaluate_hidden_oos_replay(spec, {'prices': data})
    assert report['n_scheduled'] == 2
