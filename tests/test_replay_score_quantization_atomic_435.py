"""Replay score evidence must obey the actual fitted scorer's output precision."""
from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

import pandas as pd
import pytest

name = 'reflexive.research.hidden.walkforward'
if name not in sys.modules and importlib.util.find_spec(name) is None:
    mod = ModuleType(name)
    mod.walk_forward_event_score = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('full fitted scorer unavailable'))
    sys.modules[name] = mod

from test_replay_fold_support_atomic_427 import original_source, spec

import reflexive.research.hidden.walkforward_replay as replay


def observed(monkeypatch, *, cond=0.3, uncond=0.1, gain=0.2, ess=4.0):
    t = pd.Timestamp('2026-11-03T21:00:00Z')
    def scorer(*args, fold_audit, **kwargs):
        fold_audit.append({
            'decision_date': t.isoformat(), 'status': 'scored',
            'eligible_events': 8,
            'conditional_samples': 30, 'baseline_samples': 100,
            'original_source_first_known_attested': False,
            'promotion_authorized': False, 'broker_execution_allowed': False,
        })
        return pd.DataFrame([{'date': t, 'll_cond': cond, 'll_uncond': uncond,
                              'll_gain': gain, 'n_events': 8, 'ess': ess}])
    monkeypatch.setattr(replay, 'walk_forward_event_score', scorer)
    return replay.evaluate_hidden_oos_replay(spec(), {'prices': original_source()})


@pytest.mark.parametrize('values', [
    {'cond': 0.30001, 'gain': 0.20001},
    {'uncond': 0.10001, 'gain': 0.19999},
    {'gain': 0.20001},
    {'cond': 0.300001, 'gain': 0.200001},
    {'ess': 4.00001},
    {'ess': 2.31},
    {'ess': 7.1234},
])
def test_no_extra_source_likelihood_or_effective_sample_digits(monkeypatch, values):
    # These values passed the previous finite/ESS and 0.00015 gain check,
    # but cannot be produced by the fitted model's explicit round(..., 4/1).
    with pytest.raises(ValueError, match='quantiz|round|precision|scor.*format'):
        observed(monkeypatch, **values)


def test_canonical_four_decimal_ll_and_one_decimal_ess_preserved(monkeypatch):
    report, evidence = observed(monkeypatch, cond=0.1234, uncond=-0.2234,
                                gain=0.3469, ess=4.0)
    assert report['result_reason'] == 'UNVERIFIED_SOURCE'
    assert evidence['scored_rows'][0]['ll_gain'] == 0.3469
    assert report['promotion_authorized'] is False
    assert report['broker_execution_allowed'] is False


def test_canonical_negative_log_likelihood_rounding_and_ess_tenths(monkeypatch):
    report, evidence = observed(monkeypatch, cond=-1.2345, uncond=-1.2346,
                                gain=0.0001, ess=6.7)
    assert report['n_scored_published'] == 1
    assert evidence['scored_rows'][0]['ess'] == 6.7
    assert evidence['source_first_known_attested'] is False
