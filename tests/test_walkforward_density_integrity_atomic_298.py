"""#298: OOS log-score evidence must never use invalid kernel densities."""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import reflexive.research.hidden.walkforward as wf
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices


def _wire_scoring_path(monkeypatch):
    _inject(monkeypatch)
    events_mod = sys.modules['reflexive.research.hidden.events']
    synth_mod = sys.modules['reflexive.research.hidden.synthetic']
    dates = _prices().index
    events = [SimpleNamespace(date=dates[k], event_id=f'EV-{k:03}', complete=True)
              for k in range(110, 200)]
    events_mod.make_events = lambda *args, **kwargs: events
    events_mod.complete_response = lambda ev, *args, **kwargs: ev.complete
    def synth_spy(state, filtered, assets, **kwargs):
        assert len(filtered) == len(events)
        return {'contributors': pd.DataFrame({
            'event_id': [ev.event_id for ev in filtered],
            'weight': np.full(len(filtered), 1 / len(filtered))})}
    synth_mod.synthetic_event = synth_spy


def _score():
    return wf.walk_forward_event_score(
        _prices(), 'GLD', factor_basis='train_frozen',
        horizon=5, step=63, n_factors=1, min_events=8, min_assets=3)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -1.0, -float('inf')])
def test_invalid_density_fails_cohort_before_publishing_log_score(monkeypatch, bad):
    _wire_scoring_path(monkeypatch)
    class BadDensity:
        def __call__(self, _: float):
            return np.array([bad])
    monkeypatch.setattr(wf, 'gaussian_kde', lambda *a, **k: BadDensity())
    with pytest.raises(ValueError, match='finite nonnegative kernel densities'):
        _score()


def test_well_formed_density_scores_are_finite_and_descriptive(monkeypatch):
    _wire_scoring_path(monkeypatch)
    calls = []
    class FixedDensity:
        def __init__(self, value):
            self.value = value
        def __call__(self, x):
            return np.array([self.value])
    def kde(*args, **kwargs):
        calls.append((args, kwargs))
        return FixedDensity(.5 if len(calls) % 2 else .25)
    monkeypatch.setattr(wf, 'gaussian_kde', kde)
    out = _score()
    assert len(out) == 1
    assert np.isfinite(out[['ll_cond', 'll_uncond', 'll_gain']].to_numpy()).all()
    assert out['ll_gain'].iloc[0] == pytest.approx(round(np.log(2), 4))
    assert len(calls) == 2


def test_zero_density_is_floor_clamped_not_negative_evidence(monkeypatch):
    _wire_scoring_path(monkeypatch)
    class Zero:
        def __call__(self, x):
            return np.array([0.0])
    monkeypatch.setattr(wf, 'gaussian_kde', lambda *a, **k: Zero())
    out = _score()
    assert len(out) == 1
    assert out.ll_gain.iloc[0] == pytest.approx(0)
