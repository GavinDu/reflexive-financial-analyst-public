"""#302: Synthetic analog failure must not censor attempted OOS cohorts."""
from __future__ import annotations

import sys

import numpy as np
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices
from test_walkforward_density_integrity_atomic_298 import _wire_scoring_path

import reflexive.research.hidden.walkforward as wf


def _score(n=350):
    return wf.walk_forward_event_score(
        _prices(n=n), "GLD", factor_basis="train_frozen",
        horizon=5, step=63, n_factors=1, min_events=8, min_assets=3)


def test_noncomparable_analog_error_does_not_silently_drop_fold(monkeypatch):
    _wire_scoring_path(monkeypatch)
    synthetic_module = sys.modules["reflexive.research.hidden.synthetic"]
    called = []

    def invalid(*args, **kwargs):
        called.append(True)
        raise ValueError("no comparable factor states")

    synthetic_module.synthetic_event = invalid
    with pytest.raises(ValueError, match="synthetic analog unavailable; OOS cohort inconclusive"):
        _score()
    assert called == [True]


def test_late_analog_failure_invalidates_entire_multi_fold_cohort(monkeypatch):
    _wire_scoring_path(monkeypatch)
    synthetic_module = sys.modules["reflexive.research.hidden.synthetic"]
    called = []

    def conditional(*args, **kwargs):
        called.append(True)
        if len(called) > 1:
            raise ValueError("second fold has unidentified state")
        filtered = args[1]
        import pandas as pd
        return {"contributors": pd.DataFrame({
            "event_id": [event.event_id for event in filtered],
            "weight": np.full(len(filtered), 1 / len(filtered)),
        })}

    class Density:
        def __call__(self, x):
            return np.array([0.25])

    synthetic_module.synthetic_event = conditional
    monkeypatch.setattr(wf, "gaussian_kde", lambda *a, **k: Density())
    with pytest.raises(ValueError, match="synthetic analog unavailable; OOS cohort inconclusive"):
        _score(n=410)
    assert len(called) == 2


def test_unexpected_analog_programmer_error_propagates(monkeypatch):
    _wire_scoring_path(monkeypatch)
    synthetic_module = sys.modules["reflexive.research.hidden.synthetic"]

    def bug(*args, **kwargs):
        raise RuntimeError("unexpected synthetic integration failure")

    synthetic_module.synthetic_event = bug
    with pytest.raises(RuntimeError, match="unexpected synthetic integration failure"):
        _score()


def test_no_mature_events_is_still_typed_empty_descriptive_research(monkeypatch):
    _inject(monkeypatch)
    result = _score()
    assert result.empty
    assert list(result.columns) == ["date", "ll_cond", "ll_uncond", "ll_gain", "n_events", "ess"]
    assert result.date.dtype.tz is not None
