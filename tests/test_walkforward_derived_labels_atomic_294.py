"""#294: valid raw close marks can still overflow multi-session OOS labels."""

import numpy as np
import pandas as pd
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices

from reflexive.research.hidden.walkforward import (
    _forward_returns,
    walk_forward_event_score,
)


def run(prices, factor_basis):
    return walk_forward_event_score(
        prices, "GLD", horizon=5, step=63, n_factors=1,
        min_events=8, min_assets=3, factor_basis=factor_basis)


@pytest.mark.parametrize("mode", ["retrospective", "train_frozen"])
def test_finite_positive_source_cannot_send_overflowed_daily_return_to_pca(monkeypatch, mode):
    seen, legacy = [], []
    _inject(monkeypatch, fold_tracker=seen, legacy_tracker=legacy)
    source = _prices()
    source.iloc[180, 0] = 1e-320
    snapshot = source.copy(deep=True)
    with pytest.raises(ValueError, match="nonfinite observed derived returns: one-session"):
        run(source, mode)
    assert not seen and not legacy
    pd.testing.assert_frame_equal(source, snapshot)


@pytest.mark.parametrize("mode", ["retrospective", "train_frozen"])
def test_finite_one_session_changes_can_overflow_five_session_outcome(monkeypatch, mode):
    seen, legacy = [], []
    _inject(monkeypatch, fold_tracker=seen, legacy_tracker=legacy)
    source = _prices()
    start = 180
    # Each adjacent price ratio is 1e80, representable in float64;
    # the five-session forward ratio exceeds the float64 ceiling.
    source.iloc[start:start + 6, 0] = [1e-300, 1e-220, 1e-140, 1e-60, 1e20, 1e100]
    source.iloc[start + 6:, 0] = 1e100
    source.iloc[:start, 0] = 1e-300
    one_day = source["GLD"].pct_change(fill_method=None).iloc[1:]
    assert np.isfinite(one_day.to_numpy()).all()
    original = source.copy(deep=True)
    with pytest.raises(ValueError, match="nonfinite observed forward labels"):
        run(source, mode)
    assert not seen and not legacy
    pd.testing.assert_frame_equal(source, original)


def test_valid_source_preserves_structural_unknown_five_session_tail(monkeypatch):
    _inject(monkeypatch)
    source = _prices()
    labels = _forward_returns(source["GLD"], 5)
    assert labels.iloc[-5:].isna().all()
    assert np.isfinite(labels.iloc[:-5].to_numpy()).all()
    result = run(source, "train_frozen")
    assert result.empty  # no eligible events; not a zero-filled positive score


def test_failure_occurs_before_any_news_or_fold_work(monkeypatch):
    seen, legacy = [], []
    _inject(monkeypatch, fold_tracker=seen, legacy_tracker=legacy)
    source = _prices()
    source.iloc[180, 0] = 1e-320
    with pytest.raises(ValueError, match="nonfinite observed derived returns: one-session"):
        run(source, "train_frozen")
    assert seen == [] and legacy == []
