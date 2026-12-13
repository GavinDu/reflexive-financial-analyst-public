"""Atomic #296: never manufacture UTC availability from naive daily labels."""
import sys
from datetime import datetime

import pandas as pd
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices

from reflexive.research.hidden.walkforward import walk_forward_event_score


def score(close, news_db, factor_basis="retrospective"):
    return walk_forward_event_score(
        close, "GLD", horizon=5, step=63, n_factors=1,
        min_events=8, min_assets=3, news_db=news_db,
        factor_basis=factor_basis,
    )


class ExplosiveDB:
    def __init__(self):
        self.count = 0

    def query(self, *args, **kwargs):
        self.count += 1
        raise AssertionError("NewsDB must not be queried")


@pytest.mark.parametrize("db", [ExplosiveDB(), {}, [], False, 0])
def test_naive_calendar_news_is_denied_before_any_factor_or_db(monkeypatch, db):
    factors, frozen = [], []
    _inject(monkeypatch, legacy_tracker=factors, fold_tracker=frozen)
    close = _prices(aware=False)
    original = close.copy(deep=True)
    with pytest.raises(ValueError, match="timezone-aware news source clock"):
        score(close, db)
    assert factors == [] and frozen == []
    if isinstance(db, ExplosiveDB):
        assert db.count == 0
    pd.testing.assert_frame_equal(close, original)


def test_naive_price_only_retrospective_is_still_separate_research(monkeypatch):
    legacy = []
    _inject(monkeypatch, legacy_tracker=legacy)
    close = _prices(aware=False)
    assert score(close, None).empty
    assert legacy == [320]


def test_aware_news_cutoff_equals_actual_source_observation_not_system_now(monkeypatch):
    _inject(monkeypatch)
    seen = []
    events_mod = sys.modules["reflexive.research.hidden.events"]

    def news_spy(db, observed_prices, *, available_asof):
        assert db is sentinel
        seen.append((available_asof, observed_prices.index[-1]))
        return []

    events_mod.events_from_newsdb = news_spy
    sentinel = object()
    close = _prices()
    out = score(close, sentinel)
    assert out.empty
    assert len(seen) == 1
    available_asof, last_source_timestamp = seen[0]
    assert isinstance(available_asof, datetime) and available_asof.tzinfo is not None
    assert pd.Timestamp(available_asof) == close.index[320] == last_source_timestamp


def test_naive_frozen_news_still_uses_stronger_existing_quarantine(monkeypatch):
    _inject(monkeypatch)
    with pytest.raises(ValueError, match="timezone-aware source bars"):
        score(_prices(aware=False), object(), "train_frozen")


def test_aware_frozen_news_is_denied_by_existing_first_known_gate(monkeypatch):
    _inject(monkeypatch)
    with pytest.raises(ValueError, match="verified first-known venue receipts"):
        score(_prices(aware=True), object(), "train_frozen")
