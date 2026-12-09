"""#292: frozen historical scoring cannot ingest retroactive publication-day news."""
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from test_frozen_walkforward_routing_atomic_290 import _inject, _prices

from reflexive.research.hidden.walkforward import walk_forward_event_score


class UnverifiedNewsDB:
    def __init__(self):
        self.queries = 0
    def query(self, *args, **kwargs):
        self.queries += 1
        raise AssertionError("unverified news must not be accessed")


def run(data, db, basis):
    return walk_forward_event_score(
        data, "GLD", horizon=5, step=63, n_factors=1,
        min_events=8, min_assets=3, news_db=db, factor_basis=basis)


def test_frozen_denies_unverified_news_without_touching_database(monkeypatch):
    seen = []
    legacy = []
    _inject(monkeypatch, fold_tracker=seen, legacy_tracker=legacy)
    source = _prices()
    original = source.copy(deep=True)
    db = UnverifiedNewsDB()
    with pytest.raises(ValueError, match="verified first-known venue receipts"):
        run(source, db, "train_frozen")
    assert db.queries == 0
    assert seen == [] and legacy == []
    pd.testing.assert_frame_equal(source, original)


def test_frozen_denies_even_empty_or_coercive_news_source(monkeypatch):
    _inject(monkeypatch)
    for db in ({}, [], False, 0, object()):
        with pytest.raises(ValueError, match="verified first-known venue receipts"):
            run(_prices(), db, "train_frozen")


def test_frozen_price_only_remains_available(monkeypatch):
    tracks = []
    _inject(monkeypatch, fold_tracker=tracks)
    result = run(_prices(), None, "train_frozen")
    assert len(tracks) == 1
    assert result.empty


def test_retrospective_news_remains_separate_research_compatibility(monkeypatch):
    legacy = []
    _inject(monkeypatch, legacy_tracker=legacy)
    db = UnverifiedNewsDB()
    result = run(_prices(), db, "retrospective")
    # Event loader is explicitly stubbed by the existing focused fixture;
    # passing this test does NOT authenticate NewsDB or its provider clock.
    assert legacy == [320]
    assert result.empty
    assert db.queries == 0


def test_actual_scorer_accepts_five_inclusive_rows_and_rejects_four(monkeypatch):
    # Test the real scorer's event-row filter. Event-session return is row 1;
    # the five-row maturity window is [position, position + 5).
    _inject(monkeypatch)
    dates = _prices().index
    captured = []
    events_module = sys.modules["reflexive.research.hidden.events"]
    synthetic_module = sys.modules["reflexive.research.hidden.synthetic"]
    eligible = SimpleNamespace(date=dates[316], event_id="complete-five", complete=True)
    immature = SimpleNamespace(date=dates[317], event_id="only-four", complete=True)
    missing = SimpleNamespace(date=dates[315], event_id="missing-response", complete=False)
    events_module.make_events = lambda *args: [eligible, immature, missing]
    events_module.complete_response = lambda event, *args, **kwargs: event.complete

    def synthetic_spy(state, event_library, assets, **kwargs):
        captured.append([event.event_id for event in event_library])
        # Supply one valid contributor so downstream density has insufficient
        # historical support and exits normally; do not manufacture an error
        # to control flow, since a modeled analog failure is now inconclusive.
        return {"contributors": pd.DataFrame({
            "event_id": [event.event_id for event in event_library],
            "weight": [1.0],
        })}

    synthetic_module.synthetic_event = synthetic_spy
    out = walk_forward_event_score(
        _prices(), "GLD", horizon=5, step=63, n_factors=1,
        min_events=1, min_assets=3, factor_basis="train_frozen", news_db=None)
    assert captured == [["complete-five"]]
    assert out.empty
