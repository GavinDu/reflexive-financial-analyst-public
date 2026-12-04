"""#175: a Nov 7 imported story cannot contaminate a Nov 5 hidden fold."""
from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from data_loader.news import EventType, NewsDB, NewsEvent
from reflexive.research.hidden.events import events_from_newsdb


def _at(day, hour=12):
    return datetime(2026, 11, day, hour, tzinfo=UTC)


def _event(*, fetched=7, headline="First"):
    return NewsEvent(
        published_at=_at(4), fetched_at=_at(fetched),
        source="fixture-news-not-independent-publisher",
        dedup_key="rfa/175/nov4", headline=headline,
        event_type=EventType.MACRO, entities=["GLD"],
        sentiment=-.6, severity=.8, reliability=.9,
    )


def _close(*, aware=True):
    dates = pd.bdate_range("2026-11-03", periods=8, tz="UTC")
    dates = dates + pd.Timedelta(hours=20) if aware else dates.tz_localize(None)
    return pd.DataFrame({"GLD": [100.0] * len(dates)}, index=dates)


def test_late_import_after_decision_is_excluded_from_historical_fold(tmp_path):
    now = [_at(7, 14)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event(fetched=7, headline="Retrospective import"))
        assert events_from_newsdb(
            db, _close(), available_asof=_at(5, 23)) == []
        later = events_from_newsdb(
            db, _close(), available_asof=_at(8, 23))
        assert len(later) == 1
        assert later[0]["label"] == "Retrospective import"
        assert later[0]["date"] == _close().index[2]
    finally:
        db.close()


def test_later_revised_news_cannot_rewrite_prior_fold(tmp_path):
    now = [_at(4, 15)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event(fetched=4, headline="First known"))
        first = events_from_newsdb(
            db, _close(), available_asof=_at(5, 23))
        assert [e["label"] for e in first] == ["First known"]
        now[0] = _at(7, 15)
        db.upsert(_event(fetched=7, headline="Later correction"))
        assert events_from_newsdb(
            db, _close(), available_asof=_at(5, 23)) == first
        later = events_from_newsdb(
            db, _close(), available_asof=_at(8, 23))
        assert [e["label"] for e in later] == ["Later correction"]
        assert first[0]["date"] == later[0]["date"]
    finally:
        db.close()


def test_aware_and_date_only_sources_agree_on_next_nominal_ny_session(tmp_path):
    now = [_at(7, 14)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event())
        a = events_from_newsdb(db, _close(), available_asof=_at(8, 23))
        b = events_from_newsdb(db, _close(aware=False),
                               available_asof=_at(8, 23))
        assert len(a) == len(b) == 1
        assert a[0]["date"].date() == b[0]["date"].date()
    finally:
        db.close()


@pytest.mark.parametrize("invalid", [
    None, "2026-11-05T23:00:00Z", datetime(2026, 11, 5, 23),
])
def test_cutoff_must_be_explicit_aware_instant(invalid):
    class NeverQueried:
        def query(self, **kwargs):
            raise AssertionError("unvalidated cutoff reached news store")
    with pytest.raises(ValueError, match="explicit aware as-of cutoff"):
        events_from_newsdb(NeverQueried(), _close(), available_asof=invalid)


def test_adversarial_current_view_adapter_cannot_backdate_future_fetched_news():
    class LyingStore:
        def query(self, **kwargs):
            assert "available_asof" in kwargs
            return [_event(fetched=7)]
    with pytest.raises(ValueError, match="not observed by historical as-of cutoff"):
        events_from_newsdb(LyingStore(), _close(), available_asof=_at(5, 23))


def _source_stamped_panel(n=430):
    """Synthetic source receipts; NOT independent exchange/vendor witnesses."""
    import numpy as np
    from data_loader.market_calendar import ObservedClose, VenueCalendar

    dates = pd.bdate_range("2024-01-02", periods=n)
    index = (dates.tz_localize("America/New_York")
             + pd.Timedelta(hours=16)).tz_convert("UTC")
    rng = np.random.default_rng(175)
    returns = rng.normal(0, .01, size=(n, 3))
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)),
        index=index, columns=["GLD", "SPY", "TLT"],
    )
    rows = [
        {"venue": "XNYS", "date": d.date().isoformat(),
         "recorded_at": "2023-12-01T00:00:00+00:00", "status": "open",
         "timezone": "America/New_York",
         "opens_local": "09:30", "closes_local": "16:00"}
        for d in dates
    ]
    calendar = VenueCalendar({
        "schema": "rfa/venue-calendar/1", "source": "synthetic-fixture",
        "version": "fixture-175-v1", "recorded_at": "2023-12-01T00:00:00+00:00",
        "instruments": {a: "XNYS" for a in close},
        "sessions": rows,
    })
    bars = [
        ObservedClose(
            instrument=asset,
            session_date=stamp.tz_convert("America/New_York").date().isoformat(),
            observed_at=stamp.isoformat(),
            first_available_at=stamp.isoformat(),
            price=float(close.at[stamp, asset]),
            source_id="fixture-synthetic-close",
        )
        for stamp in close.index for asset in close
    ]
    return close, calendar, bars


def test_actual_anchored_walkforward_forwards_each_observed_fold_cutoff(
        monkeypatch):
    """Only a source-stamped venue bar may serve as a historical news cutoff."""
    from reflexive.research.hidden import events
    from reflexive.research.hidden.walkforward import walk_forward_event_score

    close, calendar, bars = _source_stamped_panel()
    cutoffs = []

    def inspect_historical_query(db, panel, *, available_asof):
        stamp = pd.Timestamp(available_asof)
        assert stamp.tzinfo is not None
        assert stamp == panel.index[-1]
        cutoffs.append(stamp)
        return []

    monkeypatch.setattr(events, "events_from_newsdb", inspect_historical_query)
    result = walk_forward_event_score(
        close, "GLD", horizon=5, step=63, n_factors=2,
        min_events=3, min_assets=2, news_db=object(),
        venue_calendar=calendar, observed_bars=bars,
    )
    assert isinstance(result, pd.DataFrame)
    assert len(cutoffs) >= 1
    assert cutoffs == sorted(set(cutoffs))
    assert max(cutoffs) < close.index[-1]


def test_naive_news_folds_fail_closed_but_price_only_clock_is_compatible():
    from reflexive.research.hidden.walkforward import walk_forward_event_score

    close, calendar, bars = _source_stamped_panel(315)
    naive = close.tz_localize(None)
    # Synthetic price-only research does not claim historical news PIT.
    result = walk_forward_event_score(
        naive, "GLD", n_factors=2, min_events=3,
        min_assets=2, news_db=None,
    )
    assert isinstance(result, pd.DataFrame)
    with pytest.raises(ValueError, match="timezone-aware"):
        walk_forward_event_score(
            naive, "GLD", n_factors=2, min_events=3,
            min_assets=2, news_db=object(),
            venue_calendar=calendar, observed_bars=bars,
        )
    with pytest.raises(ValueError, match="versioned venue calendar"):
        walk_forward_event_score(
            close, "GLD", n_factors=2, min_events=3,
            min_assets=2, news_db=object(), observed_bars=bars,
        )
    with pytest.raises(ValueError, match="complete source-stamped"):
        walk_forward_event_score(
            close, "GLD", n_factors=2, min_events=3,
            min_assets=2, news_db=object(), venue_calendar=calendar,
        )


def test_news_fold_receipts_must_match_observed_bar_price_availability():
    from dataclasses import replace
    from reflexive.research.hidden.walkforward import _validate_news_observation_clock

    close, calendar, bars = _source_stamped_panel(12)
    cutoffs = _validate_news_observation_clock(close, calendar, bars)
    assert cutoffs[close.index[0]] == close.index[0]
    wrong_price = [replace(bars[0], price=999.0), *bars[1:]]
    with pytest.raises(ValueError, match="price/availability"):
        _validate_news_observation_clock(close, calendar, wrong_price)
    delayed = [replace(
        bars[0],
        first_available_at=(
            pd.Timestamp(bars[0].observed_at) + pd.Timedelta(minutes=1)
        ).isoformat(),
    ), *bars[1:]]
    observed_cutoffs = _validate_news_observation_clock(
        close, calendar, delayed)
    assert observed_cutoffs[close.index[0]] == (
        close.index[0] + pd.Timedelta(minutes=1))
    stale = [replace(
        bars[0],
        first_available_at=(
            pd.Timestamp(bars[0].observed_at) + pd.Timedelta(hours=13)
        ).isoformat(),
    ), *bars[1:]]
    with pytest.raises(ValueError, match="price/availability"):
        _validate_news_observation_clock(close, calendar, stale)
    with pytest.raises(ValueError, match="duplicate source-stamped"):
        _validate_news_observation_clock(close, calendar, [bars[0], *bars[:-1]])
    wrong_instrument = [
        replace(bars[0], instrument="UNREGISTERED"), *bars[1:]
    ]
    with pytest.raises(ValueError, match="missing source-stamped"):
        _validate_news_observation_clock(close, calendar, wrong_instrument)


def test_21_day_news_analogs_must_have_separate_versioned_response_protocol():
    from reflexive.research.hidden.walkforward import walk_forward_event_score

    close, calendar, bars = _source_stamped_panel(315)
    with pytest.raises(ValueError, match="five-session event model"):
        walk_forward_event_score(
            close, "GLD", horizon=21, step=21,
            n_factors=2, min_events=3, min_assets=2,
            news_db=object(), venue_calendar=calendar,
            observed_bars=bars,
        )


def test_default_effectiveness_explicitly_marks_no_news_clock_inconclusive(
        monkeypatch, tmp_path):
    from reflexive.research.hidden import effectiveness as mod
    from data_loader import market

    close, _, _ = _source_stamped_panel(20)
    monkeypatch.setattr(
        market, "fetch_prices_sequential",
        lambda *a, **k: {"close": close},
    )
    monkeypatch.setattr(mod, "FOCUS_ASSETS", ("GLD",))
    monkeypatch.setattr(
        mod, "run_mvp", lambda **kwargs: {
            "n_events": 0, "groups": {}, "kl_report": pd.DataFrame(),
            "scenarios": {},
        },
    )
    monkeypatch.setattr(
        mod, "walk_forward_event_score",
        lambda *a, **kw: pd.DataFrame({
            "date": pd.date_range("2022-01-01", periods=8, freq="63D"),
            "ll_gain": [.01] * 8,
        }),
    )

    class NeverQueried:
        def query(self, **kwargs):
            raise AssertionError("Yahoo nominal dates must not query historical news")

    result = mod.run_effectiveness(
        out_dir=tmp_path, news_db=NeverQueried(),
    )
    assert result["historical_news_pit_status"].startswith("INCONCLUSIVE")
    assert result["walkforward"]["GLD"]["news_incremental"]["n_folds"] == 0
    assert "INCONCLUSIVE" in result["verdict"]
    assert "INCONCLUSIVE_NO_SOURCE_STAMPED_EOD_PANEL" in (
        __import__("pathlib").Path(result["report_path"]).read_text()
    )
