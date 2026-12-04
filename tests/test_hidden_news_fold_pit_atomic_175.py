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


def _news_source_panel():
    """Nov 2026 artificial venue/price receipts; no original vendor proof."""
    from data_loader.market_calendar import ObservedClose, VenueCalendar

    dates = pd.bdate_range("2026-11-03", periods=8)
    index = (dates.tz_localize("America/New_York")
             + pd.Timedelta(hours=16)).tz_convert("UTC")
    close = pd.DataFrame({"GLD": [100.0] * len(index)}, index=index)
    cal = VenueCalendar({
        "schema": "rfa/venue-calendar/1", "source": "fixture",
        "version": "rfa/192/1", "recorded_at": "2026-11-01T00:00:00+00:00",
        "instruments": {"GLD": "XNYS"},
        "sessions": [
            {"venue": "XNYS", "date": day.date().isoformat(),
             "recorded_at": "2026-11-01T00:00:00+00:00",
             "status": "open", "timezone": "America/New_York",
             "opens_local": "09:30", "closes_local": "16:00"}
            for day in dates
        ],
    })
    bars = [
        ObservedClose(
            instrument="GLD",
            session_date=stamp.tz_convert("America/New_York").date().isoformat(),
            observed_at=stamp.isoformat(),
            first_available_at=stamp.isoformat(),
            price=100.0, source_id="fixture-close",
        )
        for stamp in index
    ]
    return close, cal, bars


def _asof_events(db, when, *, close=None, calendar=None, bars=None):
    if close is None:
        close, calendar, bars = _news_source_panel()
    historical = close.loc[:pd.Timestamp(when)]
    return events_from_newsdb(
        db, historical, available_asof=when,
        venue_calendar=calendar, observed_bars=bars,
        reference_asset="GLD",
    )


def test_late_import_after_decision_is_excluded_and_never_backdated(tmp_path):
    now = [_at(7, 14)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event(fetched=7, headline="Retrospective import"))
        assert _asof_events(db, _at(5, 23)) == []
        # Sunday Nov8 cannot pretend to have observed Monday's bar.
        # Supply only source observations available by the decision.
        assert _asof_events(db, _at(6, 23)) == []
        later = _asof_events(db, _at(10, 23))
        assert len(later) == 1
        assert later[0]["label"] == "Retrospective import"
        assert later[0]["date"].date().isoformat() == "2026-11-09"
        assert later[0]["event_clock_schema"] == "rfa/hidden-news-first-known/1"
        assert later[0]["original_publisher_receipt_attested"] is False
        assert later[0]["first_known_at"].startswith("2026-11-07")
    finally:
        db.close()


def test_later_revised_news_cannot_rewrite_prior_fold(tmp_path):
    now = [_at(4, 15)]
    db = NewsDB(tmp_path / "news.db", clock=lambda: now[0])
    try:
        db.upsert(_event(fetched=4, headline="First known"))
        first = _asof_events(db, _at(5, 23))
        assert [e["label"] for e in first] == ["First known"]
        assert first[0]["date"].date().isoformat() == "2026-11-05"
        now[0] = _at(7, 15)
        db.upsert(_event(fetched=7, headline="Later correction"))
        assert _asof_events(db, _at(5, 23)) == first
        later = _asof_events(db, _at(10, 23))
        assert [e["label"] for e in later] == ["Later correction"]
        assert later[0]["date"].date().isoformat() == "2026-11-09"
        assert later[0]["revision_recorded_at"].startswith("2026-11-07")
    finally:
        db.close()


def test_naive_clock_and_missing_receipts_fail_before_news_query():
    close, calendar, bars = _news_source_panel()
    class NeverQueried:
        def query_with_receipts(self, **kwargs):
            raise AssertionError("invalid source clock reached news DB")
    with pytest.raises(ValueError, match="aware ordered source sessions"):
        events_from_newsdb(
            NeverQueried(), close.tz_localize(None), available_asof=_at(10, 23),
            venue_calendar=calendar, observed_bars=bars,
            reference_asset="GLD",
        )
    with pytest.raises(ValueError, match="requires versioned venue"):
        events_from_newsdb(
            NeverQueried(), close, available_asof=_at(12, 23),
        )


@pytest.mark.parametrize("invalid", [
    None, "2026-11-05T23:00:00Z", datetime(2026, 11, 5, 23),
])
def test_cutoff_must_be_explicit_aware_instant(invalid):
    class NeverQueried:
        def query_with_receipts(self, **kwargs):
            raise AssertionError("unvalidated cutoff reached news store")
    with pytest.raises(ValueError, match="explicit aware as-of cutoff"):
        events_from_newsdb(NeverQueried(), _news_source_panel()[0],
                           available_asof=invalid)


def test_adversarial_revision_adapter_cannot_backdate_future_fetched_news():
    close, calendar, bars = _news_source_panel()
    class LyingStore:
        def query_with_receipts(self, **kwargs):
            assert "available_asof" in kwargs
            return [(_event(fetched=7), _at(4))]
    with pytest.raises(ValueError, match="not observed by historical as-of cutoff"):
        events_from_newsdb(
            LyingStore(), close.loc[:pd.Timestamp(_at(5, 23))],
            available_asof=_at(5, 23), venue_calendar=calendar,
            observed_bars=bars, reference_asset="GLD",
        )


def test_friday_after_close_aligns_monday_not_published_wednesday():
    close, calendar, bars = _news_source_panel()
    class FixtureReceipts:
        def query_with_receipts(self, **kwargs):
            event = _event(fetched=6, headline="Friday late update")
            # Friday 22:00 UTC first fetched/recorded after 16:00 ET.
            event = event.model_copy(update={"fetched_at": _at(6, 22)})
            return [(event, _at(6, 23))]
    results = _asof_events(
        FixtureReceipts(), _at(10, 23),
        close=close, calendar=calendar, bars=bars)
    assert len(results) == 1
    assert results[0]["date"].date().isoformat() == "2026-11-09"


def test_half_day_and_holiday_calendar_refuses_news_backdating():
    from data_loader.market_calendar import ObservedClose, VenueCalendar

    local_days = [
        ("2026-11-25", "16:00"),
        ("2026-11-27", "13:00"),
        ("2026-11-30", "16:00"),
        ("2026-12-01", "16:00"),
    ]
    index = pd.DatetimeIndex([
        pd.Timestamp(f"{day}T{clock}:00")
        .tz_localize("America/New_York").tz_convert("UTC")
        for day, clock in local_days
    ])
    close = pd.DataFrame({"GLD": [100., 101., 102., 103.]}, index=index)
    rows = [
        {"venue": "XNYS", "date": day, "status": "open",
         "recorded_at": "2026-11-01T00:00:00+00:00",
         "timezone": "America/New_York",
         "opens_local": "09:30", "closes_local": clock}
        for day, clock in local_days
    ]
    rows.append({
        "venue": "XNYS", "date": "2026-11-26", "status": "closed",
        "recorded_at": "2026-11-01T00:00:00+00:00",
    })
    cal = VenueCalendar({
        "schema": "rfa/venue-calendar/1", "source": "halfday-fixture",
        "version": "test/halfday/192",
        "recorded_at": "2026-11-01T00:00:00+00:00",
        "instruments": {"GLD": "XNYS"}, "sessions": rows,
    })
    bars = [
        ObservedClose(
            instrument="GLD",
            session_date=stamp.tz_convert("America/New_York").date().isoformat(),
            observed_at=stamp.isoformat(),
            first_available_at=stamp.isoformat(),
            price=float(close.loc[stamp, "GLD"]), source_id="half-day-fixture",
        )
        for stamp in index
    ]

    class HalfDayNews:
        def query_with_receipts(self, **kwargs):
            known = datetime(2026, 11, 27, 19, tzinfo=UTC)
            event = NewsEvent(
                published_at=known, fetched_at=known,
                source="synthetic-receipt", dedup_key="half-day-news",
                headline="After 13:00 early close", entities=["GLD"],
                event_type=EventType.MACRO, sentiment=0.2,
                severity=0.9, reliability=0.7,
            )
            return [(event, datetime(2026, 11, 27, 20, tzinfo=UTC))]

    raw = events_from_newsdb(
        HalfDayNews(), close,
        available_asof=datetime(2026, 12, 1, 23, tzinfo=UTC),
        venue_calendar=cal, observed_bars=bars, reference_asset="GLD",
    )
    assert len(raw) == 1
    assert raw[0]["date"] == index[2]
    assert raw[0]["date"] != index[1]


def test_unobserved_future_source_bar_is_not_a_mature_past_news_event():
    # A revised local receipt after the last supplied source session
    # must not fabricate a future response from nominal publication date.
    close, calendar, bars = _news_source_panel()

    class LateReceipts:
        def query_with_receipts(self, **kwargs):
            return [(_event(fetched=13, headline="Future import"), _at(13, 14))]

    raw = _asof_events(
        LateReceipts(), _at(14, 23),
        close=close, calendar=calendar, bars=bars,
    )
    assert raw == []


def test_forged_boolean_news_factor_cannot_become_credible_event_weight():
    close, calendar, bars = _news_source_panel()

    class ForgedReceipts:
        def query_with_receipts(self, **kwargs):
            honest = _event(fetched=4, headline="Forged numeric score")
            forged = honest.model_copy(update={"reliability": True})
            return [(forged, _at(4, 15))]

    with pytest.raises(ValueError, match="news factor metrics"):
        _asof_events(
            ForgedReceipts(), _at(10, 23),
            close=close, calendar=calendar, bars=bars,
        )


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

    def inspect_historical_query(
            db, panel, *, available_asof, venue_calendar,
            observed_bars, reference_asset):
        stamp = pd.Timestamp(available_asof)
        assert stamp.tzinfo is not None
        assert stamp == panel.index[-1]
        assert reference_asset == "GLD"
        assert len(observed_bars) >= len(panel) * len(panel.columns)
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
