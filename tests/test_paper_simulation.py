"""Simulated paper pipeline: provider news + synthetic prices and holdings.

Every snapshot here is synthetic and written to tmp_path; no real news is
read or committed.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_loader.providers import NewsSnapshotDirectoryProvider
from reflexive.research.papers.fates import Fate
from reflexive.research.papers.intake import IdeaSpec, PaperRef
from reflexive.research.papers.pipeline import CandidateBuild, run_daily
from reflexive.research.papers.simulation import (
    KnownNews,
    SimulatedEvaluator,
    build_world,
    load_news_asof,
    news_signal_panel,
    portfolio_series,
    replay_news,
    simulate_daily,
    synthetic_holdings,
)
from reflexive.research.registry import Registry
from reflexive.research.sandbox_candidates.news_sentiment import weights as news_weights

NEWS_TARGET = "reflexive.research.sandbox_candidates.news_sentiment.weights"
TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
ASOF = date(2026, 12, 11)


def _event(day: str, hour: int, slug: str, entities, sentiment: float) -> dict:
    return {
        "id": f"p-{slug}", "published_at": f"{day}T{hour:02d}:00:00Z",
        "source": "Synthetic Wire", "url": f"https://example.invalid/{slug}",
        "headline": f"Synthetic {slug}", "summary": "Synthetic.",
        "entities": list(entities), "event_type": "earnings",
        "sentiment": sentiment, "severity": 0.8, "reliability": 0.9,
        "fetched_at": f"{day}T{hour:02d}:30:00Z",
        "dedup_key": f"synthetic wire|{day}|{slug}",
    }


def _write_snapshot(root: Path, stamp: str, events: list[dict],
                    window_start: str | None = None) -> None:
    day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    meta = {
        "producer": "synthetic",
        "generated_at": f"{day}T{stamp[8:10]}:{stamp[10:12]}:{stamp[12:14]}Z",
        "collection_window_start": window_start or f"{day}T00:00:00Z",
        "collection_window_end": f"{day}T08:00:00Z",
        "status": "complete", "validated_event_count": len(events),
    }
    folder = root / "data" / stamp[:4] / stamp[4:6] / stamp[6:8]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"market_news_contract_test_{stamp}.json").write_text(
        json.dumps({"metadata": meta, "events": events}), encoding="utf-8")


@pytest.fixture
def provider(tmp_path: Path) -> NewsSnapshotDirectoryProvider:
    rng = np.random.default_rng(3)
    root = tmp_path / "news"
    for i, day in enumerate(pd.bdate_range("2026-11-02", "2026-12-10")):
        d = day.strftime("%Y-%m-%d")
        events = [
            _event(d, 1, f"{d}-{j}", [TICKERS[int(rng.integers(len(TICKERS)))]],
                   float(np.round(rng.uniform(-1, 1), 2)))
            for j in range(3)
        ]
        _write_snapshot(root, day.strftime("%Y%m%d") + "083000", events)
        if i == 0:
            # Backfill: an event published long before, first delivered here.
            _write_snapshot(root, "20261102090000",
                            [_event("2026-10-01", 1, "late", ["AAA"], 0.9)],
                            window_start="2026-10-01T00:00:00Z")
    return NewsSnapshotDirectoryProvider(root)


def _idea(pid: str) -> IdeaSpec:
    ref = PaperRef(
        source="arxiv", paper_id=pid, version="v1", title="news sentiment",
        published_at="2023-06-01T00:00:00+00:00",
        retrieved_at="2026-12-01T00:00:00+00:00", sample_end="2022-12-31",
        content_sha256=hashlib.sha256(pid.encode()).hexdigest(),
    )
    return IdeaSpec(
        paper=ref, idea_summary=f"news sentiment {pid}", method_kind="rule",
        required_datasets=("prices", "news"), asset_universe=TICKERS,
        rebalance_days=1, free_parameters=2,
    )


def _build(idea):
    return CandidateBuild(name="news sentiment", target=NEWS_TARGET,
                          params={"threshold": 0.02})


def test_news_is_known_only_when_the_provider_had_it(provider):
    cutoff = datetime(2026, 11, 2, 23, 59, tzinfo=UTC)
    news, prov = load_news_asof(provider, "market-news-daily", cutoff)
    late = [k for k in news if k.event.dedup_key.endswith("late")]
    assert late and late[0].knowledge_time == datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
    assert all(k.knowledge_time <= cutoff for k in news)
    assert {p["snapshot_id"] for p in prov} == {k.snapshot_id for k in news}
    earlier, _ = load_news_asof(provider, "market-news-daily",
                                datetime(2026, 11, 2, 8, 0, tzinfo=UTC))
    assert earlier == []


def test_signal_starts_the_session_after_the_knowledge_date():
    dates = pd.bdate_range("2026-11-02", periods=5)
    ev = KnownNews(datetime(2026, 11, 3, 21, 0, tzinfo=UTC), _model("AAA", 0.5))
    panel = news_signal_panel([ev], dates, ["AAA"])
    assert panel.loc["2026-11-03", "AAA"] == 0.0
    assert panel.loc["2026-11-04", "AAA"] > 0.0


def _model(ticker: str, sentiment: float):
    from data_loader.news import NewsEvent
    return NewsEvent.model_validate(_event("2026-11-03", 21, "x", [ticker], sentiment))


def test_holdings_are_long_only_and_reproducible():
    dates = pd.bdate_range("2024-01-01", periods=100)
    a = synthetic_holdings(dates, TICKERS, seed=5)
    b = synthetic_holdings(dates, TICKERS, seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert (a >= 0).all().all()
    assert np.allclose(a.sum(axis=1), 0.95)


def test_weights_earn_the_next_session_only():
    dates = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"AAA": [100.0, 110.0, 99.0]}, index=dates)
    w = pd.DataFrame({"AAA": [1.0, 0.0, 0.0]}, index=dates)
    gross, turnover = portfolio_series(w, close)
    assert gross.tolist() == pytest.approx([0.0, 0.10, 0.0])
    assert turnover.tolist() == pytest.approx([0.0, 1.0, 1.0])


def test_replay_keeps_event_attributes_and_marks_dates_synthetic(provider):
    news, _ = load_news_asof(provider, "market-news-daily",
                             datetime(2026, 12, 11, tzinfo=UTC))
    dates = pd.bdate_range("2020-01-01", periods=50)
    placed = replay_news(news, dates, tickers=TICKERS, seed=1)
    src = {(tuple(k.event.entities), k.event.sentiment) for k in news}
    assert placed and all((tuple(k.event.entities), k.event.sentiment) in src
                          for k in placed)
    world = build_world(news, asof=ASOF, tickers=TICKERS, mode="replay")
    assert world.provenance["news_dates_synthetic"] is True
    assert world.provenance["synthetic_prices"] is True


@pytest.mark.parametrize(("beta", "expect_edge"), [(0.0, False), (0.05, True)])
def test_fate_rule_recovers_the_planted_answer(provider, tmp_path, beta, expect_edge):
    result, world = simulate_daily(
        provider=provider, dataset_id="market-news-daily", ideas=[_idea("n1")],
        build_candidate=_build, registry=Registry(tmp_path / f"reg{beta}"),
        asof=ASOF, mode="replay", news_beta=beta, seed=11, tickers=TICKERS,
        now="2026-12-13T00:00:00+00:00",
    )
    rec = result.recommendations[0]
    assert result.live_effect is False and rec.live_effect is False
    if expect_edge:
        assert rec.fate in (Fate.INTEGRATE, Fate.KEEP_INDEPENDENT), rec.reason_codes
    else:
        assert rec.fate == Fate.DISCARD, rec.reason_codes
    report = json.loads(Path(Registry(tmp_path / f"reg{beta}").get(
        rec.candidate_id).report_path).read_text())
    assert report["evidence"]["data_panel_sha256"] == world.sha256()


def test_real_dates_give_too_short_a_holdout(provider, tmp_path):
    result, world = simulate_daily(
        provider=provider, dataset_id="market-news-daily", ideas=[_idea("n2")],
        build_candidate=_build, registry=Registry(tmp_path / "reg"), asof=ASOF,
        mode="asof", news_beta=0.05, seed=11, tickers=TICKERS,
    )
    rec = result.recommendations[0]
    assert rec.fate == Fate.DISCARD
    assert "INSUFFICIENT_HOLDOUT" in rec.reason_codes
    assert world.coverage_start == date(2026, 11, 2)


def test_peeking_candidate_is_discarded_as_lookahead(provider, tmp_path):
    news, _ = load_news_asof(provider, "market-news-daily",
                             datetime(2026, 12, 11, tzinfo=UTC))
    world = build_world(news, asof=ASOF, tickers=TICKERS, mode="replay",
                        news_beta=0.05, seed=11)

    def peeking(close, **params):
        nxt = close.pct_change(fill_method=None).shift(-1)
        return np.sign(nxt).fillna(0.0) / close.shape[1]

    evaluator = SimulatedEvaluator(world, resolver=lambda target: peeking)
    result = run_daily(
        asof=ASOF, ideas=[_idea("n3")], available_datasets=("prices", "news"),
        registry=Registry(tmp_path / "reg"), build_candidate=_build,
        evaluate=evaluator,
    )
    rec = result.recommendations[0]
    assert rec.fate == Fate.DISCARD
    assert rec.reason_codes[0] == "LOOKAHEAD_DETECTED"


def test_news_candidate_is_causal_and_dollar_neutral(provider):
    news, _ = load_news_asof(provider, "market-news-daily",
                             datetime(2026, 12, 11, tzinfo=UTC))
    world = build_world(news, asof=ASOF, tickers=TICKERS, mode="replay", seed=2)
    full = news_weights(world.close, world.news)
    cut = 400
    part = news_weights(world.close.iloc[:cut], world.news.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], part)
    assert np.allclose(full.sum(axis=1), 0.0, atol=1e-12)
