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

from data_loader.providers import NewsSnapshotDirectoryProvider, ProviderError
from reflexive.research.model_training import PretrainedModel
from reflexive.research.papers.errors import EvaluationRejected
from reflexive.research.papers.fates import Fate, FatePolicy
from reflexive.research.papers.intake import IdeaSpec, PaperRef
from reflexive.research.papers.pipeline import CandidateBuild, run_daily
from reflexive.research.papers.simulation import (
    KnownNews,
    SimplestRule,
    SimulatedEvaluator,
    build_world,
    fresh_sessions,
    is_equity_like,
    load_news_asof,
    news_signal_panel,
    news_universe,
    portfolio_series,
    replay_news,
    simulate_daily,
    synthetic_holdings,
)
from reflexive.research.registry import Candidate, Registry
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
                    window_start: str | None = None, *,
                    window_end: str | None = None, backfill=None) -> None:
    day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    meta = {
        "producer": "synthetic",
        "generated_at": f"{day}T{stamp[8:10]}:{stamp[10:12]}:{stamp[12:14]}Z",
        "collection_window_start": window_start or f"{day}T00:00:00Z",
        "collection_window_end": window_end or f"{day}T08:00:00Z",
        "status": "complete", "validated_event_count": len(events),
    }
    if backfill is not None:
        meta["backfill"] = backfill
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


PRICE_ONLY = SimplestRule("12-month price trend, no news",
                          "reflexive.research.sandbox_candidates.ts_momentum.weights")


@pytest.mark.parametrize(("beta", "expect_edge"), [(0.0, False), (0.05, True)])
def test_fate_rule_recovers_the_planted_answer(provider, tmp_path, beta, expect_edge):
    result, world = simulate_daily(
        provider=provider, dataset_id="market-news-daily", ideas=[_idea("n1")],
        build_candidate=_build, registry=Registry(tmp_path / f"reg{beta}"),
        asof=ASOF, mode="replay", news_beta=beta, seed=11, tickers=TICKERS,
        now="2026-12-13T00:00:00+00:00", simplest=lambda cand: PRICE_ONLY,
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


def test_fresh_sessions_need_a_recent_delivery_strictly_before():
    dates = pd.bdate_range("2026-11-02", "2026-11-13")
    deliveries = [datetime(2026, 11, d, 8, 30, tzinfo=UTC) for d in (2, 6)]
    fresh = dict(zip(dates.strftime("%m-%d"),
                     fresh_sessions(deliveries, dates, max_staleness_days=3), strict=True))
    assert not fresh["11-02"]  # delivered that morning: counts from the next session
    assert fresh["11-03"] and fresh["11-05"]  # 1 and 3 days old
    assert not fresh["11-06"]  # 4 days old; the 6 Nov delivery counts from 9 Nov
    assert fresh["11-09"]  # Friday delivery, Monday session
    assert not fresh["11-10"] and not fresh["11-13"]  # archive went quiet
    with pytest.raises(ValueError):
        fresh_sessions(deliveries, dates, max_staleness_days=0)


def _gappy_provider(root: Path) -> NewsSnapshotDirectoryProvider:
    rng = np.random.default_rng(5)
    days = [d for d in pd.bdate_range("2026-11-02", "2026-12-10")
            if not (pd.Timestamp("2026-11-28") <= d <= pd.Timestamp("2026-12-06"))]
    for day in days:
        d = day.strftime("%Y-%m-%d")
        events = [_event(d, 1, f"{d}-{j}", [TICKERS[int(rng.integers(len(TICKERS)))]],
                         float(np.round(rng.uniform(-1, 1), 2))) for j in range(3)]
        _write_snapshot(root, day.strftime("%Y%m%d") + "083000", events)
    _write_snapshot(root, "20261203083000", [])  # empty: a failed collection
    return NewsSnapshotDirectoryProvider(root)


def test_gap_and_stale_days_are_not_counted_as_evidence(tmp_path):
    prov = _gappy_provider(tmp_path / "news")
    news, _ = load_news_asof(prov, "market-news-daily",
                             datetime(2026, 12, 15, 23, 59, tzinfo=UTC))
    world = build_world(news, asof=date(2026, 12, 15), tickers=TICKERS, mode="asof",
                        news_beta=0.05, seed=4)
    assert world.news_fresh is not None and len(world.news_fresh) == len(world.close)
    assert world.provenance["last_news_delivery"].startswith("2026-12-10")
    ev = SimulatedEvaluator(world)(
        Registry(tmp_path / "reg").register(
            name="n", kind="strategy", target=NEWS_TARGET, params={"threshold": 0.02}),
        _idea("gap"))
    days = set(ev.dates)
    # Weights set at the close of 1 Dec (last delivery 27 Nov, 4 days old) and
    # later in the gap are stale, so returns from 2 Dec to 8 Dec are dropped.
    assert not days & {"2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"}
    assert "2026-12-01" in days and "2026-12-09" in days
    # After the last delivery (10 Dec) only returns earned by fresh weights count.
    assert "2026-12-11" in days and "2026-12-14" in days
    assert "2026-12-15" not in days
    assert len(ev.dates) < len(pd.bdate_range("2026-11-03", "2026-12-15"))


def test_replay_worlds_keep_every_session():
    news = [KnownNews(datetime(2026, 11, 3, 21, 0, tzinfo=UTC), _model("AAA", 0.5))]
    world = build_world(news, asof=date(2026, 12, 11), tickers=("AAA",), mode="replay",
                        start=date(2026, 1, 1))
    assert world.news_fresh is None


def test_universe_drops_currencies_indices_and_futures():
    ents = ["NVDA", "USD", "SPX", "IXIC", "BZ=F", "EURUSD=X", "^VIX", "KOSPI", "SPY",
            "Nvidia"]
    news = [KnownNews(datetime(2026, 11, 3, 21, 0, tzinfo=UTC),
                      _model("AAA", 0.1).model_copy(update={"entities": ents}))
            for _ in range(2)]
    assert news_universe(news) == ["NVDA", "SPY"]
    assert news_universe(news, allowed={"usd", "NVDA"}) == ["NVDA", "USD"]
    assert is_equity_like("BTC-USD") and not is_equity_like("TTF=F")


def _backfill_archive(root: Path, *, flag: bool) -> NewsSnapshotDirectoryProvider:
    """October history collected on 1 Dec, then live deliveries from 1 Dec."""
    rng = np.random.default_rng(9)
    for day in pd.bdate_range("2026-10-01", "2026-10-30"):
        d = day.strftime("%Y-%m-%d")
        events = [_event(d, 14, f"bf-{d}-{j}", [TICKERS[int(rng.integers(len(TICKERS)))]],
                         float(np.round(rng.uniform(-1, 1), 2))) for j in range(2)]
        for e in events:
            e["fetched_at"] = "2026-12-01T09:00:00Z"
        _write_snapshot(root, "20261201" + day.strftime("%m%d") + "00",
                        events, window_start=f"{d}T00:00:00Z",
                        window_end=f"{d}T23:59:59Z", backfill=flag)
    for day in pd.bdate_range("2026-12-01", "2026-12-10"):
        d = day.strftime("%Y-%m-%d")
        _write_snapshot(root, day.strftime("%Y%m%d") + "083000",
                        [_event(d, 1, f"live-{d}", ["AAA"], 0.3)])
    return NewsSnapshotDirectoryProvider(root)


def test_backfill_snapshots_count_from_publication(tmp_path):
    prov = _backfill_archive(tmp_path / "news", flag=True)
    asof = datetime(2026, 12, 11, 23, 59, tzinfo=UTC)
    news, snaps = load_news_asof(prov, "market-news-daily", asof)
    late = [k for k in news if k.backfill]
    assert len(late) == 2 * len(pd.bdate_range("2026-10-01", "2026-10-30"))
    assert all(k.knowledge_time == k.event.published_at for k in late)
    assert all(not k.backfill and k.knowledge_time.date() >= date(2026, 12, 1)
               for k in news if k not in late)
    assert any(s["backfill"] for s in snaps) and not all(s["backfill"] for s in snaps)

    world = build_world(news, asof=date(2026, 12, 11), start=date(2026, 9, 1),
                        tickers=TICKERS, mode="asof", seed=2)
    fresh = dict(zip(world.close.index.strftime("%Y-%m-%d"), world.news_fresh))
    assert fresh["2026-10-02"] and fresh["2026-10-30"]
    assert not fresh["2026-11-10"]  # no news, live or backfilled, before it
    assert world.provenance["backfill_events"] == len(late)
    assert world.provenance["first_live_delivery"].startswith("2026-12-01")


def test_without_the_flag_late_files_count_from_collection(tmp_path):
    prov = _backfill_archive(tmp_path / "news", flag=False)
    news, _ = load_news_asof(prov, "market-news-daily",
                             datetime(2026, 12, 11, 23, 59, tzinfo=UTC))
    assert not any(k.backfill for k in news)
    assert min(k.knowledge_time for k in news).date() == date(2026, 12, 1)
    world = build_world(news, asof=date(2026, 12, 11), start=date(2026, 9, 1),
                        tickers=TICKERS, mode="asof", seed=2)
    fresh = dict(zip(world.close.index.strftime("%Y-%m-%d"), world.news_fresh))
    assert not fresh["2026-10-02"] and not fresh["2026-10-30"]
    assert world.provenance["backfill_events"] == 0


def test_backfill_flag_must_be_a_boolean(tmp_path):
    root = tmp_path / "news"
    _write_snapshot(root, "20261201090000", [_event("2026-12-01", 1, "x", ["AAA"], 0.1)],
                    backfill="yes")
    prov = NewsSnapshotDirectoryProvider(root)
    with pytest.raises(ProviderError, match="backfill"):
        prov.list_snapshots("market-news-daily")


def test_baseline_matches_net_exposure():
    """Decision 2026-12-19: market-neutral candidates are compared with cash."""
    import pandas as pd

    from reflexive.research.papers.simulation import baseline_exposure

    idx = pd.bdate_range("2026-01-05", periods=5)
    neutral = pd.DataFrame({"A": [0.5] * 5, "B": [-0.5] * 5}, index=idx)
    long_only = pd.DataFrame({"A": [0.4] * 5, "B": [0.4] * 5}, index=idx)
    net_short = pd.DataFrame({"A": [-0.3] * 5, "B": [0.0] * 5}, index=idx)
    assert baseline_exposure(neutral) == 0.0
    assert baseline_exposure(long_only) == pytest.approx(0.8)
    assert baseline_exposure(net_short) == pytest.approx(-0.3)
    assert baseline_exposure(neutral.iloc[:0]) == 0.0


def test_world_sha256_is_computed_once_and_unchanged(monkeypatch):
    from datetime import date

    import pandas as pd

    import reflexive.research.papers.simulation as sim_mod

    idx = pd.bdate_range("2026-01-05", periods=3)
    close = pd.DataFrame({"AAA": [100.0, 101.0, 102.0]}, index=idx)
    holdings = pd.DataFrame({"AAA": [0.5, 0.5, 0.5]}, index=idx)
    news = pd.DataFrame({"score": [0.1, 0.2, 0.3]}, index=idx)
    world = sim_mod.SimulationWorld(
        close=close, holdings=holdings, news=news, asof=date(2026, 1, 7),
    )

    expected = sim_mod.json.dumps(
        {
            "close": sim_mod._frame_sha(close),
            "holdings": sim_mod._frame_sha(holdings),
            "news": sim_mod._frame_sha(news),
            "asof": date(2026, 1, 7).isoformat(),
            "coverage_start": "None",
            "provenance": {},
        },
        sort_keys=True,
        default=str,
    )
    import hashlib
    expected_digest = hashlib.sha256(expected.encode()).hexdigest()

    calls = 0
    orig = sim_mod._frame_sha

    def counted(df):
        nonlocal calls
        calls += 1
        return orig(df)

    monkeypatch.setattr(sim_mod, "_frame_sha", counted)
    digest1 = world.sha256()
    assert digest1 == expected_digest
    assert calls == 3

    digest2 = world.sha256()
    assert digest2 == digest1
    assert calls == 3


def test_evaluator_reuses_holdings_series_with_identical_bundles(provider, tmp_path):
    from datetime import UTC, datetime

    from reflexive.research.papers.simulation import SimulatedEvaluator, build_world

    news, _ = load_news_asof(provider, "market-news-daily",
                             datetime(2026, 12, 11, tzinfo=UTC))
    world = build_world(news, asof=ASOF, tickers=TICKERS, mode="replay", seed=1)

    def fn_a(holdings, threshold=0.0):
        return holdings * 0.5

    def fn_b(holdings, threshold=0.0):
        return holdings * 0.0

    resolvers = {"a": fn_a, "b": fn_b}
    idea = _idea("p-cache")
    cand_a = Candidate(id="cand-a", name="a", kind="weights", target="a", params={"threshold": 0.02})
    cand_b = Candidate(id="cand-b", name="b", kind="weights", target="b", params={"threshold": 0.02})

    ev1 = SimulatedEvaluator(world, resolver=lambda t: resolvers[t])
    bundle_a_cached = ev1(cand_a, idea)
    bundle_b_cached = ev1(cand_b, idea)

    ev2 = SimulatedEvaluator(world, resolver=lambda t: resolvers[t])
    bundle_a_fresh = ev2(cand_a, idea)
    bundle_b_fresh = ev2(cand_b, idea)

    assert bundle_a_cached == bundle_a_fresh
    assert bundle_b_cached == bundle_b_fresh


def test_the_daily_run_reports_the_skill_checks_and_acts_on_them(provider, tmp_path):
    news, _ = load_news_asof(provider, "market-news-daily", datetime(2026, 12, 11, tzinfo=UTC))
    world = build_world(news, asof=ASOF, tickers=TICKERS, mode="replay", news_beta=0.05, seed=11)

    def run(name, simplest, policy=None):
        return run_daily(
            asof=ASOF, ideas=[_idea("n1")], available_datasets=("prices", "news"),
            registry=Registry(tmp_path / name), build_candidate=_build,
            evaluate=SimulatedEvaluator(world, simplest=simplest), fate_policy=policy,
            now="2026-12-13T00:00:00+00:00")
    result = run("with", lambda cand: PRICE_ONLY)
    rec = result.recommendations[0]
    checks = result.skill_checks[rec.candidate_id]
    assert (checks.no_change.status, checks.shuffled.status, checks.simplest.status) \
        == ("passed", "passed", "passed")
    assert checks.smallest_effect.status == "measured"
    report = json.loads(Path(Registry(tmp_path / "with").get(
        rec.candidate_id).report_path).read_text())
    assert report["skill_checks"]["decides"] is True
    assert rec.metrics["skill_checks"]["panel_sha256"] == checks.panel_sha256
    assert report["skill_checks"]["panel_sha256"] == checks.panel_sha256
    assert report["model_exposure"]["status"] == "not_stated"
    # Naming no simplest input stops the approval and says what is missing.
    other = run("without", None).recommendations[0]
    assert rec.fate != Fate.DISCARD and other.fate == Fate.DISCARD
    assert other.reason_codes == ("SKILL_CHECK_NOT_RUN:simplest", *rec.reason_codes)
    assert other.evidence_sha256 == rec.evidence_sha256
    # The rule before this one reported the same gap and let it through.
    before = run("before", None, FatePolicy(version="paper-fate/2"))
    assert before.recommendations[0].fate == rec.fate
    checks = before.skill_checks[before.recommendations[0].candidate_id]
    assert checks.missing == ("simplest",) and not checks.decides
    assert checks.would_change_decision


def test_evidence_starts_after_the_training_cutoff_of_a_model_behind_the_signal(provider):
    news, _ = load_news_asof(provider, "market-news-daily", datetime(2026, 12, 11, tzinfo=UTC))
    world = build_world(news, asof=ASOF, tickers=TICKERS, mode="replay", seed=11)
    llm = PretrainedModel(name="some-llm", version="v7", used_for="news_digest",
                          training_cutoff="2025-06", dates_from="made up for this test")

    class Cand:
        id, target, params = "c", NEWS_TARGET, {"threshold": 0.02}
    ev = SimulatedEvaluator(world)(Cand, _idea("n1").model_copy(update={"models": (llm,)}))
    assert ev.holdout_start == "2025-07-01" and ev.dates[0] > "2025-07-01"
    unknown = llm.model_copy(update={"training_cutoff": None})
    with pytest.raises(EvaluationRejected) as err:
        SimulatedEvaluator(world)(Cand, _idea("n1").model_copy(update={"models": (unknown,)}))
    assert err.value.reason_codes == ("MODEL_CUTOFF_UNKNOWN",)
