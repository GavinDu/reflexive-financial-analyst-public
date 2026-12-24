"""Time a 12-seed sweep of the paper simulation (step 0 of the Rust core port).

Measurement only: wraps ``reflexive.research.papers.simulation`` without
editing it. For seeds 0..11 it builds a world with ``build_world`` and
evaluates candidates with ``SimulatedEvaluator``.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import io
import platform
import pstats
import statistics
import sys
import time
from datetime import UTC, date, datetime, timedelta

import pandas as pd

from data_loader.news import NewsEvent
from reflexive.research.papers import simulation as sim
from reflexive.research.papers.intake import IdeaSpec, PaperRef
from reflexive.research.papers.simulation import (
    KnownNews,
    SimulatedEvaluator,
    build_world,
)
from reflexive.research.registry import Candidate
from reflexive.research.sandbox_candidates.news_sentiment import weights as news_weights

NEWS_TARGET = "reflexive.research.sandbox_candidates.news_sentiment.weights"
TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
ASOF = date(2026, 12, 11)
SEEDS = range(12)


def _event(day, hour, slug, entities, sentiment):
    return {
        "id": f"p-{slug}",
        "published_at": f"{day}T{hour:02d}:00:00Z",
        "source": "Synthetic Wire",
        "url": f"https://example.invalid/{slug}",
        "headline": f"Synthetic {slug}",
        "summary": "Synthetic.",
        "entities": list(entities),
        "event_type": "earnings",
        "sentiment": sentiment,
        "severity": 0.8,
        "reliability": 0.9,
        "fetched_at": f"{day}T{hour:02d}:30:00Z",
        "dedup_key": f"synthetic wire|{day}|{slug}",
    }


def _tickers(n: int) -> tuple[str, ...]:
    if n <= len(TICKERS):
        return TICKERS[:n]
    extra = tuple(f"T{i:04d}" for i in range(n - len(TICKERS)))
    return TICKERS + extra


def _news(tickers, *, spread: bool = False):
    if not spread:
        return [
            KnownNews(
                datetime(2026, 11, 3, 21, 0, tzinfo=UTC),
                NewsEvent.model_validate(_event("2026-11-03", 21, f"x-{t}", [t], 0.5)),
            )
            for t in tickers
        ]
    out = []
    start = date(2026, 6, 1)
    for month_offset in range(6):
        day = start + timedelta(days=30 * month_offset)
        for j, t in enumerate(tickers):
            sentiment = 0.5 if (j + month_offset) % 2 == 0 else -0.5
            slug = f"x-{t}-{day.isoformat()}"
            out.append(
                KnownNews(
                    datetime(day.year, day.month, day.day, 21, 0, tzinfo=UTC),
                    NewsEvent.model_validate(_event(day.isoformat(), 21, slug, [t], sentiment)),
                )
            )
    return out


def _idea(tickers):
    ref = PaperRef(
        source="arxiv", paper_id="profile", version="v1", title="news sentiment",
        published_at="2023-06-01T00:00:00+00:00",
        retrieved_at="2026-12-01T00:00:00+00:00", sample_end="2022-12-31",
        content_sha256=hashlib.sha256(b"profile").hexdigest(),
    )
    return IdeaSpec(
        paper=ref, idea_summary="news sentiment profile", method_kind="rule",
        required_datasets=("prices", "news"), asset_universe=tuple(tickers),
        rebalance_days=1, free_parameters=2,
    )


def _candidates(n: int):
    return [
        Candidate(
            id=f"profile-{i}", name="news sentiment", kind="strategy",
            target=NEWS_TARGET, params={"threshold": 0.01 + 0.01 * i},
        )
        for i in range(n)
    ]


class _Timers:
    def __init__(self):
        self.weights = 0.0
        self.check_causal = 0.0
        self.portfolio_series = 0.0


def _run_seed(seed, news, tickers, candidates):
    timers = _Timers()

    def timed_weights(close, news, **kwargs):
        start = time.perf_counter()
        try:
            return news_weights(close, news, **kwargs)
        finally:
            timers.weights += time.perf_counter() - start

    def resolver(target):
        assert target == NEWS_TARGET, target
        return timed_weights

    orig_portfolio_series = sim.portfolio_series

    def timed_portfolio_series(*args, **kwargs):
        start = time.perf_counter()
        try:
            return orig_portfolio_series(*args, **kwargs)
        finally:
            timers.portfolio_series += time.perf_counter() - start

    start = time.perf_counter()
    world = build_world(news, asof=ASOF, tickers=tickers, mode="replay", seed=seed)
    build_s = time.perf_counter() - start
    evaluator = SimulatedEvaluator(world, resolver=resolver)
    orig_check = evaluator._check_causal

    def timed_check(*args, **kwargs):
        start = time.perf_counter()
        try:
            return orig_check(*args, **kwargs)
        finally:
            timers.check_causal += time.perf_counter() - start

    evaluator._check_causal = timed_check
    sim.portfolio_series = timed_portfolio_series
    try:
        start = time.perf_counter()
        idea = _idea(tickers)
        for cand in candidates:
            evaluator(cand, idea)
        eval_s = time.perf_counter() - start
    finally:
        sim.portfolio_series = orig_portfolio_series
    return {"build_world": build_s, "weights": timers.weights, "check_causal": timers.check_causal, "portfolio_series": timers.portfolio_series, "evaluation": eval_s}


def _run_sweep(n_tickers: int, n_candidates: int):
    tickers = _tickers(n_tickers)
    spread = not (n_tickers == 6 and n_candidates == 1)
    news = _news(tickers, spread=spread)
    candidates = _candidates(n_candidates)
    per_seed = [_run_seed(seed, news, tickers, candidates) for seed in SEEDS]
    return per_seed


def _report(per_seed, n_tickers, n_candidates):
    keys = ["build_world", "weights", "check_causal", "portfolio_series", "evaluation"]
    totals = {k: sum(r[k] for r in per_seed) for k in keys}
    medians = {k: statistics.median(r[k] for r in per_seed) for k in keys}
    print(f"Paper simulation sweep: {len(per_seed)} seeds (0-11), {n_candidates} candidate(s) each, {n_tickers} tickers")
    print(f"Machine: {platform.machine()} {platform.system()} {platform.release()}")
    print(f"Python: {sys.version.split()[0]} ({platform.python_implementation()})")
    print(f"pandas: {pd.__version__}")
    print()
    print(f"{'stage':<18}{'total (s)':>12}{'median / seed (ms)':>20}")
    for key in keys:
        print(f"{key:<18}{totals[key]:>12.3f}{medians[key] * 1000:>20.1f}")
    print()
    print(f"Total sweep: {totals['evaluation'] + totals['build_world']:.3f} s")
    print("Note: weights time is included in _check_causal (it recomputes weights on truncated panels) and in the whole evaluation; portfolio_series is called 3x per evaluation.")
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description="Time a paper simulation sweep.")
    parser.add_argument("--tickers", type=int, default=6)
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--profile", action="store_true", help="Also run once under cProfile (separate from timed run).")
    args = parser.parse_args(argv)
    if args.tickers < 1:
        parser.error("--tickers must be >= 1")
    if args.candidates < 1:
        parser.error("--candidates must be >= 1")
    per_seed = _run_sweep(args.tickers, args.candidates)
    _report(per_seed, args.tickers, args.candidates)
    if args.profile:
        print()
        print("cProfile: 15 functions with the most own time (tottime)")
        pr = cProfile.Profile()
        pr.enable()
        try:
            _run_sweep(args.tickers, args.candidates)
        finally:
            pr.disable()
        stream = io.StringIO()
        stats = pstats.Stats(pr, stream=stream).sort_stats("tottime")
        stats.print_stats(15)
        print(stream.getvalue().rstrip())


if __name__ == "__main__":
    main()
