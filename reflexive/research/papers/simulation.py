"""Simulated evidence for paper candidates: news data plus synthetic holdings.

This is a test bench, not a market. Prices and the main-flow holdings are
generated from a seed. News comes from a provider through the data contract
(``data_loader.providers``), for example the ``daily-news-data-1`` snapshots,
read point in time. Nothing here touches the live flow, and no real data is
written into the repository.

What it is for: running the daily paper pipeline end to end, and checking that
the fate rule recovers a known answer. ``news_beta`` plants an effect of known
size in the synthetic returns (``news_beta=0`` is the null world, where every
candidate should be discarded).

Two ways to place the news on the calendar:

- ``mode="asof"``: each event at its real knowledge time. The real archive is
  short, so a post-publication holdout built on it will usually be too short
  for the fate rule, and the honest outcome is INSUFFICIENT_HOLDOUT.
- ``mode="replay"``: the real events' attributes (tickers, sentiment,
  severity, reliability) are resampled onto the synthetic calendar, so the
  pipeline sees years of news-shaped input. The world's provenance records
  that the dates are synthetic.

Point-in-time rules:

- An event's knowledge time is the later of its publication time and the
  generation time of the snapshot that delivered it, so an event collected
  late is not used before the provider actually had it.
- Backfill: a snapshot whose metadata says ``"backfill": true`` was collected
  after the fact for a past window. Its events count from their publication
  time instead, so a backfilled archive can fill the calendar. That assumes
  the producer scored each story from its own text, without knowing what
  happened next; the world's provenance counts backfilled events and records
  the first live delivery, so evidence that leans on backfill is visible.
  Where a model did the scoring that can't be assumed: such a story is marked
  (``KnownNews.after_the_fact``), and with real prices the evidence says how many
  there are. ``load_news_asof(..., leave_out_after_the_fact=True)`` drops them.
- A story that several sources delivered counts once: the copy known on the
  earliest day, and of that day's copies one that is not marked, if there is one.
- An event is first usable at the close of the first session strictly after
  its knowledge date. Weights set at a close earn the next session's return.
- Candidate weights are computed on the full panel and then recomputed on
  truncated panels; any change at a checkpoint means the candidate used data
  from after that date, and the candidate is discarded as LOOKAHEAD_DETECTED.

Coverage (``mode="asof"``): a session only counts as evidence when the news
behind its weights is fresh, meaning the provider delivered at least one
event within ``max_staleness_days`` calendar days before that session. Gap
days, empty snapshots (a failed collection, not a quiet day) and every day
after the archive's last delivery are left out, so a stale or gappy archive
cannot pad the holdout with days on which the candidate saw no new news.

Universe: ``news_universe`` keeps ticker-like names that the simulation can
hold like a stock or ETF. Currency codes, index symbols, futures (``=F``),
FX pairs (``=X``) and ``^`` symbols are dropped; pass ``allowed=`` (for
example a security master) to choose the universe explicitly.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import re
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
import pandas as pd

from data_loader.news import NewsEvent
from data_loader.providers.contract import (
    SELECTION_RULE,
    DataProvider,
    SelectionRule,
    select_snapshots_asof,
)
from data_loader.providers.schema import NewsScorer, ScoringMethod
from data_loader.providers.stories import earlier_copies
from rfa_core import native as _native

from ..model_training import NewsScoring
from ..registry import Candidate
from ..skill_contracts import SimplestInput, SkillPanel
from ..stand_ins import baseline_exposure, equal_weight, synthetic_holdings
from .errors import EvaluationRejected
from .fates import EvidenceBundle, FatePolicy
from .intake import IdeaSpec
from .pipeline import CandidateBuild, DailyRunResult, run_daily
from .sandbox import SANDBOX_PACKAGE, check_target

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.=\-^]{0,9}$")

# Ticker-shaped names that are not stocks or ETFs: currency codes and index
# symbols. News often tags them as entities ("USD", "SPX"), but the
# simulation holds every name like a cash instrument, so they don't belong
# in its universe.
CURRENCY_CODES = frozenset({
    "USD", "EUR", "JPY", "GBP", "CHF", "CNY", "CNH", "AUD", "NZD", "CAD",
    "HKD", "KRW", "INR", "SEK", "NOK", "DKK", "SGD", "TWD", "MXN", "BRL",
    "ZAR", "TRY",
})
INDEX_SYMBOLS = frozenset({
    "SPX", "INX", "IXIC", "COMP", "NDX", "DJI", "DJIA", "RUT", "VIX", "NYA",
    "KOSPI", "N225", "NIKKEI", "HSI", "TAIEX", "TWII", "FTSE", "UKX", "DAX",
    "GDAXI", "CAC", "FCHI", "STOXX", "SX5E", "SSEC", "CSI300",
})
NON_EQUITY_SYMBOLS = CURRENCY_CODES | INDEX_SYMBOLS


def is_equity_like(symbol: str) -> bool:
    """True for ticker-shaped names the simulation can hold like a stock or ETF."""
    s = symbol.strip().upper()
    if not TICKER_RE.match(s) or s in NON_EQUITY_SYMBOLS:
        return False
    return not (s.startswith("^") or s.endswith(("=F", "=X")))


@dataclass(frozen=True)
class KnownNews:
    """A news event with the time the provider first had it."""

    knowledge_time: datetime
    event: NewsEvent
    snapshot_id: str = ""
    backfill: bool = False
    scorer: NewsScorer | None = None  # None = nobody said
    # A model scored it later than ``knowledge_time``.
    after_the_fact: bool = False

    @property
    def score(self) -> float:
        e = self.event
        return float(e.sentiment) * float(e.severity) * float(e.reliability)


def load_news_asof(
    provider: DataProvider, dataset_id: str, asof: datetime, *,
    leave_out_after_the_fact: bool = False, rule: SelectionRule = SELECTION_RULE,
) -> tuple[list[KnownNews], list[dict]]:
    """Events a decision at ``asof`` could have used, with snapshot provenance.

    ``snapshot-selection/1`` gives the news as it was read before 2026-12-24: one
    source per window, and repeated stories counted each time.
    """
    if asof.tzinfo is None:
        raise ValueError("asof must be timezone-aware")
    manifests = select_snapshots_asof(
        provider.list_snapshots(dataset_id, until=asof), asof, rule=rule
    )
    out: list[KnownNews] = []
    prov: list[dict] = []
    for m in manifests:
        snap = provider.read_snapshot(dataset_id, m.snapshot_id)
        entry = {"snapshot_id": m.snapshot_id,
                 "generated_at": m.generated_at.isoformat(),
                 "content_sha256": m.content_sha256,
                 "backfill": m.backfill}
        if m.producer is not None:
            entry["producer"] = m.producer
        if m.scorer is not None:
            entry["scorer"] = m.scorer.model_dump(mode="json")
        prov.append(entry)
        for ev in snap.records:
            if not isinstance(ev, NewsEvent):
                continue
            # A backfill snapshot is a late collection of a past window: its
            # events count from publication, everything else from delivery.
            kt = ev.published_at if m.backfill else max(ev.published_at, m.generated_at)
            marked = m.scored_after_the_fact(published_at=ev.published_at, counts_from=kt)
            if kt <= asof and not (marked and leave_out_after_the_fact):
                out.append(KnownNews(kt, ev, m.snapshot_id, m.backfill, m.scorer, marked))
    if rule != "snapshot-selection/1":
        # First copy first. A day is what the signal can tell apart.
        out.sort(key=lambda k: (k.knowledge_time.date(), k.after_the_fact,
                                k.knowledge_time, k.event.dedup_key, k.snapshot_id))
        copies = earlier_copies([k.event for k in out])
        out = [k for k, copy_of in zip(out, copies, strict=True) if copy_of is None]
    out.sort(key=lambda k: (k.knowledge_time, k.event.dedup_key))
    return out, prov


def news_scoring(news: Iterable[KnownNews], tickers: Collection[str]) -> NewsScoring:
    """Who scored the stories that name one of ``tickers``: the ones a signal reads."""
    named = [k for k in news if any(e in tickers for e in k.event.entities)]
    return NewsScoring(
        stories=len(named),
        by_model=sum(1 for k in named
                     if k.scorer is not None and k.scorer.method is ScoringMethod.MODEL),
        after_the_fact=sum(1 for k in named if k.after_the_fact),
        not_stated=sum(1 for k in named if k.scorer is None),
    )


def news_universe(news: Iterable[KnownNews], *, min_mentions: int = 2,
                  max_size: int = 12,
                  allowed: Collection[str] | None = None) -> list[str]:
    """Holdable entities mentioned at least ``min_mentions`` times.

    With ``allowed`` only those symbols qualify; otherwise a name qualifies
    when ``is_equity_like`` says so.
    """
    if allowed is not None:
        allow = {a.strip().upper() for a in allowed}

        def keep(sym: str) -> bool:
            return sym in allow
    else:
        keep = is_equity_like
    counts: dict[str, int] = {}
    for k in news:
        for ent in set(k.event.entities):
            if TICKER_RE.match(ent) and keep(ent):
                counts[ent] = counts.get(ent, 0) + 1
    ranked = sorted((t for t, c in counts.items() if c >= min_mentions),
                    key=lambda t: (-counts[t], t))
    return ranked[:max_size]


def replay_news(
    news: Sequence[KnownNews], dates: pd.DatetimeIndex, *, tickers: Sequence[str],
    events_per_day: float = 1.0, seed: int = 0,
) -> list[KnownNews]:
    """Resample real event attributes onto a synthetic calendar.

    Only events that mention a ticker in ``tickers`` are used. Each synthetic
    event keeps its source event's entities, sentiment, severity and
    reliability, and is known at 21:00 UTC on its synthetic session.
    """
    pool = [k for k in news if any(e in tickers for e in k.event.entities)]
    if not pool:
        return []
    rng = np.random.default_rng(seed)
    out: list[KnownNews] = []
    for d in dates:
        for _ in range(int(rng.poisson(events_per_day))):
            src = pool[int(rng.integers(len(pool)))]
            kt = datetime.combine(d.date(), time(21, 0), tzinfo=UTC)
            ev = src.event.model_copy(update={
                "published_at": kt, "fetched_at": kt,
                "dedup_key": f"replay|{d.date()}|{len(out)}",
            })
            out.append(KnownNews(kt, ev, "replay:" + src.snapshot_id))
    return out


def fresh_sessions(
    deliveries: Iterable[datetime], dates: pd.DatetimeIndex, *,
    max_staleness_days: int = 3,
) -> np.ndarray:
    """Whether the news known at each session's close is fresh.

    A session is fresh when some delivery (an event's knowledge time) falls
    on a calendar day strictly before the session and at most
    ``max_staleness_days`` days before it. Strictly before, because an event
    first counts at the session after its knowledge date (see
    ``news_signal_panel``).
    """
    if max_staleness_days < 1:
        raise ValueError("max_staleness_days must be at least 1")
    days = np.array(sorted({d.astimezone(UTC).date() for d in deliveries}),
                    dtype="datetime64[D]")
    sessions = dates.normalize().values.astype("datetime64[D]")
    if not len(days):
        return np.zeros(len(sessions), dtype=bool)
    # Latest delivery day strictly before each session.
    pos = np.searchsorted(days, sessions, side="left") - 1
    ok = pos >= 0
    last = days[np.clip(pos, 0, None)]
    age = (sessions - last).astype(int)
    return ok & (age <= max_staleness_days)


def news_signal_panel(
    news: Iterable[KnownNews], dates: pd.DatetimeIndex, tickers: Sequence[str],
    *, half_life_days: float = 3.0,
) -> pd.DataFrame:
    """Decayed news score per ticker, as known at each session's close.

    An event counts from the first session strictly after its knowledge date.
    """
    column = {t: j for j, t in enumerate(tickers)}
    days: list[date] = []
    cols: list[int] = []
    scores: list[float] = []
    for k in news:
        named = [column[e] for e in set(k.event.entities) if e in column]
        if named:
            days += [k.knowledge_time.astimezone(UTC).date()] * len(named)
            cols += named
            scores += [k.score] * len(named)
    values = np.zeros((len(dates), len(tickers)))
    if days:
        rows = dates.normalize().searchsorted(pd.DatetimeIndex(days), side="right")
        known = rows < len(dates)
        np.add.at(values, (rows[known], np.array(cols)[known]), np.array(scores)[known])
    raw = pd.DataFrame(values, index=dates, columns=list(tickers))
    alpha = 1.0 - 0.5 ** (1.0 / half_life_days)
    return raw.ewm(alpha=alpha, adjust=False).mean()


def synthetic_prices(
    dates: pd.DatetimeIndex, tickers: Sequence[str], *, seed: int = 0,
    news_panel: pd.DataFrame | None = None, news_beta: float = 0.0,
    market_vol: float = 0.010, idio_vol: float = 0.015, drift: float = 0.0002,
) -> pd.DataFrame:
    """One-factor synthetic closes; the next session's return carries
    ``news_beta * news_panel`` (the planted effect, zero in the null world)."""
    rng = np.random.default_rng(seed)
    n, m = len(dates), len(tickers)
    rets = (drift + rng.normal(0, market_vol, (n, 1))
            + rng.normal(0, idio_vol, (n, m)))
    if news_panel is not None and news_beta:
        lagged = news_panel.reindex(index=dates, columns=list(tickers)).shift(1)
        rets = rets + news_beta * lagged.fillna(0.0).to_numpy()
    rets = np.clip(rets, -0.5, 0.5)
    close = 100.0 * np.cumprod(1.0 + rets, axis=0)
    return pd.DataFrame(close, index=dates, columns=list(tickers))


def _python_portfolio_series(weights: pd.DataFrame, close: pd.DataFrame
                             ) -> tuple[pd.Series, pd.Series]:
    """Gross return and turnover; weights at a close earn the next session.

    The order of each sum is written out, since the last digit of the results goes
    into the evidence fingerprint. pandas picks an order by its version and by how the
    frame lies in memory. This is the order behind the fingerprints on file.
    """
    w = weights.reindex(index=close.index, columns=close.columns).fillna(0.0)
    w, price = (np.array(f.to_numpy(dtype=float), order="C") for f in (w, close))
    held, moves = np.zeros_like(w), np.zeros_like(w)
    held[1:] = w[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        moves[1:] = price[1:] / price[:-1] - 1.0
        moves[np.isnan(moves)] = 0.0
        earned = held * moves
    earned[np.isnan(earned)] = 0.0
    gross = np.zeros(len(w))
    for column in earned.T:  # one instrument after the other
        gross += column
    traded = np.zeros_like(held)
    traded[1:] = np.abs(held[1:] - held[:-1])
    turnover = traded.sum(axis=1)  # NumPy's own pairwise order within a day
    return pd.Series(gross, index=close.index), pd.Series(turnover, index=close.index)


def portfolio_series(weights: pd.DataFrame, close: pd.DataFrame
                     ) -> tuple[pd.Series, pd.Series]:
    """Gross return and turnover; weights at a close earn the next session."""
    w = weights.reindex(index=close.index, columns=close.columns).fillna(0.0)
    if _native is not None:
        gross, turnover = _native.portfolio_series(
            np.ascontiguousarray(w.to_numpy(dtype=float), dtype=np.float64),
            np.ascontiguousarray(close.to_numpy(dtype=float), dtype=np.float64),
        )
        return (
            pd.Series(np.asarray(gross, dtype=float), index=close.index),
            pd.Series(np.asarray(turnover, dtype=float), index=close.index),
        )
    return _python_portfolio_series(weights, close)


def _python_holding_value(gross: pd.Series, turnover: pd.Series, cost_bps: float) -> pd.Series:
    """Total holding value after each session, start 1.0.

    Every reallocation is compounded into the value: the value on a session is
    the product of all prior net returns, each net of the cost of the trade
    that produced it.
    """
    net = gross - (cost_bps / 1e4) * turnover
    return (1.0 + net).cumprod()


def holding_value(gross: pd.Series, turnover: pd.Series, cost_bps: float) -> pd.Series:
    """Total holding value after each session, start 1.0.

    Every reallocation is compounded into the value: the value on a session is
    the product of all prior net returns, each net of the cost of the trade
    that produced it.
    """
    if _native is not None:
        net = _native.net_returns(
            np.ascontiguousarray(np.asarray(gross, dtype=float), dtype=np.float64),
            np.ascontiguousarray(np.asarray(turnover, dtype=float), dtype=np.float64),
            float(cost_bps),
        )
        value = _native.value_path(
            np.ascontiguousarray(np.asarray(net, dtype=float), dtype=np.float64)
        )
        return pd.Series(np.asarray(value, dtype=float), index=gross.index)
    return _python_holding_value(gross, turnover, cost_bps)


def reallocation_log(value: pd.Series, turnover: pd.Series) -> pd.DataFrame:
    """Holding value right after each session that reallocated."""
    mask = turnover > 1e-12
    return pd.DataFrame({"value": value[mask], "turnover": turnover[mask]})


def _frame_sha(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in df.columns]).encode())
    h.update(df.index.strftime("%Y-%m-%d").str.cat(sep=",").encode())
    h.update(np.ascontiguousarray(df.to_numpy(dtype=float).round(12)).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class SimulationWorld:
    """Everything an evaluator may read, with its provenance."""

    close: pd.DataFrame
    holdings: pd.DataFrame
    news: pd.DataFrame
    asof: date
    provenance: dict = field(default_factory=dict)
    coverage_start: date | None = None  # first date the news actually covers
    # Per session in ``close``: is the news behind that close's weights fresh?
    # None means every session from ``coverage_start`` counts.
    news_fresh: tuple[bool, ...] | None = None
    # Who scored the stories behind ``news``. None = not worked out.
    news_scoring: NewsScoring | None = None
    _sha256_cache: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.news_fresh is not None and len(self.news_fresh) != len(self.close):
            raise ValueError("news_fresh must have one flag per session")

    def sha256(self) -> str:
        if self._sha256_cache is not None:
            return self._sha256_cache
        payload = {
            "close": _frame_sha(self.close), "holdings": _frame_sha(self.holdings),
            "news": _frame_sha(self.news), "asof": self.asof.isoformat(),
            "coverage_start": str(self.coverage_start),
            "provenance": self.provenance,
        }
        if self.news_fresh is not None:
            payload["news_fresh"] = "".join("1" if f else "0" for f in self.news_fresh)
        if self.news_scoring is not None:
            payload["news_scoring"] = self.news_scoring.model_dump(mode="json")
        body = json.dumps(payload, sort_keys=True, default=str)
        digest = hashlib.sha256(body.encode()).hexdigest()
        object.__setattr__(self, "_sha256_cache", digest)
        return digest


def build_world(
    news: Sequence[KnownNews], *, asof: date, start: date = date(2018, 1, 1),
    tickers: Sequence[str] | None = None, mode: str = "replay",
    news_beta: float = 0.0, seed: int = 0, events_per_day: float = 1.0,
    half_life_days: float = 3.0, snapshot_provenance: Sequence[dict] = (),
    max_staleness_days: int = 3,
    real_close: pd.DataFrame | None = None,
    real_provenance: dict | None = None,
) -> SimulationWorld:
    """Synthetic prices and holdings around point-in-time news.

    With ``real_close`` (a panel of real closes, one column per ticker), the
    prices are real and only as-of news is allowed; holdings stay synthetic.
    """
    if mode not in ("asof", "replay"):
        raise ValueError("mode must be 'asof' or 'replay'")
    cutoff = datetime.combine(asof, time(23, 59, 59), tzinfo=UTC)
    news = [k for k in news if k.knowledge_time <= cutoff]
    tickers = list(tickers or news_universe(news))
    if not tickers:
        raise ValueError("no tickers: pass tickers= or provide news that names some")
    real = real_close is not None
    if real:
        if mode != "asof":
            raise ValueError("real prices need as-of news: replay dates are synthetic")
        if news_beta:
            raise ValueError("news_beta plants a synthetic effect; not allowed with real prices")
        missing = [t for t in tickers if t not in real_close.columns]
        if missing:
            raise ValueError(f"no real price for: {missing}")
        window = real_close.index[(real_close.index >= pd.Timestamp(start))
                                  & (real_close.index <= pd.Timestamp(asof))]
        real_panel = real_close.loc[window, tickers].dropna(how="any")
        dates = pd.DatetimeIndex(real_panel.index)
    else:
        dates = pd.bdate_range(start, asof)
    placed = (replay_news(news, dates, tickers=tickers, seed=seed + 1,
                          events_per_day=events_per_day)
              if mode == "replay" else list(news))
    panel = news_signal_panel(placed, dates, tickers, half_life_days=half_life_days)
    if real:
        close = real_panel.copy()
    else:
        close = synthetic_prices(dates, tickers, seed=seed, news_panel=panel,
                                 news_beta=news_beta)
    holdings = synthetic_holdings(dates, tickers, seed=seed + 2)
    coverage = (dates[0].date() if mode == "replay" or not news
                else min(k.knowledge_time for k in news).date())
    fresh = (None if mode == "replay" else tuple(bool(x) for x in fresh_sessions(
        (k.knowledge_time for k in news), dates, max_staleness_days=max_staleness_days)))
    last_delivery = (max(k.knowledge_time for k in news).isoformat()
                     if news and mode == "asof" else None)
    live = [k.knowledge_time for k in news if not k.backfill]
    first_live = min(live).isoformat() if live else None
    provenance = {
        "schema": "rfa/paper-simulation/1",
        "synthetic_prices": not real, "synthetic_holdings": True,
        "real_prices": dict(real_provenance or {}) if real else None,
        "news_mode": mode, "news_dates_synthetic": mode == "replay",
        "news_beta": news_beta, "seed": seed, "events_per_day": events_per_day,
        "half_life_days": half_life_days, "tickers": tickers,
        "source_events": len(news), "placed_events": len(placed),
        "snapshots": list(snapshot_provenance),
        "coverage_start": coverage.isoformat(),
        "max_staleness_days": max_staleness_days if mode == "asof" else None,
        "fresh_sessions": sum(fresh) if fresh is not None else len(dates),
        "last_news_delivery": last_delivery,
        "backfill_events": sum(1 for k in news if k.backfill),
        "first_live_delivery": first_live,
    }
    return SimulationWorld(close=close, holdings=holdings, news=panel,
                           asof=asof, provenance=provenance, coverage_start=coverage,
                           news_fresh=fresh,
                           # A model can't have known a made-up price.
                           news_scoring=news_scoring(news, tickers) if real else None)


class LookAheadError(EvaluationRejected):
    def __init__(self, detail: str):
        super().__init__(("LOOKAHEAD_DETECTED",), detail)


def _resolve(target: str):
    problems = check_target(target)
    if problems:
        raise EvaluationRejected(("SANDBOX_VIOLATION", *problems), target)
    module, _, attr = target.rpartition(".")
    if not module.startswith(SANDBOX_PACKAGE + "."):
        raise EvaluationRejected(("SANDBOX_VIOLATION",), target)
    return getattr(importlib.import_module(module), attr)


@dataclass(frozen=True)
class SimplestRule:
    """The sandbox rule that uses the candidate's simplest input alone.

    Leave ``target`` empty when the candidate already is one plain input.
    """

    description: str
    target: str = ""
    params: dict = field(default_factory=dict)


@dataclass
class SimulatedEvaluator:
    """Builds an EvidenceBundle for a candidate from a SimulationWorld.

    The candidate function is called with the inputs it names among
    ``close``, ``news`` and ``holdings`` (panels up to the close of each
    date), plus the candidate's params.
    """

    world: SimulationWorld
    cost_bps: float = 5.0
    lookahead_checkpoints: int = 4
    tolerance: float = 1e-9
    resolver: Callable[[str], Callable] = field(default=None)  # type: ignore[assignment]
    # The simplest input for each candidate, chosen before any result is seen.
    simplest: Callable[[Candidate], SimplestRule | None] | None = None
    _holdings_series: tuple[pd.Series, pd.Series] | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.resolver is None:
            self.resolver = _resolve

    def _weights(self, fn, params: dict, end: int | None = None) -> pd.DataFrame:
        names = set(inspect.signature(fn).parameters)
        inputs = {"close": self.world.close, "news": self.world.news,
                  "holdings": self.world.holdings}
        kwargs = {k: (v if end is None else v.iloc[:end])
                  for k, v in inputs.items() if k in names}
        w = fn(**kwargs, **params)
        if not isinstance(w, pd.DataFrame):
            raise EvaluationRejected(("BAD_CANDIDATE_OUTPUT",), "weights must be a DataFrame")
        return w.reindex(columns=self.world.close.columns).fillna(0.0)

    def _check_causal(self, fn, params: dict, full: pd.DataFrame, start: int) -> None:
        n = len(self.world.close)
        if n - start < 3 or self.lookahead_checkpoints <= 0:
            return
        cuts = np.linspace(start + 1, n - 1, self.lookahead_checkpoints, dtype=int)
        for cut in sorted({int(c) for c in cuts}):
            part = self._weights(fn, params, end=cut)
            day = self.world.close.index[cut - 1]
            a = full.loc[day].to_numpy(dtype=float)
            b = part.reindex(index=[day]).fillna(0.0).iloc[0].to_numpy(dtype=float)
            if not np.allclose(a, b, atol=self.tolerance, rtol=0):
                raise LookAheadError(f"weights on {day.date()} change when later data is removed")

    def __call__(self, cand: Candidate, idea: IdeaSpec) -> EvidenceBundle:
        fn = self.resolver(cand.target)
        params = dict(cand.params or {})
        close = self.world.close
        full = self._weights(fn, params)
        if idea.model_cutoff_unknown():
            raise EvaluationRejected(("MODEL_CUTOFF_UNKNOWN",), idea.paper.key)
        hs = pd.Timestamp(idea.holdout_start())
        start = int(close.index.searchsorted(hs, side="left"))
        self._check_causal(fn, params, full, max(start - 1, 0))

        gross, turnover = portfolio_series(full, close)
        # B1 baseline matched to the candidate's NET exposure: a long-only
        # candidate is compared with an equal-weight basket of the same size,
        # a dollar-neutral one with cash (zero), so a market-neutral edge is
        # not judged against the market's own drift and noise.
        exposure = baseline_exposure(full.loc[full.index >= hs])
        base_g, base_t = portfolio_series(equal_weight(close, exposure), close)
        if self._holdings_series is None:
            self._holdings_series = portfolio_series(self.world.holdings, close)
        main_g, main_t = self._holdings_series
        c = self.cost_bps / 1e4
        baseline = base_g - c * base_t
        main = main_g - c * main_t

        covered = (close.index >= pd.Timestamp(self.world.coverage_start)
                   if self.world.coverage_start else np.ones(len(close), bool))
        if self.world.news_fresh is not None:
            # The return on day i was earned by weights set at close i-1, so
            # it counts only when the news behind those weights was fresh.
            fresh = np.asarray(self.world.news_fresh, dtype=bool)
            covered = covered & np.concatenate(([False], fresh[:-1]))
        rep_mask = covered & (close.index < pd.Timestamp(idea.paper.sample_end)
                              + timedelta(days=1))
        # Only days the news covers count: before coverage the candidate sees
        # no news and its zero returns would say nothing about the idea.
        hold = covered & (close.index >= hs)
        # The first holdout session's return was earned by weights set before
        # the holdout started, so it is dropped.
        hold &= np.arange(len(close)) > start
        d = close.index[hold]
        return EvidenceBundle(
            candidate_id=cand.id, paper_key=idea.paper.key,
            holdout_start=hs.strftime("%Y-%m-%d"),
            dates=tuple(d.strftime("%Y-%m-%d")),
            gross=tuple(map(float, gross[hold])),
            turnover=tuple(map(float, turnover[hold])),
            baseline=tuple(map(float, baseline[hold])),
            main=tuple(map(float, main[hold])),
            replication=tuple(map(float, gross[rep_mask].iloc[1:])),
            claimed_sign=1 if (idea.claimed_sharpe or 1.0) >= 0 else -1,
            cost_bps=self.cost_bps,
            data_panel_sha256=self.world.sha256(),
            data_vintage_asof=self.world.asof.isoformat(),
            skill_panel=self._skill_panel(cand, full, hold),
            news_scoring=(self.world.news_scoring
                          if "news" in inspect.signature(fn).parameters else None),
        )

    def _skill_panel(self, cand: Candidate, weights: pd.DataFrame, hold) -> SkillPanel | None:
        """Positions and returns of the evidence days, and the simplest input's series."""
        close = self.world.close
        days = close.index[hold]
        if not len(days):
            return None
        held = weights.reindex(index=close.index, columns=close.columns).fillna(0.0)
        held = held.shift(1).fillna(0.0)
        rets = close.pct_change(fill_method=None).fillna(0.0)
        rule = self.simplest(cand) if self.simplest else None
        plain = None
        if rule is not None and not rule.target:
            plain = SimplestInput(description=rule.description, is_whole_signal=True)
        elif rule is not None:
            g, t = portfolio_series(
                self._weights(self.resolver(rule.target), dict(rule.params)), close)
            plain = SimplestInput(description=rule.description,
                                  gross=tuple(map(float, g[hold])),
                                  turnover=tuple(map(float, t[hold])))

        def table(frame: pd.DataFrame) -> tuple[tuple[float, ...], ...]:
            return tuple(map(tuple, frame[hold].to_numpy(dtype=float).tolist()))
        return SkillPanel(
            strategy_id=cand.id, dates=tuple(days.strftime("%Y-%m-%d")),
            instruments=tuple(map(str, close.columns)),
            positions=table(held), asset_returns=table(rets), simplest=plain,
        )


def simulate_daily(
    *, provider: DataProvider, dataset_id: str, ideas: Sequence[IdeaSpec],
    build_candidate: Callable[[IdeaSpec], CandidateBuild], registry,
    asof: date, mode: str = "replay", news_beta: float = 0.0, seed: int = 0,
    tickers: Sequence[str] | None = None, cost_bps: float = 5.0,
    available_datasets: Sequence[str] = ("prices", "news", "holdings"),
    now: str | None = None, max_staleness_days: int = 3,
    simplest: Callable[[Candidate], SimplestRule | None] | None = None,
    fate_policy: FatePolicy | None = None,
) -> tuple[DailyRunResult, SimulationWorld]:
    """One simulated pipeline day: provider news as of ``asof``, synthetic
    prices and holdings, then the ordinary daily run. Research only.

    ``simplest`` names each candidate's simplest input (see ``SimplestRule``);
    without it that check is not run, which stops an approval by default."""
    cutoff = datetime.combine(asof, time(23, 59, 59), tzinfo=UTC)
    news, prov = load_news_asof(provider, dataset_id, cutoff)
    world = build_world(news, asof=asof, tickers=tickers, mode=mode,
                        news_beta=news_beta, seed=seed, snapshot_provenance=prov,
                        max_staleness_days=max_staleness_days)
    result = run_daily(
        asof=asof, ideas=ideas, available_datasets=available_datasets,
        registry=registry, build_candidate=build_candidate,
        evaluate=SimulatedEvaluator(world, cost_bps=cost_bps, simplest=simplest),
        fate_policy=fate_policy, now=now,
    )
    return result, world
