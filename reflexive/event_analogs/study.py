"""One studied event, from facts to picks. Analysis only.

    facts -> past events that share them -> impact over time
          -> the boundary history supports -> outcomes for the book -> picks

Two answers are always possible and always allowed: "no past event is close
enough" and "the past events do not agree on a direction".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np

from data_loader.providers.schema import HoldingPosition

from ..research.selection_bias import block_bootstrap_pvalue
from .contracts import (
    AnalogMatch,
    BookOutcome,
    DecomposedEvent,
    EventStudy,
    FactInfluence,
    FactSchema,
    FactSupport,
    HistoryCheck,
    ImpactPath,
    OutcomeCase,
    Pick,
    StudyBoundary,
    StudyPolicy,
    SupportedBoundary,
    finite,
)
from .impact import impact_paths, order_range, windows
from .match import FactTable, Scored, anchor_index, rank, separate
from .panel import PricePanel

CASH = "CASH"


@dataclass(frozen=True)
class Book:
    """Holdings as weights of the whole book, cash included."""

    weights: dict[str, float]
    value: float
    currency: str


def book_from_holdings(positions: Sequence[HoldingPosition], *, asof: datetime) -> Book:
    """The latest valuation of each position usable at ``asof``, as weights."""
    latest: dict[tuple[str, str], HoldingPosition] = {}
    for p in positions:
        if p.fetched_at > asof:
            continue
        key = (p.account_id, p.instrument_id)
        if key not in latest or p.valued_at > latest[key].valued_at:
            latest[key] = p
    held = [p for p in latest.values() if p.quantity != 0]
    if not held:
        raise ValueError("no holding is usable at this time")
    if any(p.market_value is None for p in held):
        raise ValueError("every holding needs a market value")
    if len({p.currency for p in held}) != 1:
        raise ValueError("holdings must share one currency")
    total = sum(p.market_value for p in held)
    if total <= 0:
        raise ValueError("the book needs a positive net value")
    weights: dict[str, float] = {}
    for p in held:
        weights[p.instrument_id] = weights.get(p.instrument_id, 0.0) + p.market_value / total
    return Book(weights, float(total), held[0].currency)


@dataclass
class _Library:
    """Past events with a price anchor, ready for matching at any cutoff."""

    table: FactTable
    events: list[DecomposedEvent]
    anchors: np.ndarray

    @classmethod
    def build(cls, schema, events, panel, policy) -> _Library:
        ids = [e.event_id for e in events]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate event id in the library")
        if any(e.status != "past" for e in events):
            raise ValueError("the library holds past events only")
        placed = [(anchor_index(panel, e.known_at, policy), e)
                  for e in sorted(events, key=lambda e: (e.known_at, e.event_id))]
        placed = [(a, e) for a, e in placed if a is not None]
        kept = [e for _, e in placed]
        return cls(FactTable(schema, kept), kept, np.array([a for a, _ in placed], dtype=int))

    def mature(self, last_close: int, known_at: datetime, horizon: int) -> np.ndarray:
        """Events first known earlier, whose whole window had closed by then."""
        earlier = np.array([e.known_at < known_at for e in self.events], dtype=bool)
        return np.flatnonzero(earlier & (self.anchors + horizon <= last_close))


@dataclass
class _Matched:
    rows: np.ndarray  # library indices of the mature events
    hits: list[Scored]
    clash: list[int | None]

    @property
    def kept(self) -> list[int]:
        return [int(self.rows[h.index]) for h, c in zip(self.hits, self.clash, strict=True)
                if c is None]


def _match(lib: _Library, q: np.ndarray, rows: np.ndarray, boundary: StudyBoundary,
           policy: StudyPolicy) -> _Matched:
    past = lib.table.rows[rows]
    allowed = lib.table.allowed(q, past, boundary, [lib.events[i].known_at for i in rows])
    hits = rank(lib.table, q, past, allowed, policy)
    clash = separate([int(lib.anchors[rows[h.index]]) for h in hits], policy.max_horizon)
    return _Matched(rows, hits, clash)


def _shrunk_excess(got: np.ndarray, normal: np.ndarray, policy: StudyPolicy) -> np.ndarray:
    n = len(got)
    return n / (n + policy.shrink_episodes) * (got.mean(axis=0) - normal.mean(axis=0))


def check_history(lib: _Library, closes: np.ndarray, close_at: Sequence[datetime],
                  cols: Sequence[int], boundary: StudyBoundary, cutoff: datetime,
                  last_close: int, policy: StudyPolicy) -> HistoryCheck:
    """Replay the method on every past event, each seeing only its own past.

    Scored against "expect an ordinary window from the same period", which is
    the forecast you would make with no idea of the event.
    """
    h, level = policy.decision_horizon, policy.range_level
    px = closes[:, cols]
    asked = answered = 0
    last_scored = -10**9
    hit, range_loss, range_base, point_loss, point_base = [], [], [], [], []
    limits = StudyBoundary(must_not_have=boundary.must_not_have, limits=boundary.limits,
                           not_before=boundary.not_before)
    for i in lib.mature(last_close, cutoff, policy.max_horizon):
        event, anchor = lib.events[i], int(lib.anchors[i])
        # What had closed when this event became known.
        seen = sum(t <= event.known_at for t in close_at) - 1
        rows = lib.mature(seen, event.known_at, policy.max_horizon)
        if len(rows) < policy.min_episodes:
            continue
        asked += 1
        kept = _match(lib, lib.table.asked[i], rows, limits, policy).kept
        if len(kept) < policy.min_episodes:
            continue
        answered += 1
        if anchor - last_scored < h:
            continue
        last_scored = anchor
        got = windows(px, lib.anchors[kept], h)
        normal = windows(px, np.arange(lib.anchors[rows].min(), seen - h + 1), h)
        spread = normal.std(axis=0, ddof=1)
        real = windows(px, [anchor], h)[0]
        low, high, _ = order_range(got, level)
        n_low, n_high = np.quantile(normal, [(1 - level) / 2, (1 + level) / 2], axis=0)
        hit.append(((real >= low) & (real <= high)).mean())
        range_loss.append((_interval_loss(real, low, high, level) / spread).mean())
        range_base.append((_interval_loss(real, n_low, n_high, level) / spread).mean())
        centre = normal.mean(axis=0)
        guess = centre + _shrunk_excess(got, normal, policy)
        point_loss.append((((real - guess) / spread) ** 2).mean())
        point_base.append((((real - centre) / spread) ** 2).mean())
    n = len(hit)
    if n == 0:
        return HistoryCheck(n_events=asked, n_answered=answered, n_scored=0, range_level=level)
    gain = np.array(point_base) - np.array(point_loss)
    p = block_bootstrap_pvalue(gain, block=2, seed=policy.seed)["p_value"] if n >= 4 else 1.0
    direction = 1 - sum(point_loss) / sum(point_base)
    return HistoryCheck(
        n_events=asked, n_answered=answered, n_scored=n, range_level=level,
        range_hit_rate=finite(np.mean(hit)),
        range_skill=finite(1 - sum(range_loss) / sum(range_base)),
        direction_skill=finite(direction), direction_p_value=p,
        passed=bool(n >= policy.min_scored and direction > 0 and p < policy.alpha))


def _interval_loss(y, low, high, level):
    miss = np.maximum(low - y, 0) + np.maximum(y - high, 0)
    return (high - low) + 2 / (1 - level) * miss


def _fact_support(lib: _Library, event: DecomposedEvent, q: np.ndarray,
                  kept: Sequence[int]) -> tuple[FactSupport, ...]:
    table, rows = lib.table, lib.table.rows[list(kept)]
    out = []
    for f in event.facts:
        j = table.col(f.dimension_id)
        seen = rows[:, j]
        low = high = None
        if table.kind[j] == "number":
            known = seen[~np.isnan(seen)]
            near = np.abs(known - q[j]) <= table.scale[j]
            share = float(near.sum() / len(seen))
            if len(known):
                low, high = float(known.min()), float(known.max())
        else:
            share = float((seen == q[j]).mean())
        support = "covered" if share >= 0.5 else "partly" if share > 0 else "never_seen"
        out.append(FactSupport(dimension_id=f.dimension_id, value=f.value, support=support,
                               share=share, analog_low=low, analog_high=high))
    return tuple(out)


def _book_returns(closes, anchors, h, instruments, book: Book) -> np.ndarray:
    w = np.array([book.weights.get(n, 0.0) for n in instruments])
    return windows(closes, anchors, h) @ w


def _picks(paths: Sequence[ImpactPath], got, normal, instruments, book, check,
           policy) -> tuple[Pick, ...]:
    excess = _shrunk_excess(got, normal, policy)
    spread = normal.std(axis=0, ddof=1)
    checked = bool(check and check.passed)
    out = []
    for j, path in enumerate(paths):
        up = excess[j] > 0
        point = next(p for p in path.points if p.horizon == policy.decision_horizon)
        counted = (f"down in {point.n_down} of {point.n} matched episodes after "
                   f"{point.horizon} sessions")
        tested = (f"mean {point.mean:+.2%} against {point.normal_mean:+.2%} on ordinary days "
                  f"(p {path.p_value:.3f}, {path.p_adjusted:.3f} counting every instrument)")
        reasons = [counted, tested]
        # Two tests: this instrument, and the method itself.
        unusual = path.p_adjusted < policy.alpha
        if unusual and checked:
            view = "favor" if up else "avoid"
        elif path.p_value < policy.lean_alpha:
            view = "lean_up" if up else "lean_down"
            reasons.append(f"a lean this strong shows up by chance in about {policy.lean_alpha:.0%} "
                           "of instruments")
        else:
            view = "no_view"
        if view != "no_view" and not checked:
            reasons.append("the method has not beaten an ordinary-day forecast on past events")
        out.append(Pick(instrument=instruments[j], held=book.weights.get(instruments[j], 0) != 0,
                        view=view, expected_excess=finite(excess[j]),
                        score=finite(excess[j] / spread[j]), reasons=tuple(reasons)))
    return tuple(sorted(out, key=lambda p: -p.score))


def study_event(
    event: DecomposedEvent,
    history: Sequence[DecomposedEvent],
    prices: PricePanel,
    holdings: Sequence[HoldingPosition],
    *,
    schema: FactSchema,
    data_kind: Literal["real", "synthetic"],
    asof: datetime | None = None,
    candidates: Sequence[str] = (),
    boundary: StudyBoundary = StudyBoundary(),  # noqa: B008 - frozen
    policy: StudyPolicy = StudyPolicy(),  # noqa: B008 - frozen
) -> EventStudy:
    """Study ``event`` with what was known at ``asof`` (default: its own time).

    ``candidates`` are instruments you do not hold but would consider. Prices
    after ``asof`` are dropped before anything else happens.
    """
    asof = event.known_at if asof is None else asof
    if asof < event.known_at:
        raise ValueError("the study cutoff precedes the event's facts")
    prices = prices.until(asof)
    book = book_from_holdings(holdings, asof=asof)
    names = [n for n in dict.fromkeys([*book.weights, *candidates]) if n != CASH]
    missing = [n for n in names if n not in prices.instruments]
    if not names or missing:
        raise ValueError(f"no prices for {missing}" if missing else "nothing to study")
    cols = [prices.instruments.index(n) for n in names]
    closes = prices.closes[:, cols]
    last_close = len(prices.sessions) - 1

    lib = _Library.build(schema, [e for e in history if e.event_id != event.event_id
                                  and e.known_at < event.known_at], prices, policy)
    q = lib.table.encode(event)
    rows = lib.mature(last_close, event.known_at, policy.max_horizon)
    found = _match(lib, q, rows, boundary, policy)
    kept = found.kept
    matches = tuple(_as_match(lib, found, k, closes, names, book, policy)
                    for k in range(len(found.hits)))
    backfilled = sum(lib.events[i].knowledge_basis == "backfill" for i in kept)
    head = {
        "event": event, "fact_schema_ref": f"{schema.schema_id}@{schema.version}",
        "asof": asof, "prices_through": prices.close_at[-1], "policy": policy,
        "boundary": boundary, "data_kind": data_kind, "n_library": len(lib.events),
        "n_mature": len(rows), "n_episodes": len(kept), "n_backfilled": backfilled,
        "matches": matches,
    }
    notes = ["Outcomes assume the event happens; they do not say how likely it is."]
    if backfilled:
        notes.append(f"{backfilled} of {len(kept)} matched episodes rest on facts "
                     "collected later and dated by publication, which can carry hindsight.")
    if len(kept) < policy.min_episodes:
        notes.append(_closest(lib, q, rows, policy))
        return EventStudy(**head, status="too_few_episodes" if kept else "no_close_analog",
                          notes=tuple(notes))

    h = policy.decision_horizon
    first = int(lib.anchors[rows].min())
    last = last_close - policy.max_horizon
    anchors = lib.anchors[kept]
    paths = impact_paths(closes, names, anchors, first, last, policy)
    got = windows(closes, anchors, h)
    every = np.arange(first, last + 1)
    normal = windows(closes, every, h)
    check = check_history(lib, closes, prices.close_at, range(len(names)), boundary,
                          event.known_at, last_close, policy)
    picks = _picks(paths, got, normal, names, book, check, policy)

    cases = _book_returns(closes, anchors, h, names, book)
    usual = _book_returns(closes, every, h, names, book)
    low, high, level = order_range(cases, policy.range_level)
    worst, best = int(cases.argmin()), int(cases.argmax())
    median = float(np.median(cases))
    support = _fact_support(lib, event, q, kept)
    lasting = [i.unusual_until for i in paths
               if i.unusual_until is not None and i.p_adjusted < policy.alpha]
    supported = SupportedBoundary(
        defining_facts=tuple(s.dimension_id for s in support if s.share >= 0.8),
        facts=support,
        uncovered_facts=tuple(s.dimension_id for s in support if s.support == "never_seen"),
        unusual_until_session=max(lasting, default=None),
        influence=_influence(lib, event, q, rows, boundary, policy, closes, names, book, median))
    if supported.uncovered_facts:
        notes.append("History says nothing about: " + ", ".join(supported.uncovered_facts) + ".")
    strong = any(p.view in ("favor", "avoid") for p in picks)
    return EventStudy(
        **head, status="direction_supported" if strong else "range_only", impacts=paths,
        supported=supported, history_check=check, picks=picks, notes=tuple(notes),
        book=BookOutcome(
            horizon=h, book_value=book.value, currency=book.currency, n=len(cases),
            n_down=int((cases < 0).sum()), low=finite(low), median=median, high=finite(high),
            range_level=level, normal_median=float(np.median(usual)),
            worst=OutcomeCase(event_id=lib.events[kept[worst]].event_id,
                              book_return=float(cases[worst])),
            best=OutcomeCase(event_id=lib.events[kept[best]].event_id,
                             book_return=float(cases[best]))))


def _as_match(lib: _Library, found: _Matched, k: int, closes, names, book,
              policy) -> AnalogMatch:
    hit, clash = found.hits[k], found.clash[k]
    row = found.rows[hit.index]
    e, anchor = lib.events[row], [lib.anchors[row]]
    after = np.array([windows(closes, anchor, h)[0] for h in policy.horizons])
    return AnalogMatch(
        event_id=e.event_id, title=e.title, known_at=e.known_at, similarity=hit.similarity,
        coverage=hit.coverage, shared_facts=hit.shared, differing_facts=hit.differing,
        extra_facts=hit.extra,
        overlaps_with=None if clash is None
        else lib.events[found.rows[found.hits[clash].index]].event_id,
        returns={n: tuple(float(x) for x in after[:, j]) for j, n in enumerate(names)},
        book_return=float(_book_returns(closes, anchor, policy.decision_horizon, names, book)[0]))


def _closest(lib: _Library, q, rows, policy) -> str:
    if not len(rows):
        return "No past event had a complete price window yet."
    sim, _, _ = lib.table.score(q, lib.table.rows[rows], policy)
    i = int(np.argmax(sim))
    return (f"The closest past event is {lib.events[rows[i]].event_id} at {sim[i]:.2f} alike; "
            f"the floor is {policy.min_similarity:.2f} and a range needs "
            f"{policy.min_episodes} separate episodes.")


def _influence(lib, event, q, rows, boundary, policy, closes, names, book, median):
    """Redo the match without each event fact in turn."""
    role = {d.dimension_id: d.role for d in lib.table.dims}
    out = []
    facts = [f for f in event.facts if role[f.dimension_id] == "event" and f.value is not False]
    if len(facts) < 2:
        return ()
    for f in facts:
        j = lib.table.col(f.dimension_id)
        without = q.copy()
        without[j] = np.nan
        limits = boundary.model_copy(update={"must_share": tuple(
            d for d in boundary.must_share if d != f.dimension_id)})
        kept = _match(lib, without, rows, limits, policy).kept
        value = None
        if len(kept) >= policy.min_episodes:
            value = float(np.median(_book_returns(
                closes, lib.anchors[kept], policy.decision_horizon, names, book)))
        out.append(FactInfluence(
            dimension_id=f.dimension_id, episodes_without=len(kept), book_median_without=value,
            book_median_change=None if value is None else value - median))
    return tuple(out)
