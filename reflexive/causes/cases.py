"""One big move, traced back to what was known before it."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, timedelta
from math import exp

from ..research.belief_contracts import BeliefState
from .contracts import (
    Answer,
    BigMove,
    CaseFile,
    CauseOccurrence,
    OrderMark,
    PriorStory,
    SessionClock,
    TracedOccurrence,
)

# The opening price can take in a story from the last minutes before it.
OPEN_MARGIN = timedelta(minutes=15)


def came_after(occurrence: CauseOccurrence, move: BigMove, clock: SessionClock) -> bool:
    """True when it is known to have come after the session of the move."""
    return occurrence.day > move.session or (
        occurrence.known_at is not None and occurrence.known_at >= clock.close_at)


def order_mark(occurrence: CauseOccurrence, move: BigMove, clock: SessionClock) -> OrderMark:
    """Did the cause come before the move? Only then can it have caused it.

    ``order_known``: its date was fixed in advance, or it was out before the last
    close, or it came while the market was shut and the move came mostly at the
    open. ``order_unknown``: story and move fall in the same stretch, and daily
    prices can't tell which was first. ``too_late``: out after the session, with
    no clock time, or a report of the price move itself.
    """
    if occurrence.reports_price_move or came_after(occurrence, move, clock):
        return "too_late"
    if occurrence.set_in_advance:
        return "order_known"
    if occurrence.known_at is None:
        return "too_late"
    if occurrence.known_at <= clock.previous_close_at:
        return "order_known"
    at_the_open = move.closed_part is not None and abs(move.closed_part) > abs(move.open_part)
    while_shut = clock.open_at is not None and occurrence.known_at <= clock.open_at - OPEN_MARGIN
    return "order_known" if at_the_open and while_shut else "order_unknown"


def prior_stories(beliefs: Iterable[BeliefState], clock: SessionClock,
                  limit: int = 5) -> tuple[PriorStory, ...]:
    """The last reading of each belief before the move, most talked about first."""
    last: dict[str, BeliefState] = {}
    for b in beliefs:
        if b.asof <= clock.previous_close_at and (
                b.hypothesis_id not in last or b.asof > last[b.hypothesis_id].asof):
            last[b.hypothesis_id] = b
    ranked = sorted(last.values(), key=lambda b: (-b.attention, b.hypothesis_id))
    return tuple(PriorStory(
        subject=b.hypothesis_id, asof=b.asof, lean=b.b_log_odds, attention=b.attention,
        market_odds=None if b.pi_log_odds is None else 1 / (1 + exp(-b.pi_log_odds)))
        for b in ranked[:limit])


def case_file(move: BigMove, clock: SessionClock, occurrences: Iterable[CauseOccurrence], *,
              beliefs: Iterable[BeliefState] = (), look_back: timedelta = timedelta(days=7),
              answers: Mapping[str, Answer] | None = None) -> CaseFile:
    """What happened in the week before a big move, each with its place in the order.

    Later records can't change an old file: anything out after the session stays
    marked ``too_late``, and a story read after the last close is left out.
    """
    order: dict[OrderMark, int] = {"order_known": 0, "order_unknown": 1, "too_late": 2}
    first: date = move.session - look_back
    traced = [TracedOccurrence(occurrence=o, order=order_mark(o, move, clock),
                               answer=(answers or {}).get(o.cause_id))
              for o in occurrences if first <= o.day <= move.session]
    traced.sort(key=lambda t: (order[t.order], -t.occurrence.day.toordinal(),
                               t.occurrence.cause_id, t.occurrence.title))
    return CaseFile(move=move, clock=clock, traced=tuple(traced),
                    stories=prior_stories(beliefs, clock))


__all__ = ["OPEN_MARGIN", "came_after", "case_file", "order_mark", "prior_stories"]
