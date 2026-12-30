"""Reasons given for a big move, weighed side by side.

A reason in the news is written after the move by someone who saw it. It is treated as an
account to be tested:

* Logic: did its event come first, did the other markets do what it says they should, and
  was the same story there on days when nothing happened?
* Possibility: was there such a move at all, going by a second price?
* Reasonableness: only as a direction, written down beforehand in ``ReasonKind``. Whether a
  reason sounds sensible is not asked, because one from another day sounds just as good.
"""

from __future__ import annotations

from collections.abc import Iterable

from rfa_core import native as _native

from .cases import came_after, order_mark
from .contracts import (
    BigMoveRule,
    CaseFile,
    MarketSeen,
    OrderMark,
    ReasonPolicy,
    SecondPrice,
    ToldReason,
    WeighedReason,
)
from .moves import MarketSeries, carried_share, day_multiple


def _order(reason: ToldReason, case: CaseFile) -> OrderMark:
    """The order of the event itself.

    A report without a clock time, or one that only reports the price, says nothing about
    when the event came. It leaves the order unknown instead of ruling the reason out.
    """
    if reason.event is None:
        return "order_unknown"
    if came_after(reason.event, case.move, case.clock):
        return "too_late"
    mark = order_mark(reason.event, case.move, case.clock)
    return "order_unknown" if mark == "too_late" else mark


def _second_price(case: CaseFile, markets: dict[str, MarketSeries], second: MarketSeries,
                  policy: ReasonPolicy) -> SecondPrice | None:
    moved = markets.get(case.move.instrument)
    if moved is None or second.instrument == moved.instrument:
        raise ValueError("a second price is checked against the market that moved")
    share = carried_share(moved, second, case.move.session, window=policy.price_window,
                          min_history=policy.price_history, least_match=policy.price_match)
    return None if share is None else SecondPrice(
        instrument=second.instrument, share=share, confirms=share >= policy.price_share)


def weigh_reasons(case: CaseFile, reasons: Iterable[ToldReason], markets: Iterable[MarketSeries],
                  *, rule: BigMoveRule, policy: ReasonPolicy | None = None,
                  second_price: MarketSeries | None = None) -> CaseFile:
    """The case file with every reason weighed. List the rivals too, not only the one told.

    A market without a price that day is left out. The rule is the one that found the move.
    ``second_price`` is another price of nearly the same thing, such as crude futures for an
    oil fund. When it didn't go along, there was no such move to explain.
    """
    policy = policy or ReasonPolicy()
    series: dict[str, MarketSeries] = {}
    did: dict[str, float] = {}
    for m in markets:
        if m.instrument in series:
            raise ValueError(f"{m.instrument} is given twice")
        series[m.instrument] = m
        if (multiple := day_multiple(m, case.move.session, rule)) is not None:
            did[m.instrument] = multiple
    second = None if second_price is None else _second_price(case, series, second_price, policy)
    weighed = []
    for r in reasons:
        asked = [e for e in (r.kind.expects if r.kind else ()) if e.instrument in did]
        order = _order(r, case)
        seen, standing = _native.weigh_reason(
            order, None if second is None else second.confirms, [(e.direction, did[e.instrument]) for e in asked],
            None if r.quiet_days is None else (r.quiet_days, r.quiet_days_with_it),
            big=rule.size, push=policy.push, quiet=policy.quiet,
            standing_share=policy.standing_share)
        weighed.append(WeighedReason(
            reason=r, order=order, standing=standing,
            kind_written_after=r.kind is not None and r.kind.written_at >= case.clock.close_at,
            markets=tuple(MarketSeen(instrument=e.instrument, expected=e.direction,
                                     multiple=did[e.instrument], seen=s)
                          for e, s in zip(asked, seen, strict=True))))
    return CaseFile(**{**dict(case), "reasons": tuple(weighed), "reason_policy": policy,
                       "second_price": second})


__all__ = ["weigh_reasons"]
