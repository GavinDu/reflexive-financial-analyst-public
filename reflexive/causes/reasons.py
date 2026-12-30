"""Reasons given for a big move, weighed side by side.

A reason in the news is written after the move by someone who saw it. It is treated as an
account to be tested: did its event come first, did the other markets do what it says they
should, and was the same story there on days when nothing happened?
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
    ToldReason,
    WeighedReason,
)
from .moves import MarketSeries, day_multiple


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


def weigh_reasons(case: CaseFile, reasons: Iterable[ToldReason], markets: Iterable[MarketSeries],
                  *, rule: BigMoveRule, policy: ReasonPolicy | None = None) -> CaseFile:
    """The case file with every reason weighed. List the rivals too, not only the one told.

    A market without a price that day is left out. The rule is the one that found the move.
    """
    policy = policy or ReasonPolicy()
    did: dict[str, float] = {}
    for m in markets:
        if m.instrument in did:
            raise ValueError(f"{m.instrument} is given twice")
        if (multiple := day_multiple(m, case.move.session, rule)) is not None:
            did[m.instrument] = multiple
    weighed = []
    for r in reasons:
        asked = [e for e in (r.kind.expects if r.kind else ()) if e.instrument in did]
        order = _order(r, case)
        seen, standing = _native.weigh_reason(
            order, [(e.direction, did[e.instrument]) for e in asked],
            None if r.quiet_days is None else (r.quiet_days, r.quiet_days_with_it),
            big=rule.size, **policy.model_dump())
        weighed.append(WeighedReason(
            reason=r, order=order, standing=standing,
            kind_written_after=r.kind is not None and r.kind.written_at >= case.clock.close_at,
            markets=tuple(MarketSeen(instrument=e.instrument, expected=e.direction,
                                     multiple=did[e.instrument], seen=s)
                          for e, s in zip(asked, seen, strict=True))))
    return CaseFile(**{**dict(case), "reasons": tuple(weighed), "reason_policy": policy})


__all__ = ["weigh_reasons"]
