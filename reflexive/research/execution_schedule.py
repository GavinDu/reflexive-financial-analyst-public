"""Offline next-observed-close reference schedule with a complete mark barrier.

UTC labels describe observed EOD sessions, not venue event or receipt clocks.
The supplied calendar, marks and target intent are operator inputs, not
independent source evidence. No native engine calls or orders occur here.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .execution_sizing import WholeSharePlan, plan_whole_share_rebalance

_MAX = 2**53 - 1


@dataclass(frozen=True, slots=True)
class CloseMark:
    session: datetime
    symbol: str
    price_cents: int


@dataclass(frozen=True, slots=True)
class ReferenceSession:
    session: datetime
    decision_session: datetime | None
    marks_cents: tuple[tuple[str, int], ...]
    cash_cents: int
    shares: tuple[tuple[str, int], ...]
    nav_cents: int
    plan: WholeSharePlan | None


@dataclass(frozen=True, slots=True)
class ReferenceSchedule:
    sessions: tuple[ReferenceSession, ...]
    unexecuted_final_target_session: datetime | None
    broker_execution_allowed: bool = field(default=False, init=False)
    settlement_attested: bool = field(default=False, init=False)
    source_truth_attested: bool = field(default=False, init=False)
    parity_certified: bool = field(default=False, init=False)


def _utc_label(value: object) -> bool:
    return type(value) is datetime and value.tzinfo is UTC


def _bounded_int(value: object, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def build_reference_schedule(
    *, sessions: tuple[datetime, ...], symbols: tuple[str, ...],
    marks: tuple[CloseMark, ...], targets_ppm: dict[datetime, dict[str, int]],
    starting_cash_cents: int, cost_bps: int, reserved_cash_cents: int = 0,
) -> ReferenceSchedule:
    """Replay a complete stream of observed marks in strict session order.

    Each session may deliver its symbols in any order. An incomplete, duplicate
    or cross-session mark invalidates the entire reference schedule. Execute
    only the target attached to the immediately preceding observed session;
    a target at the final close remains explicitly unexecuted. No forward fill,
    price rounding, implied liquidity or same-bar execution is permitted.
    Start flat; between rebalances, positions drift and cash is unchanged.
    """
    if (type(sessions) is not tuple or len(sessions) < 2
            or any(not _utc_label(s) for s in sessions)
            or any(a >= b or a.date() == b.date() for a, b in itertools.pairwise(sessions))):
        raise ValueError("reference schedule requires ordered unique UTC source sessions")
    if (type(symbols) is not tuple or not 1 <= len(symbols) <= 1000
            or any(type(s) is not str or s == "CASH" or not re.fullmatch(r"[A-Z][A-Z0-9._-]{0,31}", s)
                   for s in symbols)
            or len(set(symbols)) != len(symbols)):
        raise ValueError("reference schedule invalid risky universe")
    if (not _bounded_int(starting_cash_cents, 1, _MAX)
            or not _bounded_int(reserved_cash_cents, 0, starting_cash_cents)
            or not _bounded_int(cost_bps, 0, 1000)):
        raise ValueError("reference schedule invalid cash, reserve or cost")
    universe = set(symbols)
    ordered = tuple(sorted(symbols))
    if type(targets_ppm) is not dict:
        raise ValueError("reference schedule invalid target map")
    known_sessions = set(sessions)
    for session, weights in targets_ppm.items():
        if (not _utc_label(session) or session not in known_sessions
                or type(weights) is not dict or set(weights) != universe
                or any(not _bounded_int(w, 0, 1_000_000) for w in weights.values())
                or sum(weights.values()) > 1_000_000):
            raise ValueError("reference schedule invalid source target")
    if type(marks) is not tuple or len(marks) != len(sessions) * len(ordered):
        raise ValueError("reference schedule incomplete or extra mark stream")

    cash = starting_cash_cents
    held = dict.fromkeys(ordered, 0)
    output: list[ReferenceSession] = []
    for i, session in enumerate(sessions):
        prices: dict[str, int] = {}
        # A fixed-size group is accepted only after every symbol has arrived.
        # Never compute a quantity using the first symbol's mark alone.
        for mark in marks[i * len(ordered):(i + 1) * len(ordered)]:
            if (type(mark) is not CloseMark or not _utc_label(mark.session)
                    or mark.session != session or type(mark.symbol) is not str
                    or mark.symbol not in universe or mark.symbol in prices
                    or not _bounded_int(mark.price_cents, 1, _MAX)):
                raise ValueError("reference schedule invalid, duplicate or cross-session mark")
            prices[mark.symbol] = mark.price_cents
        if set(prices) != universe:
            raise ValueError("reference schedule incomplete session marks")
        decision = sessions[i - 1] if i and sessions[i - 1] in targets_ppm else None
        plan = None
        if decision is not None:
            plan = plan_whole_share_rebalance(
                prices_cents=prices, shares=held, weights_ppm=targets_ppm[decision],
                cash_cents=cash, cost_bps=cost_bps, reserved_cash_cents=reserved_cash_cents,
            )
            cash, held = plan.closing_cash_cents, dict(plan.closing_shares)
        nav = cash + sum(held[s] * prices[s] for s in ordered)
        if not _bounded_int(nav, 1, _MAX):
            raise ValueError("reference schedule invalid marked NAV")
        output.append(ReferenceSession(
            session=session, decision_session=decision,
            marks_cents=tuple((s, prices[s]) for s in ordered), cash_cents=cash,
            shares=tuple(held.items()), nav_cents=nav, plan=plan,
        ))
    return ReferenceSchedule(
        sessions=tuple(output),
        unexecuted_final_target_session=sessions[-1] if sessions[-1] in targets_ppm else None,
    )
