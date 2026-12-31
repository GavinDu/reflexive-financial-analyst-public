"""When does the effect of an event grow fastest, peak and fade? Analysis only.

    events of a kind -> effect of each day after the news, overlaps taken apart
          -> one path in time shared by the markets -> fastest day, peak, what is left
          -> the fastest stretch, chosen on earlier events and tried on the next one

The rules are in the Rust core (``crates/rfa-core/src/impact.rs``). This file turns
records into numbers and back. Design and error rates: docs/research/impact-curve.md
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from itertools import accumulate
from typing import Literal

import numpy as np

from rfa_core import native as _native

from ..research.selection_bias import holm_adjust
from .contracts import DecomposedEvent
from .curve_contracts import (
    CurvePolicy,
    EdgeCheck,
    EventTaken,
    FastStretch,
    ImpactCurve,
    ImpactCurveReport,
    ImpactKind,
    KindResult,
)
from .panel import PricePanel

Where = Literal["no_edge", "too_early", "now", "over"]


def _is_of(event: DecomposedEvent, kind: ImpactKind) -> bool:
    facts = {f.dimension_id: f.value for f in event.facts}
    # type() too, because True == 1.0 and a flag is not a number.
    return all(k in facts and type(facts[k]) is type(v) and facts[k] == v
               for k, v in kind.facts.items())


def day_zero(panel: PricePanel, event: DecomposedEvent, policy: CurvePolicy) -> int | None:
    """The first session at whose close the news could be acted on."""
    notice = timedelta(minutes=policy.min_notice_minutes)
    return next((i for i, t in enumerate(panel.close_at) if t >= event.known_at + notice), None)


def _stretch(raw) -> FastStretch:
    first, last, _, way = raw
    return FastStretch(from_day=first, to_day=last, way=1 if way > 0 else -1)


def measure_impact(
    kinds: Sequence[ImpactKind],
    events: Sequence[DecomposedEvent],
    prices: PricePanel,
    *,
    broad_market: str,
    data_kind: Literal["real", "synthetic"],
    policy: CurvePolicy = CurvePolicy(),  # noqa: B008 - frozen
) -> ImpactCurveReport:
    """Measure every kind on the list. Each is separated from all the others.

    The whole list counts in the correction, so put a kind on it only if you would act on
    it, and don't run a changed list on the same prices until one passes.
    """
    if len({k.kind_id for k in kinds}) != len(kinds):
        raise ValueError("duplicate kind")
    if len({e.event_id for e in events}) != len(events):
        raise ValueError("duplicate event id")
    if any(e.status != "past" for e in events):
        raise ValueError("only past events can be measured")
    names = [n for n in prices.instruments if n != broad_market]
    broad = prices.column(broad_market)
    if not names:
        raise ValueError("nothing to measure besides the broad market")
    closes = prices.closes[:, [prices.instruments.index(n) for n in names]]
    first = policy.beta_window + 1
    span = len(prices.sessions) - first
    if span <= 2 * policy.min_slide:
        raise ValueError("too few sessions to slide the calendar")

    days: list[list[int]] = []
    backfilled: list[int] = []
    for kind in kinds:
        own = [(day_zero(prices, e, policy), e) for e in events if _is_of(e, kind)]
        own = [(i, e) for i, e in own if i is not None and i >= first]
        days.append(sorted({i for i, _ in own}))
        backfilled.append(sum(e.knowledge_basis == "backfill" for _, e in own))

    rng = np.random.default_rng(policy.seed)
    shifts = [int(s) for s in
              rng.integers(policy.min_slide, span - policy.min_slide + 1, policy.n_slides)]
    raw = []
    for k in range(len(kinds)):
        others = [d for j, d in enumerate(days) if j != k and d]
        found = None
        if len(days[k]) > policy.least_past:
            found = _native.measure_impact(
                closes, broad, [days[k], *others], shifts, window=policy.beta_window,
                last_day=policy.last_day, shortest=policy.shortest,
                least_past=policy.least_past, shrink=policy.shrink_events,
                cost=policy.cost_bps / 1e4, fixed_hold=policy.fixed_hold)
            # Half the slides or more must be measurable for a chance to mean anything.
            if found is not None and 2 * found[4] < policy.n_slides:
                found = None
        raw.append(found)

    enough = [f is not None and len(f[2]) >= policy.least_taken for f in raw]
    # A kind too thin to judge still takes up its place on the list.
    peaks = holm_adjust([1.0 if f is None else f[3][0] for f in raw])
    gains = holm_adjust([f[3][4] if ok else 1.0 for f, ok in zip(raw, enough, strict=True)])
    every = sorted({d for own in days for d in own})
    results = []
    for k, kind in enumerate(kinds):
        head = {"kind_id": kind.kind_id, "n_events": len(days[k]),
                "n_overlapping": _overlapping(days[k], every, policy.last_day),
                "n_backfilled": backfilled[k]}
        found = raw[k]
        if found is None:
            thin = len(days[k]) <= policy.least_past
            results.append(KindResult(
                **head, answer="too_few_events" if thin else "cannot_be_separated"))
            continue
        curve = _curve(names, found, peaks[k], policy)
        taken = tuple(_taken(prices, t) for t in found[2])
        if not enough[k]:
            results.append(KindResult(**head, answer="too_few_events", curve=curve, taken=taken))
            continue
        edge = EdgeCheck(
            n=len(taken), n_entered=sum(t.entered for t in taken),
            mean_net=float(np.mean([t.net for t in taken])),
            mean_fixed_net=float(np.mean([t.fixed_net for t in taken])),
            p_value=found[3][4], p_adjusted=gains[k])
        passed = edge.p_adjusted <= policy.alpha and edge.mean_net > 0
        results.append(KindResult(**head, answer="edge" if passed else "no_edge", curve=curve,
                                  edge=edge, taken=taken))
    notes = ["The curve describes past events; only the edge check tries it on unseen ones.",
             "Effects of overlapping events are taken to add up."]
    if sum(backfilled):
        notes.append(f"{sum(backfilled)} events were collected later and dated by "
                     "publication, which can carry hindsight.")
    return ImpactCurveReport(
        kinds=tuple(kinds), policy=policy, data_kind=data_kind, broad_market=broad_market,
        instruments=tuple(names), first_session=date.fromisoformat(prices.sessions[first]),
        last_session=date.fromisoformat(prices.sessions[-1]), results=tuple(results),
        notes=tuple(notes))


def _overlapping(own: list[int], every: list[int], last_day: int) -> int:
    return sum(any(e != d and abs(e - d) <= last_day for e in every) for d in own)


def _curve(names, found, chance_peak: float, policy: CurvePolicy) -> ImpactCurve:
    (sizes, daily, shape), stretch, _, chances, _ = found
    in_step, fastest, peak, peak_level, end_level, half_gone = shape
    left = end_level / peak_level if peak_level else 0.0
    _, chance_end, chance_stretch, chance_in_step, _ = chances
    return ImpactCurve(
        sizes=dict(zip(names, sizes, strict=True)), daily=tuple(daily),
        level=tuple(accumulate(daily)), in_step=in_step, fastest_day=fastest, peak_day=peak,
        left_at_end=left, half_gone_day=half_gone, stretch=_stretch(stretch),
        course=_native.impact_course(chance_peak, chance_end, left, policy.alpha),
        chance_peak=chance_peak, chance_end=chance_end, chance_stretch=chance_stretch,
        chance_in_step=chance_in_step)


def _taken(prices: PricePanel, raw) -> EventTaken:
    session, stretch, expected, cost, net, entered, fixed_net = raw
    return EventTaken(session=date.fromisoformat(prices.sessions[session]),
                      stretch=_stretch(stretch), expected=expected, cost=cost, entered=entered,
                      net=net, fixed_net=fixed_net)


def where_now(result: KindResult, days_since: int) -> Where:
    """Where an event of this kind stands, ``days_since`` closes after its day 0.

    At the close of day 0 that is 0. ``now`` means the fastest stretch still has a close
    to come. Without a passed edge check the answer is always ``no_edge``.
    """
    if days_since < 0:
        raise ValueError("days_since counts from day 0")
    if result.answer != "edge":
        return "no_edge"
    stretch = result.curve.stretch
    if days_since < stretch.from_day - 1:
        return "too_early"
    return "now" if days_since < stretch.to_day else "over"
