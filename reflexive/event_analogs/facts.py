"""Breaking records into single facts. Pure functions; nothing is fetched.

Three sources, all already in the data contract:

* ``Claim`` records (subject, predicate, object, polarity) are single facts
  by construction and are the preferred source.
* ``NewsEvent`` records carry text; ``TextRule`` turns wording into flags.
* prices give the backdrop: levels and trailing moves before the event.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_loader.news import NewsEvent
from data_loader.providers.schema import Claim, ClaimPolarity

from .contracts import DecomposedEvent, EventFact, FactSchema
from .panel import PricePanel


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClaimRule(_Rule):
    """Which claims set a dimension: a flag from polarity, or the object itself."""

    dimension_id: str
    predicate: str = Field(min_length=1)
    subject: str | None = None
    value_from: str = Field(default="polarity", pattern="^(polarity|object)$")


class TextRule(_Rule):
    """A flag set when a headline or summary matches ``any_of`` and not ``none_of``."""

    dimension_id: str
    any_of: tuple[str, ...] = Field(min_length=1)
    none_of: tuple[str, ...] = ()

    def matches(self, text: str) -> bool:
        def hit(patterns):
            return any(re.search(p, text, re.IGNORECASE) for p in patterns)

        return hit(self.any_of) and not hit(self.none_of)


class BackdropRule(_Rule):
    """A number read from prices at the last close before the event."""

    dimension_id: str
    instrument: str
    measure: str = Field(pattern="^(level|change|volatility|drawdown)$")
    sessions: int = Field(default=1, ge=1, le=252)

    @model_validator(mode="after")
    def _window(self):
        if self.measure == "volatility" and self.sessions < 5:
            raise ValueError("volatility needs at least five sessions")
        return self


def news_known_at(event: NewsEvent, *, backfill: bool) -> datetime:
    """When a news record was knowable: first seen, or published if backfilled."""
    return event.published_at if backfill else max(event.published_at, event.fetched_at)


def facts_from_claims(
    claims: Iterable[Claim], rules: Iterable[ClaimRule], *, asof: datetime,
    min_confidence: float = 0.5,
) -> list[EventFact]:
    """Facts from claims known by ``asof``; a disputed fact is left out.

    An uncertain claim says nothing. When claims disagree on a value, the
    dimension stays unknown rather than being settled by a vote.
    """
    rules = list(rules)
    found: dict[str, dict] = {}
    for c in claims:
        if c.observed_at > asof or c.confidence < min_confidence \
                or c.polarity is ClaimPolarity.UNCERTAIN:
            continue
        for r in rules:
            if c.predicate != r.predicate or (r.subject and c.subject != r.subject):
                continue
            asserted = c.polarity is ClaimPolarity.ASSERTED
            if r.value_from == "object" and not asserted:
                continue
            value = asserted if r.value_from == "polarity" else c.object
            slot = found.setdefault(r.dimension_id, {})
            slot.setdefault(value, []).append(c)
    out = []
    for dim, by_value in sorted(found.items()):
        if len(by_value) != 1:
            continue
        value, support = next(iter(by_value.items()))
        out.append(EventFact(
            dimension_id=dim, value=value,
            known_at=min(c.observed_at for c in support),
            source_refs=tuple(sorted(c.claim_id for c in support))[:50]))
    return out


def facts_from_news(
    news: Iterable[NewsEvent], rules: Iterable[TextRule], *, asof: datetime,
    backfill: bool = False,
) -> list[EventFact]:
    """Flags raised by the wording of news known by ``asof``.

    Sentiment and severity are not used: a provider may have set them after
    seeing how the market moved.
    """
    rules = list(rules)
    first: dict[str, tuple[datetime, list[str]]] = {}
    for n in sorted(news, key=lambda n: (news_known_at(n, backfill=backfill), n.dedup_key)):
        t = news_known_at(n, backfill=backfill)
        if t > asof:
            continue
        for r in rules:
            if r.matches(f"{n.headline} {n.summary}"):
                first.setdefault(r.dimension_id, (t, []))[1].append(n.dedup_key)
    return [EventFact(dimension_id=d, value=True, known_at=t, source_refs=tuple(refs[:50]))
            for d, (t, refs) in sorted(first.items())]


def backdrop_facts(
    panel: PricePanel, rules: Iterable[BackdropRule], *, before: datetime,
) -> list[EventFact]:
    """Numbers from closes strictly before ``before``; missing history is skipped."""
    i = panel.last_before(before)
    out = []
    if i is None:
        return out
    for r in rules:
        need = 0 if r.measure == "level" else r.sessions
        if i - need < 0:
            continue
        px = panel.column(r.instrument)[i - need: i + 1]
        if r.measure == "level":
            value = px[-1]
        elif r.measure == "change":
            value = px[-1] / px[0] - 1
        elif r.measure == "drawdown":
            value = px[-1] / px.max() - 1
        else:
            value = float(np.std(np.diff(np.log(px)), ddof=1) * np.sqrt(252))
        out.append(EventFact(dimension_id=r.dimension_id, value=float(value),
                             known_at=panel.close_at[i],
                             source_refs=(f"{r.instrument}@{panel.sessions[i]}",)))
    return out


def check_event(schema: FactSchema, event: DecomposedEvent) -> None:
    """Raise unless every fact fits the schema's dimensions and value types."""
    dims = {d.dimension_id: d for d in schema.dimensions}
    for f in event.facts:
        d = dims.get(f.dimension_id)
        if d is None:
            raise ValueError(f"{event.event_id}: {f.dimension_id} is not in the fact schema")
        kind = {bool: "flag", str: "category", float: "number"}[type(f.value)]
        if kind != d.kind:
            raise ValueError(f"{event.event_id}: {f.dimension_id} must be a {d.kind}")
        if d.role == "backdrop" and event.status == "past" and f.known_at >= event.known_at:
            raise ValueError(
                f"{event.event_id}: backdrop {f.dimension_id} was not known before the event")
