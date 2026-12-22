"""Domain contracts for event decomposition and historical analogs.

Shapes and rules only; no data and no computation. The chain they describe:

    FactSchema          which single facts an event is broken into
    DecomposedEvent     one event (past or possible) as a set of those facts
    StudyBoundary       the limits a person sets on what counts as the same event
    EventStudy          the answer: matched past events, impact over time, the
                        boundary history supports, outcomes for the book, picks

Rules every record keeps:

* A fact carries the time it was known. A past event may hold observed facts
  only, none of them known after the event itself. A possible event may also
  hold ``assumed`` facts, which are the scenario being studied.
* A market's reaction to an event is an outcome, never a fact of the event.
  ``backdrop`` facts describe the world just before it.
* Outcomes are conditional on the event happening. Nothing here says how
  likely the event is; that is ``ImpliedProbability`` or ``BeliefState``.
* Picks are analysis only: no tilt, no orders. Turning one into a weight still
  goes through ``AllocationImplication`` and its promotion gate.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_VERSION = "rfa/event-analogs/1"

_ID = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,127}$")
_INSTRUMENT = re.compile(r"^[A-Z0-9][A-Z0-9.=^_-]{0,31}$")

FactValue = bool | str | float
Anchor = Literal["before_event", "after_event"]
StudyStatus = Literal[
    "no_close_analog",  # no past event is close enough to say anything
    "too_few_episodes",  # some are, but too few separate ones for a range
    "range_only",  # an outcome range, but no direction worth acting on
    "direction_supported",  # at least one instrument passed every check
]


def _aware(value, field: str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(UTC)


def _slug(value: str, field: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase slug")
    return value


def _symbol(value: str) -> str:
    if not isinstance(value, str) or not _INSTRUMENT.fullmatch(value):
        raise ValueError("instrument must be an upper-case instrument symbol")
    return value


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# -- facts and events ------------------------------------------------------


class FactDimension(_Frozen):
    """One axis of the fact space, e.g. ``actor.fed`` or ``backdrop.vix``."""

    dimension_id: str
    role: Literal["event", "backdrop"]
    kind: Literal["flag", "category", "number"]
    description: str = Field(min_length=1, max_length=500)
    # Numbers only: the difference at which two values count as half alike.
    scale: float | None = Field(default=None, gt=0)
    # Flags only: whether a missing flag means "not so" or "not known".
    absent_means: Literal["unknown", "false"] = "unknown"

    _d = field_validator("dimension_id")(classmethod(lambda c, v: _slug(v, "dimension_id")))

    @model_validator(mode="after")
    def _shape(self):
        if (self.kind == "number") != (self.scale is not None):
            raise ValueError("a number needs a scale, and only a number has one")
        if self.absent_means == "false" and self.kind != "flag":
            raise ValueError("only a flag can be false when absent")
        return self


class FactSchema(_Frozen):
    """The versioned list of facts an event is broken into."""

    schema_id: str
    version: int = Field(ge=1)
    dimensions: tuple[FactDimension, ...] = Field(min_length=1, max_length=2000)

    _s = field_validator("schema_id")(classmethod(lambda c, v: _slug(v, "schema_id")))

    @model_validator(mode="after")
    def _unique(self):
        ids = [d.dimension_id for d in self.dimensions]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate fact dimension")
        if not any(d.role == "event" for d in self.dimensions):
            raise ValueError("a fact schema needs at least one event dimension")
        return self


class EventFact(_Frozen):
    """One single fact about an event, with when it was known."""

    dimension_id: str
    value: FactValue
    known_at: datetime
    basis: Literal["observed", "assumed"] = "observed"
    source_refs: tuple[str, ...] = Field(default=(), max_length=50)

    _d = field_validator("dimension_id")(classmethod(lambda c, v: _slug(v, "dimension_id")))
    _t = field_validator("known_at", mode="before")(
        classmethod(lambda c, v: _aware(v, "known_at")))


class DecomposedEvent(_Frozen):
    """An event as a set of single facts.

    ``known_at`` is when a past event was first known, or the study cutoff for
    a possible one. ``knowledge_basis`` says how that time was established:
    ``first_seen`` is a live record; ``backfill`` is a record collected later
    and dated by its publication time, which can carry hindsight.
    """

    event_id: str
    title: str = Field(min_length=1, max_length=300)
    status: Literal["past", "possible"]
    known_at: datetime
    facts: tuple[EventFact, ...] = Field(min_length=1, max_length=2000)
    knowledge_basis: Literal["first_seen", "backfill"] = "first_seen"

    _e = field_validator("event_id")(classmethod(lambda c, v: _slug(v, "event_id")))
    _t = field_validator("known_at", mode="before")(
        classmethod(lambda c, v: _aware(v, "known_at")))

    @model_validator(mode="after")
    def _facts(self):
        ids = [f.dimension_id for f in self.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("one value per fact dimension")
        if any(f.known_at > self.known_at for f in self.facts):
            raise ValueError("a fact cannot be known after the event's own time")
        if self.status == "past" and any(f.basis == "assumed" for f in self.facts):
            raise ValueError("a past event holds observed facts only")
        return self


class NumberLimit(_Frozen):
    dimension_id: str
    low: float
    high: float

    @model_validator(mode="after")
    def _order(self):
        if self.low > self.high:
            raise ValueError("low must not exceed high")
        return self


class StudyBoundary(_Frozen):
    """Limits a person sets on what counts as the same kind of event.

    ``must_share`` facts have to match exactly, ``must_not_have`` flags must be
    absent, and ``limits`` bound a number. Similarity then ranks what is left.
    """

    must_share: tuple[str, ...] = Field(default=(), max_length=50)
    must_not_have: tuple[str, ...] = Field(default=(), max_length=50)
    limits: tuple[NumberLimit, ...] = Field(default=(), max_length=50)
    not_before: datetime | None = None

    @field_validator("not_before", mode="before")
    @classmethod
    def _t(cls, value):
        return None if value is None else _aware(value, "not_before")


class StudyPolicy(_Frozen):
    """Every threshold of a study. Set before looking at outcomes."""

    horizons: tuple[int, ...] = (1, 2, 3, 5, 10)
    decision_horizon: int = 5
    anchor: Anchor = "before_event"
    # An analog must be at least this alike (0 to 1) ...
    min_similarity: float = Field(default=0.5, gt=0, le=1)
    # ... judged on at least this share of the studied event's facts.
    min_coverage: float = Field(default=0.6, gt=0, le=1)
    event_weight: float = Field(default=0.7, gt=0, le=1)
    max_analogs: int = Field(default=40, ge=2, le=500)
    # Nine separate episodes is the least that supports an 80% range.
    min_episodes: int = Field(default=9, ge=9, le=500)
    range_level: float = Field(default=0.8, gt=0, lt=1)
    # The mean effect is pulled towards normal as if by this many ordinary
    # windows, so a handful of episodes cannot make a large forecast.
    shrink_episodes: float = Field(default=10.0, ge=0)
    alpha: float = Field(default=0.05, gt=0, lt=1)
    lean_alpha: float = Field(default=0.10, gt=0, lt=1)
    min_scored: int = Field(default=20, ge=5)
    n_placebo: int = Field(default=2000, ge=99, le=100_000)
    seed: int = 0

    @model_validator(mode="after")
    def _horizons(self):
        h = self.horizons
        if not h or list(h) != sorted(set(h)) or h[0] < 1 or h[-1] > 252:
            raise ValueError("horizons must be increasing sessions between 1 and 252")
        if self.decision_horizon not in h:
            raise ValueError("decision_horizon must be one of the horizons")
        if self.min_episodes + 1 < 2 / (1 - self.range_level) - 1e-9:
            raise ValueError("too few episodes to support this range level")
        return self

    @property
    def max_horizon(self) -> int:
        return self.horizons[-1]


# -- the study -------------------------------------------------------------


class AnalogMatch(_Frozen):
    """A past event close enough to the studied one, and what followed it.

    What followed is shown for every match, however few there are. It is a
    record of single cases; only ``ImpactPath`` and ``BookOutcome`` claim a
    range, and they need enough separate episodes.
    """

    event_id: str
    title: str
    known_at: datetime
    similarity: float = Field(ge=0, le=1)
    coverage: float = Field(ge=0, le=1)
    shared_facts: tuple[str, ...]
    differing_facts: tuple[str, ...]
    # Flags it had that the studied event does not mention.
    extra_facts: tuple[str, ...] = ()
    # Its window overlaps a closer match, so it adds no separate evidence.
    overlaps_with: str | None = None
    # Return by instrument, one value per policy horizon, and today's book
    # held through the same sessions, at the decision horizon.
    returns: dict[str, tuple[float, ...]] = Field(default_factory=dict)
    book_return: float | None = None


class ImpactPoint(_Frozen):
    """One instrument, one horizon, over the separate matched episodes."""

    horizon: int = Field(ge=1)
    n: int = Field(ge=1)
    n_down: int = Field(ge=0)
    mean: float
    median: float
    low: float
    high: float
    # Share of new cases the low-high range should hold if the next event is
    # like the matched ones.
    range_level: float = Field(ge=0, lt=1)
    normal_mean: float
    # Middle 90% of the mean over random dates from the same period.
    placebo_low: float
    placebo_high: float

    @property
    def unusual(self) -> bool:
        return not self.placebo_low <= self.mean <= self.placebo_high


class ImpactPath(_Frozen):
    """How the effect on one instrument developed over time."""

    instrument: str
    points: tuple[ImpactPoint, ...] = Field(min_length=1)
    # Last horizon at which the mean is outside the placebo band, if any. Read
    # one horizon at a time, so it describes; ``p_adjusted`` is the test.
    unusual_until: int | None = None
    # Average size of the move against ordinary windows (1 = ordinary).
    move_size_ratio: float = Field(ge=0)
    p_value: float = Field(ge=0, le=1)
    p_adjusted: float = Field(ge=0, le=1)

    _i = field_validator("instrument")(classmethod(lambda c, v: _symbol(v)))


class FactSupport(_Frozen):
    """How far the matched events speak to one fact of the studied event."""

    dimension_id: str
    value: FactValue
    support: Literal["covered", "partly", "never_seen"]
    share: float = Field(ge=0, le=1)
    analog_low: float | None = None
    analog_high: float | None = None


class FactInfluence(_Frozen):
    """What changes when one fact is left out and the match is redone."""

    dimension_id: str
    episodes_without: int = Field(ge=0)
    book_median_without: float | None = None
    book_median_change: float | None = None


class SupportedBoundary(_Frozen):
    """Where history speaks to this event, and where it stops."""

    defining_facts: tuple[str, ...]  # shared by nearly every matched event
    facts: tuple[FactSupport, ...]
    uncovered_facts: tuple[str, ...]  # no matched event had them
    # How long the effect lasted, over instruments that pass the adjusted test.
    unusual_until_session: int | None = None
    influence: tuple[FactInfluence, ...] = ()


class OutcomeCase(_Frozen):
    event_id: str
    book_return: float


class BookOutcome(_Frozen):
    """The whole book across the matched episodes, keeping assets together."""

    horizon: int = Field(ge=1)
    book_value: float = Field(gt=0)
    currency: str
    n: int = Field(ge=1)
    n_down: int = Field(ge=0)
    low: float
    median: float
    high: float
    range_level: float = Field(ge=0, lt=1)
    normal_median: float
    worst: OutcomeCase
    best: OutcomeCase


class HistoryCheck(_Frozen):
    """The same method replayed on past events, each using only its own past."""

    n_events: int = Field(ge=0)
    n_answered: int = Field(ge=0)
    n_scored: int = Field(ge=0)  # answered and not overlapping each other
    range_level: float
    range_hit_rate: float | None = None
    # 1 minus the ratio of losses against "a normal window"; above 0 is better.
    range_skill: float | None = None
    direction_skill: float | None = None
    direction_p_value: float = Field(default=1.0, ge=0, le=1)
    passed: bool = False


class Pick(_Frozen):
    """A research view on one instrument if the event happens."""

    instrument: str
    held: bool
    view: Literal["favor", "avoid", "lean_up", "lean_down", "no_view"]
    expected_excess: float  # shrunk mean over a normal window
    score: float  # expected_excess in units of a normal window's spread
    reasons: tuple[str, ...]
    conditional_on_event: Literal[True] = True
    status: Literal["analysis_only"] = "analysis_only"
    tilt_pct: Literal[0] = 0
    broker_execution_allowed: Literal[False] = False

    _i = field_validator("instrument")(classmethod(lambda c, v: _symbol(v)))


class EventStudy(_Frozen):
    """The full answer for one studied event."""

    contract_version: Literal["rfa/event-analogs/1"] = CONTRACT_VERSION
    event: DecomposedEvent
    fact_schema_ref: str
    asof: datetime
    prices_through: datetime
    policy: StudyPolicy
    boundary: StudyBoundary
    data_kind: Literal["real", "synthetic"]
    status: StudyStatus
    n_library: int = Field(ge=0)
    n_mature: int = Field(ge=0)
    n_episodes: int = Field(ge=0)
    n_backfilled: int = Field(ge=0)
    matches: tuple[AnalogMatch, ...] = ()
    impacts: tuple[ImpactPath, ...] = ()
    supported: SupportedBoundary | None = None
    book: BookOutcome | None = None
    history_check: HistoryCheck | None = None
    picks: tuple[Pick, ...] = ()
    notes: tuple[str, ...] = ()
    live_effect: Literal[False] = False

    @model_validator(mode="after")
    def _honest(self):
        thin = self.status in ("no_close_analog", "too_few_episodes")
        if thin and (self.impacts or self.book or self.picks):
            raise ValueError("no range, book outcome or view without enough episodes")
        strong = any(p.view in ("favor", "avoid") for p in self.picks)
        if strong != (self.status == "direction_supported"):
            raise ValueError("favor and avoid need, and define, a supported direction")
        if strong and not (self.history_check and self.history_check.passed):
            raise ValueError("favor and avoid need a passed history check")
        return self


def finite(value: float) -> float:
    """A plain float, refusing NaN and infinity."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("non-finite value")
    return value


__all__ = [
    "CONTRACT_VERSION",
    "AnalogMatch",
    "BookOutcome",
    "DecomposedEvent",
    "EventFact",
    "EventStudy",
    "FactDimension",
    "FactInfluence",
    "FactSchema",
    "FactSupport",
    "HistoryCheck",
    "ImpactPath",
    "ImpactPoint",
    "NumberLimit",
    "OutcomeCase",
    "Pick",
    "StudyBoundary",
    "StudyPolicy",
    "SupportedBoundary",
]
