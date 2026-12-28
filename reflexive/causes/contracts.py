"""Domain contracts for finding what causes big market moves.

Shapes and rules only; no data and no computation. The chain they describe:

    BigMove          a move far beyond the instrument's own normal day
    CauseList        the possible causes, written down before anything is checked
    CauseOccurrence  one time a cause happened, and when that was first known
    CauseReport      the check of the whole list against ordinary days
    CaseFile         one big move, what was known before it, and the story before it
    ForwardCount     what a confirmed cause says about a period still to come

Rules every record keeps:

* A cause must have been known before the move it is said to explain. What was
  published after the move, or carries no clock time, is ``too_late``.
* The list is checked as a whole. Every cause on it counts, so none can be
  dropped once results are seen; ``CauseList.digest`` says which list it was.
* "Not shown" is not "no effect". The report never says a cause does nothing.
* Nothing here is proof of cause, a signal or an order.
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONTRACT_VERSION = "rfa/causes/1"

_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,95}$")
_INSTRUMENT = re.compile(r"^[A-Z0-9][A-Z0-9.=^_-]{0,31}$")

CauseKind = Literal[
    "scheduled",  # its dates were fixed in advance, such as a central bank decision
    "news_topic",  # days on which the news was loud on a subject
]
Answer = Literal[
    "confirmed",  # passed after counting the whole list, and lately points the same way
    "not_shown",  # did not pass; it may still have an effect
    "not_enough_evidence",  # too few days of it to say anything
]
OrderMark = Literal["order_known", "order_unknown", "too_late"]


def _aware(value, field: str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(UTC)


def _slug(value: str, field: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase identifier")
    return value


def _symbol(value: str) -> str:
    if not isinstance(value, str) or not _INSTRUMENT.fullmatch(value):
        raise ValueError("instrument must be an upper-case instrument symbol")
    return value


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# -- big moves -------------------------------------------------------------


class BigMoveRule(_Frozen):
    """When a daily move is big: ``size`` times the instrument's own normal move.

    The normal move is the standard deviation of the ``window`` returns before
    it, so a calm bond and a wild coin are judged by their own past. A second
    hit within ``gap`` sessions belongs to the first.
    """

    size: float = Field(default=3.0, gt=0, le=20)
    window: int = Field(default=60, ge=2, le=1000)
    min_history: int = Field(default=40, ge=2)
    gap: int = Field(default=5, ge=0, le=60)

    @model_validator(mode="after")
    def _history(self):
        if self.min_history > self.window:
            raise ValueError("min_history cannot exceed window")
        return self


class BigMove(_Frozen):
    """One instrument, one session, one move beyond its rule."""

    instrument: str
    session: date
    previous_session: date
    change: float  # log return from the previous close
    multiple: float = Field(gt=0)  # its size in normal daily moves
    # How much of it came while the market was closed, and how much while it was
    # open. None when no opening price is known.
    closed_part: float | None = None
    open_part: float | None = None
    starts_move: bool

    _i = field_validator("instrument")(classmethod(lambda c, v: _symbol(v)))

    @model_validator(mode="after")
    def _shape(self):
        if self.previous_session >= self.session:
            raise ValueError("previous_session must be before session")
        if (self.closed_part is None) != (self.open_part is None):
            raise ValueError("a move has both parts or neither")
        if self.closed_part is not None and not math.isclose(
                self.closed_part + self.open_part, self.change, abs_tol=1e-9):
            raise ValueError("the two parts must add up to the move")
        return self


# -- causes ----------------------------------------------------------------


class Cause(_Frozen):
    """One possible cause: a rule for when it happens, not a story about it."""

    cause_id: str
    kind: CauseKind
    description: str = Field(min_length=10, max_length=500)
    source: str = Field(min_length=1, max_length=300)

    _c = field_validator("cause_id")(classmethod(lambda c, v: _slug(v, "cause_id")))


class CauseList(_Frozen):
    """The causes of one check, written down before any of them meets a price."""

    list_id: str
    version: int = Field(ge=1)
    written_at: datetime
    causes: tuple[Cause, ...] = Field(min_length=1, max_length=100)

    _l = field_validator("list_id")(classmethod(lambda c, v: _slug(v, "list_id")))
    _t = field_validator("written_at", mode="before")(
        classmethod(lambda c, v: _aware(v, "written_at")))

    @model_validator(mode="after")
    def _one_kind(self):
        ids = [c.cause_id for c in self.causes]
        if len(ids) != len(set(ids)):
            raise ValueError("a cause is listed twice")
        if len({c.kind for c in self.causes}) != 1:
            raise ValueError("a list holds one kind of cause, since each kind has its own check")
        return self

    @property
    def digest(self) -> str:
        body = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return sha256(body.encode()).hexdigest()


class CauseOccurrence(_Frozen):
    """One time a cause happened.

    ``day`` is its date on the market's own calendar. ``known_at`` is when the
    news itself was first out; a scheduled date may leave it empty, because the
    date was known long before.
    """

    cause_id: str
    day: date
    known_at: datetime | None = None
    set_in_advance: bool = False
    # ``live`` was recorded as it happened; ``backfill`` was collected later,
    # which can favour what turned out to matter.
    knowledge_basis: Literal["live", "backfill"] = "backfill"
    # A headline that reports a price move can't be its cause.
    reports_price_move: bool = False
    title: str = Field(default="", max_length=300)
    source_refs: tuple[str, ...] = Field(default=(), max_length=50)
    # What was expected and what came, both only if the forecast stood before it.
    forecast: float | None = None
    forecast_known_at: datetime | None = None
    actual: float | None = None

    _c = field_validator("cause_id")(classmethod(lambda c, v: _slug(v, "cause_id")))

    @field_validator("known_at", "forecast_known_at", mode="before")
    @classmethod
    def _times(cls, value, info):
        return None if value is None else _aware(value, info.field_name)

    @model_validator(mode="after")
    def _forecast(self):
        if self.forecast is not None:
            if self.forecast_known_at is None or self.known_at is None:
                raise ValueError("a forecast needs its own time and the time of the news")
            if self.forecast_known_at >= self.known_at:
                raise ValueError("a forecast must stand before the news it is about")
        return self

    @property
    def surprise(self) -> float | None:
        """What came minus what was expected, or None when that isn't known."""
        if self.forecast is None or self.actual is None:
            return None
        return self.actual - self.forecast


class TopicCounts(_Frozen):
    """How much was written about one subject, one count for each calendar day.

    None marks a missing day. The day is the date of the paper, which tells
    about the day before it at the latest.
    """

    cause_id: str
    first_day: date
    counts: tuple[float | None, ...] = Field(min_length=1, max_length=100_000)
    source_ref: str = Field(min_length=1, max_length=300)

    _c = field_validator("cause_id")(classmethod(lambda c, v: _slug(v, "cause_id")))

    @field_validator("counts")
    @classmethod
    def _positive(cls, value):
        if any(v is not None and v < 0 for v in value):
            raise ValueError("a count cannot be negative")
        return value


# -- the check -------------------------------------------------------------


class CauseCheckPolicy(_Frozen):
    """Every threshold of a check. Set before looking at results."""

    alpha: float = Field(default=0.05, gt=0, lt=1)  # after counting the whole list
    late_from: date = date(2020, 1, 1)  # from here on it must point the same way
    min_cause_days: int = Field(default=20, ge=1)
    # News topics only. Loud: beats all but ``loud_allow`` of the same weekdays
    # in the ``loud_weeks`` weeks before.
    loud_weeks: int = Field(default=52, ge=4, le=520)
    loud_allow: int = Field(default=2, ge=0)
    # Chance is measured by sliding a topic's history by at least ``slide_edge``
    # sessions, in steps of ``slide_step``.
    slide_edge: int = Field(default=60, ge=1)
    slide_step: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def _loud(self):
        if self.loud_allow >= self.loud_weeks:
            raise ValueError("loud_allow must be below loud_weeks")
        return self


class DayCounts(_Frozen):
    """Big moves on the days of a cause, beside what plain days would give."""

    cause_days: int = Field(ge=0)
    big_moves: int = Field(ge=0)
    usual: float = Field(ge=0)
    extra: float

    @property
    def times_as_likely(self) -> float | None:
        return self.big_moves / self.usual if self.usual > 0 else None


class MarketCounts(_Frozen):
    """One instrument's share. Shown, never tested."""

    instrument: str
    counts: DayCounts
    up: int = Field(ge=0)

    _i = field_validator("instrument")(classmethod(lambda c, v: _symbol(v)))


class CauseResult(_Frozen):
    cause_id: str
    answer: Answer
    p_value: float = Field(ge=0, le=1)
    p_adjusted: float = Field(ge=0, le=1)  # Holm, over the whole list
    all_days: DayCounts
    late_days: DayCounts
    days_shared: int = Field(ge=0)  # set aside: another listed cause fell on them
    by_market: tuple[MarketCounts, ...] = ()

    _c = field_validator("cause_id")(classmethod(lambda c, v: _slug(v, "cause_id")))


class CauseReport(_Frozen):
    """The answer for a whole list of causes."""

    contract_version: Literal["rfa/causes/1"] = CONTRACT_VERSION
    cause_list: CauseList
    cause_list_sha256: str
    rule: BigMoveRule
    policy: CauseCheckPolicy
    data_kind: Literal["real", "synthetic"]
    instruments: tuple[str, ...] = Field(min_length=1)
    calendar_of: str
    first_session: date
    last_session: date
    sessions: int = Field(ge=1)
    big_move_sessions: int = Field(ge=0)
    results: tuple[CauseResult, ...]
    causal_proof_established: Literal[False] = False
    live_effect: Literal[False] = False

    @model_validator(mode="after")
    def _honest(self):
        if self.cause_list_sha256 != self.cause_list.digest:
            raise ValueError("the report names another cause list")
        if [r.cause_id for r in self.results] != [c.cause_id for c in self.cause_list.causes]:
            raise ValueError("every listed cause needs its result, in the order of the list")
        for r in self.results:
            if r.answer == "confirmed" and (
                    r.p_adjusted > self.policy.alpha or r.late_days.extra <= 0):
                raise ValueError(f"{r.cause_id} is confirmed without passing the check")
        return self

    def result(self, cause_id: str) -> CauseResult:
        for r in self.results:
            if r.cause_id == cause_id:
                return r
        raise ValueError(f"{cause_id} is not on this list")


# -- one big move, traced back ---------------------------------------------


class SessionClock(_Frozen):
    """When the session of a big move opened and closed, and the close before it."""

    previous_close_at: datetime
    open_at: datetime | None = None
    close_at: datetime

    @field_validator("previous_close_at", "open_at", "close_at", mode="before")
    @classmethod
    def _times(cls, value, info):
        return None if value is None else _aware(value, info.field_name)

    @model_validator(mode="after")
    def _order(self):
        opened = self.open_at or self.close_at
        if not self.previous_close_at < opened <= self.close_at:
            raise ValueError("a session opens after the close before it and before its own")
        return self


class TracedOccurrence(_Frozen):
    occurrence: CauseOccurrence
    order: OrderMark
    # What the check of its list says. None: it was never checked.
    answer: Answer | None = None


class PriorStory(_Frozen):
    """What the market believed before the move, as last read before it."""

    subject: str = Field(min_length=1, max_length=128)
    asof: datetime
    lean: float | None = None  # log-odds of public belief; above 0 leans towards it
    market_odds: float | None = Field(default=None, ge=0, le=1)
    attention: float = Field(ge=0)

    _t = field_validator("asof", mode="before")(classmethod(lambda c, v: _aware(v, "asof")))


class CaseFile(_Frozen):
    """One big move and what was known before it. Context, not an explanation."""

    contract_version: Literal["rfa/causes/1"] = CONTRACT_VERSION
    move: BigMove
    clock: SessionClock
    traced: tuple[TracedOccurrence, ...] = ()
    stories: tuple[PriorStory, ...] = ()
    causal_proof_established: Literal[False] = False

    @model_validator(mode="after")
    def _before(self):
        if any(s.asof > self.clock.previous_close_at for s in self.stories):
            raise ValueError("a story must be read before the move began")
        return self

    @property
    def could_have_caused_it(self) -> tuple[TracedOccurrence, ...]:
        return tuple(t for t in self.traced if t.order == "order_known")


# -- looking forward -------------------------------------------------------


class ForwardCount(_Frozen):
    """What a confirmed cause says about dates still to come.

    ``least`` big moves on ``dates`` coming days of the cause would happen at
    most ``chance`` of the time if the cause did nothing.
    """

    cause_id: str
    from_day: date
    to_day: date
    dates: int = Field(ge=1)
    least: int = Field(ge=1)
    usual_rate: float = Field(gt=0, lt=1)
    chance: float = Field(gt=0, lt=1)
    report_sha256: str

    @model_validator(mode="after")
    def _shape(self):
        if self.from_day >= self.to_day or self.least > self.dates:
            raise ValueError("a forward count needs a period and a reachable number")
        return self


__all__ = [
    "CONTRACT_VERSION",
    "BigMove",
    "BigMoveRule",
    "CaseFile",
    "Cause",
    "CauseCheckPolicy",
    "CauseList",
    "CauseOccurrence",
    "CauseReport",
    "CauseResult",
    "DayCounts",
    "ForwardCount",
    "MarketCounts",
    "PriorStory",
    "SessionClock",
    "TopicCounts",
    "TracedOccurrence",
]
