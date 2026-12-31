"""Contracts for the impact curve: how the effect of a kind of event grows and fades.

Shapes and rules only. The chain they describe:

    ImpactKind[]        which facts make an event one of this kind, fixed in advance
    CurvePolicy         every setting, fixed before a return is looked at
    ImpactCurveReport   for each kind: the path by day, its fastest day, its peak, what is
                        left at the end, and the gain on events not seen when choosing

Rules every record keeps:

* A kind is defined by facts known at the time. Whether an effect turned out to last is a
  result, never part of a kind. A rule that takes effect is an event of its own kind, on
  the day it was adopted.
* The curve describes the past. Only ``EdgeCheck`` says whether acting on it paid, on
  events that were not used to choose when to act, after costs and after counting every
  kind on the list.
* Analysis only: no tilt, no orders.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field, field_validator, model_validator

from .contracts import FactValue, _Frozen, _slug, _symbol

CURVE_VERSION = "rfa/impact-curve/1"

Course = Literal[
    "no_clear_effect",  # chance alone gives a peak this large often enough
    "lasts",  # still there on the last day measured
    "fades",  # clear at its peak, half or more gone by the last day
    "undecided",  # clear at its peak, but the days measured don't say which
]
CurveAnswer = Literal[
    "too_few_events",
    "cannot_be_separated",  # its days are nearly always the days of another kind
    "no_edge",
    "edge",
]


class ImpactKind(_Frozen):
    """One kind of event, as the facts an event must have."""

    kind_id: str
    description: str = Field(min_length=1, max_length=500)
    # ``lasting_rule``: a law, tariff or treaty that takes effect. ``one_off``: the rest,
    # the announcement or threat of such a rule included.
    nature: Literal["one_off", "lasting_rule"]
    facts: dict[str, FactValue] = Field(min_length=1, max_length=50)

    _k = field_validator("kind_id")(classmethod(lambda c, v: _slug(v, "kind_id")))

    @field_validator("facts")
    @classmethod
    def _ids(cls, value):
        return {_slug(k, "facts"): v for k, v in value.items()}


class CurvePolicy(_Frozen):
    """Every setting of a measurement. Set before looking at outcomes."""

    # Days after the news that are measured. Day 0 is the first close you could trade at.
    last_day: int = Field(default=20, ge=5, le=120)
    # Fewest days in the fastest stretch: one day of an average over few events is noise.
    shortest: int = Field(default=3, ge=1, le=20)
    # Earlier events, with all their days over, before the next one is taken.
    least_past: int = Field(default=10, ge=5, le=500)
    # Events that must then be left to judge it on.
    least_taken: int = Field(default=20, ge=5, le=5000)
    shrink_events: float = Field(default=10.0, ge=0)
    # For each purchase and each sale, the hedge included.
    cost_bps: float = Field(default=5.0, ge=0, le=500)
    # The old way, shown next to the measured one.
    fixed_hold: int = Field(default=5, ge=1, le=120)
    beta_window: int = Field(default=120, ge=20, le=750)
    # News this close to a session's close counts for the next session.
    min_notice_minutes: int = Field(default=30, ge=0, le=390)
    n_slides: int = Field(default=999, ge=99, le=20_000)
    # Slides shorter than this would leave events on nearly the same days.
    min_slide: int = Field(default=60, ge=1, le=1000)
    alpha: float = Field(default=0.05, gt=0, lt=1)
    seed: int = 0

    @model_validator(mode="after")
    def _fits(self):
        if self.shortest > self.last_day or self.fixed_hold > self.last_day:
            raise ValueError("a stretch and the fixed hold must fit in the days measured")
        return self


class FastStretch(_Frozen):
    """Days over which the effect changes fastest for their number.

    In from the close of the day before ``from_day`` to the close of ``to_day``.
    """

    from_day: int = Field(ge=1)
    to_day: int = Field(ge=1)
    # 1 when the shared path rises over it, -1 when it falls.
    way: Literal[1, -1]

    @model_validator(mode="after")
    def _order(self):
        if self.to_day < self.from_day:
            raise ValueError("a stretch ends after it starts")
        return self


class ImpactCurve(_Frozen):
    """One path in time shared by all markets.

    Levels are in normal daily moves beyond what the broad market explains.
    """

    # Positive follows the path, negative goes against it. Squares add up to 1.
    sizes: dict[str, float]
    # Change on each day, day 0 first, and the running total.
    daily: tuple[float, ...]
    level: tuple[float, ...]
    # Share of all daily changes that the one path explains; 1 is exact proportion.
    in_step: float = Field(ge=0, le=1)
    fastest_day: int = Field(ge=0)
    peak_day: int = Field(ge=0)
    # Level on the last day as a share of the peak; below 0 it went past the start.
    left_at_end: float = Field(le=1.0 + 1e-9)
    half_gone_day: int | None = None
    stretch: FastStretch
    course: Course
    # How often the same calendar on other dates gives as much. ``chance_peak`` counts
    # every kind on the list; the others are for this kind alone.
    chance_peak: float = Field(ge=0, le=1)
    chance_end: float = Field(ge=0, le=1)
    chance_stretch: float = Field(ge=0, le=1)
    chance_in_step: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _aligned(self):
        if len(self.daily) != len(self.level):
            raise ValueError("one level for each day")
        if max(self.fastest_day, self.peak_day, self.stretch.to_day) >= len(self.daily):
            raise ValueError("a day outside the days measured")
        return self


class EventTaken(_Frozen):
    """One event, with a stretch and markets chosen from the events before it."""

    session: date
    stretch: FastStretch
    # For one unit held in all markets together, the hedge on top.
    expected: float
    cost: float = Field(ge=0)
    entered: bool
    net: float  # 0 when the expected gain didn't cover the cost
    fixed_net: float  # the same markets for ``fixed_hold`` sessions from day 0

    @model_validator(mode="after")
    def _stayed_out(self):
        if not self.entered and self.net != 0:
            raise ValueError("an event that wasn't entered gains nothing")
        return self


class EdgeCheck(_Frozen):
    """Did acting on the stretch pay, on events not used to choose it?"""

    n: int = Field(ge=0)
    n_entered: int = Field(ge=0)
    mean_net: float
    mean_fixed_net: float
    p_value: float = Field(ge=0, le=1)
    p_adjusted: float = Field(ge=0, le=1)  # counting every kind on the list


class KindResult(_Frozen):
    kind_id: str
    answer: CurveAnswer
    n_events: int = Field(ge=0)  # separate sessions inside the prices
    # Events with another event of any listed kind within the days measured.
    n_overlapping: int = Field(ge=0)
    n_backfilled: int = Field(ge=0)
    curve: ImpactCurve | None = None
    edge: EdgeCheck | None = None
    taken: tuple[EventTaken, ...] = ()

    @model_validator(mode="after")
    def _honest(self):
        if (self.answer in ("no_edge", "edge")) != (self.edge is not None):
            raise ValueError("an edge is judged with, and only with, enough events")
        if self.answer == "edge" and (self.edge.mean_net <= 0 or self.curve is None):
            raise ValueError("an edge needs a gain after costs and a curve")
        return self


class ImpactCurveReport(_Frozen):
    contract_version: Literal["rfa/impact-curve/1"] = CURVE_VERSION
    kinds: tuple[ImpactKind, ...] = Field(min_length=1, max_length=50)
    policy: CurvePolicy
    data_kind: Literal["real", "synthetic"]
    broad_market: str
    instruments: tuple[str, ...] = Field(min_length=1)
    first_session: date
    last_session: date
    results: tuple[KindResult, ...]
    notes: tuple[str, ...] = ()
    status: Literal["analysis_only"] = "analysis_only"
    live_effect: Literal[False] = False

    _b = field_validator("broad_market")(classmethod(lambda c, v: _symbol(v)))

    @model_validator(mode="after")
    def _whole_list(self):
        if [r.kind_id for r in self.results] != [k.kind_id for k in self.kinds]:
            raise ValueError("one result for each kind, in the order of the list")
        for r in self.results:
            if r.answer == "edge" and r.edge.p_adjusted > self.policy.alpha:
                raise ValueError("an edge must pass the test")
        return self


__all__ = [
    "CURVE_VERSION",
    "Course",
    "CurveAnswer",
    "CurvePolicy",
    "EdgeCheck",
    "EventTaken",
    "FastStretch",
    "ImpactCurve",
    "ImpactCurveReport",
    "ImpactKind",
    "KindResult",
]
