"""Phase 0 of the public-belief track (#101, #107): a resolvable hypothesis registry.

A hypothesis is admitted only when its outcome can be scored mechanically
from one named resolution source, it maps to at least one factor, and its
statement avoids hedged wording that would let the outcome be argued after
the fact. A cohort of hypotheses is frozen by an independent human reviewer
before any of them can be observed to resolve; a frozen cohort cannot be
amended, and later hypotheses go into a successor cohort with a new protocol
version (decision record RFA-PUBLIC-BELIEF-DECISIONS-1, item 4).

Resolution uses the source's *first release* only, published after the
outcome window closed and no later than the deadline. Later revisions, edits
and other sources cannot change a resolution; conflicting first releases
void the hypothesis instead of picking one.

This module seeds no hypotheses. The reviewed cohort is the maintainer's to
write, and freezing it needs a reviewer who owns none of its hypotheses.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .approvals import ApproverPolicy, _norm

# Version 1 has no day on a rule or a release. Cohorts frozen under it keep it, and their hashes.
SCHEMA_VERSION = "rfa/public-belief-hypothesis/2"
UNDATED_SCHEMA = "rfa/public-belief-hypothesis/1"

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,95}$")
# Wording that makes an outcome arguable rather than scoreable.
VAGUE_TERMS = frozenset(
    {
        "approximately",
        "could",
        "eventually",
        "likely",
        "maybe",
        "might",
        "possibly",
        "probably",
        "roughly",
        "significant",
        "significantly",
        "soon",
        "substantial",
        "substantially",
        "unlikely",
    }
)
_WORDS = re.compile(r"[a-z]+")


def _body(model: BaseModel) -> dict:
    """What is hashed. An absent ``for_period`` is left out, so version 1 hashes don't change."""
    return _without_period(model.model_dump(mode="json"))


def _without_period(obj):
    if not isinstance(obj, dict):
        return obj
    return {
        k: _without_period(v)
        for k, v in obj.items()
        if not (k == "for_period" and v is None)
    }


def _digest(obj) -> str:
    body = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(body.encode()).hexdigest()


def _utc(value, field: str):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(UTC)


def _slug(value, field: str) -> str:
    if not isinstance(value, str) or not _SLUG.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase identifier")
    return value


class ResolutionRule(BaseModel):
    """How one source's first release scores the hypothesis true or false."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    observable: str
    kind: Literal["threshold", "occurs"]
    comparator: Literal[">", ">=", "<", "<="] | None = None
    threshold: float | None = None
    window_end: datetime  # the outcome refers to the period ending here
    resolve_by: datetime  # the source must publish its first release by then
    for_period: str | None = None  # the day or period the figure must be for

    @field_validator("source_id", "observable")
    @classmethod
    def _ids(cls, value, info):
        return _slug(value, info.field_name)

    @field_validator("for_period")
    @classmethod
    def _period(cls, value):
        return None if value is None else _slug(value, "for_period")

    @field_validator("window_end", "resolve_by", mode="before")
    @classmethod
    def _times(cls, value, info):
        return _utc(value, info.field_name)

    @model_validator(mode="after")
    def _shape(self):
        if self.kind == "threshold":
            if self.comparator is None or self.threshold is None:
                raise ValueError("a threshold rule needs a comparator and a threshold")
            if not math.isfinite(self.threshold):
                raise ValueError("threshold must be finite")
        elif self.comparator is not None or self.threshold is not None:
            raise ValueError("an occurs rule takes no comparator or threshold")
        if self.resolve_by <= self.window_end:
            raise ValueError("resolve_by must be after window_end")
        return self

    def outcome(self, value: float | bool) -> bool:
        if self.kind == "occurs":
            if not isinstance(value, bool):
                raise TypeError("an occurs rule resolves from a true/false release")
            return value
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError("a threshold rule resolves from a numeric release")
        if not math.isfinite(value):
            raise ValueError("released value must be finite")
        return {
            ">": value > self.threshold,
            ">=": value >= self.threshold,
            "<": value < self.threshold,
            "<=": value <= self.threshold,
        }[self.comparator]


class FactorMapping(BaseModel):
    """Which factor the hypothesis bears on, in which direction, under which mapping version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    factor: str
    direction: Literal[1, -1]
    mapping_version: str = Field(min_length=1, max_length=32)
    instrument: str | None = None

    @field_validator("factor")
    @classmethod
    def _factor(cls, value):
        return _slug(value, "factor")


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    hypothesis_id: str
    version: int = Field(ge=1)
    statement: str = Field(min_length=20, max_length=500)
    resolution: ResolutionRule
    factors: tuple[FactorMapping, ...] = Field(min_length=1)
    owner: str = Field(min_length=1, max_length=128)
    created_at: datetime
    protocol_version: str = Field(min_length=1, max_length=32)

    @field_validator("hypothesis_id")
    @classmethod
    def _hid(cls, value):
        return _slug(value, "hypothesis_id")

    @field_validator("created_at", mode="before")
    @classmethod
    def _created(cls, value):
        return _utc(value, "created_at")

    @field_validator("statement")
    @classmethod
    def _precise(cls, value):
        vague = sorted(set(_WORDS.findall(value.lower())) & VAGUE_TERMS)
        if vague:
            raise ValueError(f"statement uses vague wording: {', '.join(vague)}")
        return value

    @model_validator(mode="after")
    def _consistent(self):
        if self.schema_version not in (SCHEMA_VERSION, UNDATED_SCHEMA):
            raise ValueError(f"unsupported hypothesis schema {self.schema_version!r}")
        dated = self.resolution.for_period is not None
        if dated != (self.schema_version == SCHEMA_VERSION):
            raise ValueError(
                "a rule must name the day or period its figure is for"
                if not dated
                else "version 1 rules have no for_period"
            )
        if self.created_at >= self.resolution.window_end:
            raise ValueError(
                "a hypothesis must be registered before its outcome window ends"
            )
        factors = [f.factor for f in self.factors]
        if len(set(factors)) != len(factors):
            raise ValueError("a factor is mapped twice")
        return self

    @property
    def digest(self) -> str:
        return _digest(_body(self))


# -- resolution ----------------------------------------------------------------


class ResolutionObservation(BaseModel):
    """One release by a resolution source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    observable: str
    published_at: datetime
    value: float | bool
    revision: int = Field(default=0, ge=0)  # 0 is the first release
    for_period: str | None = None  # the day or period this figure is for

    @field_validator("published_at", mode="before")
    @classmethod
    def _published(cls, value):
        return _utc(value, "published_at")


class Resolution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hypothesis_id: str
    hypothesis_sha256: str
    status: Literal["true", "false", "pending", "void"]
    reason: str
    observation_sha256: str | None = None


def resolve(
    hypothesis: Hypothesis,
    observations: Iterable[ResolutionObservation],
    *,
    asof: datetime | str,
) -> Resolution:
    """Score a hypothesis from what had been published by ``asof``.

    Deterministic: the same hypothesis, releases and cutoff always give the
    same answer, whatever order the releases come in.
    """
    asof = _utc(asof, "asof")
    rule = hypothesis.resolution
    eligible = [
        o
        for o in observations
        if o.source_id == rule.source_id
        and o.observable == rule.observable
        and o.revision == 0
        and rule.for_period in (None, o.for_period)
        and rule.window_end < o.published_at <= min(rule.resolve_by, asof)
    ]

    def result(status, reason, obs=None):
        return Resolution(
            hypothesis_id=hypothesis.hypothesis_id,
            hypothesis_sha256=hypothesis.digest,
            status=status,
            reason=reason,
            observation_sha256=None
            if obs is None
            else _digest(_body(obs)),
        )

    if not eligible:
        if asof < rule.resolve_by:
            return result("pending", "no_first_release_yet")
        return result("void", "no_first_release_by_deadline")
    first_time = min(o.published_at for o in eligible)
    first = [o for o in eligible if o.published_at == first_time]
    if len({(isinstance(o.value, bool), o.value) for o in first}) > 1:  # 0 and -0 agree
        return result("void", "conflicting_first_release")
    try:
        outcome = rule.outcome(first[0].value)
    except (TypeError, ValueError):
        return result("void", "release_does_not_fit_rule", first[0])
    return result("true" if outcome else "false", "first_release", first[0])


# -- cohorts -------------------------------------------------------------------


def _overlap_key(h: Hypothesis):
    r = h.resolution
    return (r.source_id, r.observable, r.window_end, r.kind)


class HypothesisCohort(BaseModel):
    """Candidate hypotheses under one protocol version, not yet frozen."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_version: str = Field(min_length=1, max_length=32)
    hypotheses: tuple[Hypothesis, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _admissible(self):
        ids = [h.hypothesis_id for h in self.hypotheses]
        if len(set(ids)) != len(ids):
            raise ValueError("a hypothesis id appears twice in the cohort")
        for h in self.hypotheses:
            if h.protocol_version != self.protocol_version:
                raise ValueError(
                    f"{h.hypothesis_id} belongs to another protocol version"
                )
        seen: dict[tuple, str] = {}
        for h in self.hypotheses:
            key = _overlap_key(h)
            if key in seen:
                raise ValueError(
                    f"{h.hypothesis_id} overlaps {seen[key]}: same source, observable and window"
                )
            seen[key] = h.hypothesis_id
        return self

    @property
    def digest(self) -> str:
        return _digest(
            {
                "protocol_version": self.protocol_version,
                "hypotheses": sorted(h.digest for h in self.hypotheses),
            }
        )

    def freeze(
        self,
        *,
        reviewer: str,
        frozen_at: datetime | str,
        policy: ApproverPolicy | None = None,
    ) -> FrozenCohort:
        """Freeze after an independent human review, before any outcome window ends."""
        (policy or ApproverPolicy()).check_reviewer(reviewer)
        owners = {_norm(h.owner) for h in self.hypotheses}
        if _norm(reviewer) in owners:
            raise PermissionError("the reviewer owns a hypothesis in this cohort")
        return FrozenCohort(cohort=self, reviewer=reviewer, frozen_at=frozen_at)


class FrozenCohort(BaseModel):
    """An immutable, reviewed cohort. Amendments go into a successor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cohort: HypothesisCohort
    reviewer: str = Field(min_length=1, max_length=128)
    frozen_at: datetime

    @field_validator("frozen_at", mode="before")
    @classmethod
    def _frozen(cls, value):
        return _utc(value, "frozen_at")

    @model_validator(mode="after")
    def _chronology(self):
        hs = self.cohort.hypotheses
        if self.frozen_at < max(h.created_at for h in hs):
            raise ValueError("cannot freeze a hypothesis registered after the freeze")
        if self.frozen_at >= min(h.resolution.window_end for h in hs):
            raise ValueError("cannot freeze after an outcome window has ended")
        return self

    @property
    def digest(self) -> str:
        return _digest(
            {
                "cohort": self.cohort.digest,
                "reviewer": _norm(self.reviewer),
                "frozen_at": self.frozen_at.isoformat(),
            }
        )

    def verify(self, expected_digest: str) -> None:
        if self.digest != expected_digest:
            raise ValueError("frozen cohort does not match its recorded digest")

    def get(self, hypothesis_id: str) -> Hypothesis:
        for h in self.cohort.hypotheses:
            if h.hypothesis_id == hypothesis_id:
                return h
        raise KeyError(hypothesis_id)

    def successor(
        self, protocol_version: str, hypotheses: Iterable[Hypothesis]
    ) -> HypothesisCohort:
        """A new, unfrozen cohort for later hypotheses; never a backfill of this one."""
        if protocol_version == self.cohort.protocol_version:
            raise ValueError("a successor cohort needs a new protocol version")
        taken = {h.hypothesis_id for h in self.cohort.hypotheses}
        new = tuple(hypotheses)
        reused = sorted(h.hypothesis_id for h in new if h.hypothesis_id in taken)
        if reused:
            raise ValueError(f"hypothesis ids already frozen: {', '.join(reused)}")
        return HypothesisCohort(protocol_version=protocol_version, hypotheses=new)
