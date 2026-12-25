"""Domain contracts for strategy exploration. Shapes and rules only; no data.

What flows in, and who supplies it:

* ``PaperDigest``: what a paper says, as concepts that each quote the paper.
  Written by a person or an LLM reading the paper (for example through the
  alphaXiv connector); checked by ``grounding.check_grounding``.
* ``StrategySpec``: one implementable strategy built from one or more
  concepts. The signal code lives in ``reflexive.research.sandbox_candidates``
  and passes the same static sandbox check as the daily paper run.
* ``StrategyReturns``: the output of YOUR backtest flow for one strategy
  (candidate, production or baseline): daily gross returns and turnover on
  the same calendar, with the digests that bind it to a data panel.
* ``ProductionStrategy``: one approved strategy in the production book, with
  its returns over the same window.
* ``ConditionSeries``: a point-in-time state label per session (a regime,
  a volatility bucket, news intensity, ...), used to find the conditions a
  strategy needs and the conditions where it must never run.

Conventions shared by every series:

* ``dates`` are ISO session dates, strictly increasing. A return on date d
  is earned by weights set at the previous session's close.
* A condition value on date d must have been known BEFORE session d, so its
  knowledge time is on an earlier calendar date. Anything else would let a
  label computed from day d's move explain day d's return.
* ``evidence_kind`` has the same meaning as in ``papers.fates``: only
  ``post_publication_oos`` with a data panel digest and a lineage digest can
  support a usable verdict.

Record kinds in ``DataRequirement`` name provider record families
(``data_loader.providers.schema.RecordKind``) by string, so this module never
imports the data layer (docs/MODULE_BOUNDARIES.md).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, date, datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..research.model_training import NewsScoring, PretrainedModel
from ..research.papers.intake import IdeaSpec, PaperRef
from ..research.papers.sandbox import SANDBOX_PACKAGE

CONTRACT_VERSION = "rfa/research-exploration/1"

_ID = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,119}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

RecordKindName = Literal[
    "news_event",
    "observation",
    "content_item",
    "claim",
    "stance_observation",
    "price_bar",
    "implied_probability",
    "holding_position",
    "source_profile",
]
EvidenceKind = Literal["synthetic", "replication", "post_publication_oos"]

_FROZEN = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)


def _aware(value: str, name: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return dt.astimezone(UTC)


def _iso_dates(values: tuple[str, ...], name: str) -> None:
    for v in values:
        try:
            date.fromisoformat(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} holds an invalid ISO date: {v!r}") from exc
    if list(values) != sorted(set(values)):
        raise ValueError(f"{name} must be strictly increasing")


def _check_id(value: str, name: str) -> None:
    if not _ID.fullmatch(value):
        raise ValueError(f"{name} must be a lower-case slug")


def canonical_sha256(model: BaseModel, *, drop: tuple[str, ...] = ()) -> str:
    body = {k: v for k, v in model.model_dump(mode="json").items() if k not in drop}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


# -- paper digest ----------------------------------------------------------


class SourceSpan(BaseModel):
    """Where in the paper a statement comes from, with the exact words."""

    model_config = _FROZEN
    locator: str = Field(min_length=1, max_length=120)  # "Section 4.2, p. 12"
    quote: str = Field(min_length=8, max_length=600)


class ConditionClaim(BaseModel):
    """A condition the paper itself states: where the effect holds or fails."""

    model_config = _FROZEN
    variable: str
    relation: Literal["in", "not_in"]
    values: tuple[str, ...] = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=500)
    span: SourceSpan

    @model_validator(mode="after")
    def _check(self):
        _check_id(self.variable, "variable")
        return self


class DataRequirement(BaseModel):
    """A dataset a concept needs, named by provider record kind."""

    model_config = _FROZEN
    record_kind: RecordKindName
    fields: tuple[str, ...] = Field(default=(), max_length=40)
    frequency: Literal["intraday", "daily", "weekly", "monthly", "event"]
    min_history_sessions: int = Field(ge=0, le=10_000)
    # The module never accepts data that is not point in time.
    point_in_time: Literal[True] = True


class Concept(BaseModel):
    """One idea from the paper, stated so it can be checked against the text."""

    model_config = _FROZEN
    concept_id: str
    name: str = Field(min_length=1, max_length=200)
    kind: Literal[
        "signal",
        "mechanism",
        "risk_premium",
        "behavioral_bias",
        "market_structure",
        "constraint",
        "estimation_method",
    ]
    definition: str = Field(min_length=1, max_length=2000)
    mechanism: str = Field(min_length=1, max_length=2000)
    claimed_direction: Literal[-1, 0, 1]
    claimed_effect: str = Field(min_length=1, max_length=500)
    assumptions: tuple[str, ...] = Field(default=(), max_length=20)
    stated_conditions: tuple[ConditionClaim, ...] = Field(default=(), max_length=20)
    stated_failure_modes: tuple[ConditionClaim, ...] = Field(default=(), max_length=20)
    required_data: tuple[DataRequirement, ...] = Field(default=(), max_length=10)
    spans: tuple[SourceSpan, ...] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _check(self):
        _check_id(self.concept_id, "concept_id")
        return self


class PaperDigest(BaseModel):
    """The main ideas of one paper version, as extracted and grounded."""

    model_config = _FROZEN
    schema_version: Literal["rfa/paper-digest/1"] = "rfa/paper-digest/1"
    paper: PaperRef
    # A: mechanism with a risk-premium, constraint or behavioural explanation
    # and prior literature; B: plausible mechanism; C: data-mined pattern.
    rationale_tier: Literal["A", "B", "C"]
    rationale: str = Field(min_length=1, max_length=1000)
    concepts: tuple[Concept, ...] = Field(min_length=1, max_length=30)
    extracted_by: Literal["human", "llm", "hybrid"]
    extractor_id: str = Field(min_length=1, max_length=120)
    extracted_at: str
    reviewed_by: str | None = Field(default=None, max_length=120)
    # The LLM that read the paper, at its exact version. None = not recorded.
    extractor_model: PretrainedModel | None = None

    @model_validator(mode="after")
    def _check(self):
        ids = [c.concept_id for c in self.concepts]
        if len(ids) != len(set(ids)):
            raise ValueError("concept ids must be unique within a digest")
        if self.extractor_model is not None:
            if self.extracted_by == "human":
                raise ValueError("a digest written by a person has no extractor model")
            if self.extractor_model.used_for != "source_digest":
                raise ValueError("an extractor model is used for 'source_digest'")
        if _aware(self.extracted_at, "extracted_at") < _aware(
            self.paper.retrieved_at, "paper.retrieved_at"
        ):
            raise ValueError("digest extracted before the paper was retrieved")
        return self

    def concept(self, concept_id: str) -> Concept:
        for c in self.concepts:
            if c.concept_id == concept_id:
                return c
        raise KeyError(concept_id)

    def sha256(self) -> str:
        # Left out when absent, so digests from before this field hash as they did.
        return canonical_sha256(self, drop=() if self.extractor_model else ("extractor_model",))


# -- strategy spec ---------------------------------------------------------


class ParamRange(BaseModel):
    """The range of a parameter the paper itself reports or tests."""

    model_config = _FROZEN
    low: float
    high: float
    kind: Literal["int", "float"]

    @model_validator(mode="after")
    def _check(self):
        if self.low > self.high:
            raise ValueError("param range low must not exceed high")
        if self.kind == "int" and not (self.low.is_integer() and self.high.is_integer()):
            raise ValueError("an int range needs whole-number bounds")
        return self


class ConditionGate(BaseModel):
    """Run only while ``variable`` takes one of ``values`` (known before the session)."""

    model_config = _FROZEN
    variable: str
    values: tuple[str, ...] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _check(self):
        _check_id(self.variable, "variable")
        if "unknown" in self.values:
            raise ValueError("a gate cannot admit the 'unknown' state")
        return self


class Lineage(BaseModel):
    """Where a spec came from. Generation 0 is a paper; later ones are evolved."""

    model_config = _FROZEN
    generation: int = Field(ge=0, le=10)
    mutation: Literal["paper", "gate", "overlay", "recombine", "robustness"]
    parents: tuple[str, ...] = Field(default=(), max_length=4)
    # Last date of the evidence used to propose this spec. An evolved spec is
    # only evaluated on returns strictly after it.
    discovered_through: str | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.generation == 0:
            if self.mutation != "paper" or self.parents or self.discovered_through:
                raise ValueError("generation 0 is a paper spec with no parents")
        else:
            if self.mutation == "paper" or not self.parents or not self.discovered_through:
                raise ValueError(
                    "an evolved spec needs a mutation, parents and discovered_through"
                )
            date.fromisoformat(self.discovered_through)
        return self


ParamValue = float | int | bool | str


class StrategySpec(BaseModel):
    """One implementable strategy, small enough to check by eye."""

    model_config = _FROZEN
    schema_version: Literal["rfa/strategy-spec/1"] = "rfa/strategy-spec/1"
    spec_id: str
    name: str = Field(min_length=1, max_length=200)
    paper_keys: tuple[str, ...] = Field(min_length=1, max_length=4)
    concept_ids: tuple[str, ...] = Field(min_length=1, max_length=8)
    signal_target: str = Field(min_length=1, max_length=200)
    method_kind: Literal["rule", "statistical_model", "ml_model", "llm"] = "rule"
    params: dict[str, ParamValue] = Field(default_factory=dict, max_length=30)
    param_ranges: dict[str, ParamRange] = Field(default_factory=dict, max_length=30)
    universe: tuple[str, ...] = Field(min_length=1, max_length=500)
    rebalance_days: int = Field(ge=1, le=252)
    direction: Literal[-1, 1] = 1
    required_data: tuple[DataRequirement, ...] = Field(min_length=1, max_length=10)
    gates: tuple[ConditionGate, ...] = Field(default=(), max_length=4)
    overlay_with: str | None = None
    overlay_weight: float | None = Field(default=None, gt=0, le=1)
    lineage: Lineage
    # Every pretrained model or LLM whose output feeds the signal, also one that
    # scored the news or the beliefs it reads. None = not stated, () = none.
    models: tuple[PretrainedModel, ...] | None = Field(default=None, max_length=10)

    @model_validator(mode="after")
    def _check(self):
        _check_id(self.spec_id, "spec_id")
        if not (
            self.signal_target == SANDBOX_PACKAGE
            or self.signal_target.startswith(SANDBOX_PACKAGE + ".")
        ):
            raise ValueError(f"signal_target must live under {SANDBOX_PACKAGE}")
        for name, rng in self.param_ranges.items():
            if name not in self.params:
                raise ValueError(f"range given for unknown parameter {name!r}")
            value = self.params[name]
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"parameter {name!r} has a range but is not numeric")
            if not rng.low <= float(value) <= rng.high:
                raise ValueError(f"parameter {name!r} lies outside its stated range")
        if (self.overlay_with is None) != (self.overlay_weight is None):
            raise ValueError("overlay_with and overlay_weight go together")
        if self.overlay_with is not None:
            _check_id(self.overlay_with, "overlay_with")
        variables = [g.variable for g in self.gates]
        if len(variables) != len(set(variables)):
            raise ValueError("one gate per condition variable")
        return self

    @property
    def free_parameters(self) -> int:
        return sum(
            1 for v in self.params.values()
            if isinstance(v, int | float) and not isinstance(v, bool)
        )

    def sha256(self) -> str:
        # Left out when not stated, so specs from before this field hash as they did.
        return canonical_sha256(self, drop=() if self.models is not None else ("models",))

    def to_idea_spec(self, digest: PaperDigest) -> IdeaSpec:
        """The daily paper run's view of this spec, for its screen and trial ledger."""
        if digest.paper.key not in self.paper_keys:
            raise ValueError("digest is not one of this spec's papers")
        known = {c.concept_id for c in digest.concepts}
        concepts = [digest.concept(c) for c in self.concept_ids if c in known]
        if not concepts:
            raise ValueError("none of this spec's concepts are in the digest")
        summary = " | ".join(f"{c.name}: {c.definition}" for c in concepts)
        if self.gates:
            summary += " | gated on " + ", ".join(
                f"{g.variable} in {sorted(g.values)}" for g in self.gates
            )
        return IdeaSpec(
            paper=digest.paper,
            idea_summary=summary[:2000],
            method_kind=self.method_kind,
            required_datasets=tuple(sorted({d.record_kind for d in self.required_data})),
            asset_universe=self.universe,
            rebalance_days=self.rebalance_days,
            free_parameters=self.free_parameters,
            models=self.models,
        )


# -- series supplied by your flow -----------------------------------------


class StrategyReturns(BaseModel):
    """Daily output of the backtest flow for one strategy.

    ``gross`` is the return before trading costs, ``turnover`` the traded
    fraction of capital that day; net = gross - turnover * cost_bps / 1e4.

    ``exposure`` is the net weight (longs minus shorts) that earned that day's
    return. It is optional, but a candidate without it can't be credited with
    an edge in one condition (``conditions``, exploration/2): holding more in
    that condition would look the same.

    ``news_scoring`` says who scored the news behind the signal. Give it for a
    strategy that reads news (``papers.simulation.news_scoring`` counts it).
    """

    model_config = _FROZEN
    schema_version: Literal["rfa/strategy-returns/1"] = "rfa/strategy-returns/1"
    strategy_id: str
    role: Literal["candidate", "production", "baseline"]
    dates: tuple[str, ...]
    gross: tuple[float, ...]
    turnover: tuple[float, ...]
    exposure: tuple[float, ...] | None = None
    cost_bps: float = Field(ge=0, le=1000)
    evidence_kind: EvidenceKind = "synthetic"
    engine: str = Field(min_length=1, max_length=120)
    engine_config_sha256: str
    spec_sha256: str = ""
    data_panel_sha256: str = ""
    lineage_sha256: str = ""
    news_scoring: NewsScoring | None = None

    @model_validator(mode="after")
    def _check(self):
        _check_id(self.strategy_id, "strategy_id")
        if not (len(self.dates) == len(self.gross) == len(self.turnover)):
            raise ValueError("returns must be aligned to dates")
        if self.exposure is not None and len(self.exposure) != len(self.dates):
            raise ValueError("exposure must be aligned to dates")
        _iso_dates(self.dates, "dates")
        if any(r < -1 for r in self.gross):
            raise ValueError("returns below -100% are not realizable")
        if any(t < 0 for t in self.turnover):
            raise ValueError("turnover must be non-negative")
        if not _SHA256.fullmatch(self.engine_config_sha256):
            raise ValueError("engine_config_sha256 must be a SHA-256 hex digest")
        if self.spec_sha256 and not _SHA256.fullmatch(self.spec_sha256):
            raise ValueError("spec_sha256 must be a SHA-256 hex digest")
        if self.role == "candidate" and not self.spec_sha256:
            raise ValueError("candidate returns must name the spec they were built from")
        if self.evidence_kind == "post_publication_oos" and not (
            _SHA256.fullmatch(self.data_panel_sha256)
            and _SHA256.fullmatch(self.lineage_sha256)
        ):
            raise ValueError(
                "post-publication evidence needs a data panel digest and a lineage digest"
            )
        return self

    def net(self) -> np.ndarray:
        g = np.asarray(self.gross, dtype=float)
        t = np.asarray(self.turnover, dtype=float)
        return g - t * self.cost_bps / 1e4

    def sha256(self) -> str:
        # Left out when absent, so series from before a field hash as they did.
        return canonical_sha256(self, drop=tuple(
            f for f in ("exposure", "news_scoring") if getattr(self, f) is None))


class ProductionStrategy(BaseModel):
    """One strategy in the approved production book, with its returns."""

    model_config = _FROZEN
    schema_version: Literal["rfa/production-strategy/1"] = "rfa/production-strategy/1"
    strategy_id: str
    version: str = Field(min_length=1, max_length=40)
    description: str = Field(min_length=1, max_length=500)
    code_sha256: str
    config_sha256: str
    book_weight: float = Field(ge=0, le=1)
    approved_at: str
    returns: StrategyReturns
    # A made-up book. It is reported and decides nothing (docs/research/stand-ins.md).
    synthetic: bool = False

    @model_validator(mode="after")
    def _check(self):
        _check_id(self.strategy_id, "strategy_id")
        for name in ("code_sha256", "config_sha256"):
            if not _SHA256.fullmatch(getattr(self, name)):
                raise ValueError(f"{name} must be a SHA-256 hex digest")
        _aware(self.approved_at, "approved_at")
        if self.returns.role != "production" or self.returns.strategy_id != self.strategy_id:
            raise ValueError("production returns must belong to this strategy")
        return self


class ConditionSeries(BaseModel):
    """A point-in-time state label per session for one condition variable."""

    model_config = _FROZEN
    schema_version: Literal["rfa/condition-series/1"] = "rfa/condition-series/1"
    variable: str
    source: str = Field(min_length=1, max_length=120)
    version: str = Field(min_length=1, max_length=40)
    dates: tuple[str, ...]
    values: tuple[str, ...]
    knowledge_times: tuple[str, ...]
    lineage_sha256: str = ""

    @model_validator(mode="after")
    def _check(self):
        _check_id(self.variable, "variable")
        if not (len(self.dates) == len(self.values) == len(self.knowledge_times)):
            raise ValueError("condition series must be aligned to dates")
        _iso_dates(self.dates, "dates")
        for d, v, kt in zip(self.dates, self.values, self.knowledge_times, strict=True):
            if not v or len(v) > 60:
                raise ValueError("condition values must be short non-empty labels")
            if _aware(kt, "knowledge_time").date() >= date.fromisoformat(d):
                raise ValueError(
                    f"condition value for {d} was not known before that session"
                )
        if self.lineage_sha256 and not _SHA256.fullmatch(self.lineage_sha256):
            raise ValueError("lineage_sha256 must be a SHA-256 hex digest")
        return self

    def as_map(self) -> dict[str, str]:
        return dict(zip(self.dates, self.values, strict=True))
