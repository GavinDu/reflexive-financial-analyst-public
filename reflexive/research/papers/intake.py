"""Paper intake: typed paper records and a deterministic implementability screen.

Design choices (see docs/research/paper-pipeline-review-2026-12-13.md):

* The screen is a fixed rubric with recorded inputs, not a free-form LLM
  judgement. An LLM may fill in an ``IdeaSpec`` from the paper, but the
  pass/fail and the ranking are computed here, so two runs on the same
  inputs select the same papers.
* The paper's own headline Sharpe is deliberately NOT part of the score.
  Selecting on reported performance selects the most overfit papers
  (published anomalies lose a large part of their return after
  publication).
* A paper is only testable once there is enough data AFTER both its sample
  end and its publication date. Everything before that boundary is in the
  authors' sample and can only be a replication check, not out-of-sample
  evidence.
* A pretrained model behind the signal moves that boundary to the day after
  its training cutoff. With an unknown cutoff no day is out of sample, and
  the idea is not selected (``model_training``).
* A daily cap bounds how many trials the loop adds per day, which bounds
  the multiple-testing budget.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..model_training import NEVER, PretrainedModel, models_clean_from

_SHA = re.compile(r"^[0-9a-f]{64}$")

# Where an idea can come from. The first four are the original paper sources;
# the rest let an idea that no paper describes enter the same pipeline with the
# same dates and the same hash of the text that was read (``reflexive.ideas``).
SourceKind = Literal[
    "arxiv", "ssrn", "journal", "other",
    "working_paper", "official_report", "market_calendar", "filing", "dataset",
    "practitioner", "forum", "product", "own_archive", "ai_proposal",
]
METHOD_WEIGHTS = {"rule": 1.0, "statistical_model": 0.8, "ml_model": 0.5, "llm": 0.3}


def _aware(value: str, name: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return dt.astimezone(UTC)


class PaperRef(BaseModel):
    """One specific version of one paper, or of another written source, as read."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    source: SourceKind
    paper_id: str = Field(min_length=1, max_length=120)
    version: str = Field(min_length=1, max_length=20)
    title: str = Field(min_length=1, max_length=400)
    published_at: str
    retrieved_at: str
    sample_end: str  # last date of the authors' own data (ISO date)
    content_sha256: str  # hash of the text that was actually read

    @model_validator(mode="after")
    def _check(self):
        pub = _aware(self.published_at, "published_at")
        got = _aware(self.retrieved_at, "retrieved_at")
        if got < pub:
            raise ValueError("paper retrieved before it was published")
        date.fromisoformat(self.sample_end)
        if not _SHA.fullmatch(self.content_sha256):
            raise ValueError("content_sha256 must be a SHA-256 hex digest")
        return self

    @property
    def key(self) -> str:
        return f"{self.source}:{self.paper_id}{self.version}"

    def holdout_start(self) -> date:
        """First date that is out of sample: after BOTH sample end and publication."""
        pub = _aware(self.published_at, "published_at").date()
        return max(pub, date.fromisoformat(self.sample_end))


class IdeaSpec(BaseModel):
    """What would be built from the paper, in checkable terms."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    paper: PaperRef
    idea_summary: str = Field(min_length=1, max_length=2000)
    method_kind: Literal["rule", "statistical_model", "ml_model", "llm"]
    required_datasets: tuple[str, ...] = Field(min_length=1, max_length=20)
    asset_universe: tuple[str, ...] = Field(min_length=1, max_length=500)
    rebalance_days: int = Field(ge=1, le=252)
    free_parameters: int = Field(ge=0, le=100)
    claimed_sharpe: float | None = None
    claimed_annual_turnover: float | None = Field(default=None, ge=0)
    # Pretrained models or LLMs behind the signal. None = not stated, () = none.
    models: tuple[PretrainedModel, ...] | None = Field(default=None, max_length=10)

    def model_cutoff_unknown(self) -> bool:
        """A model is behind the signal and nobody knows when it stopped learning."""
        start = models_clean_from(self.models)
        return start == NEVER or (self.method_kind == "llm" and start is None)

    def holdout_start(self) -> date:
        """First out-of-sample date: after the paper AND every model's training cutoff."""
        if self.model_cutoff_unknown():
            return NEVER
        paper = self.paper.holdout_start()
        return max(paper, models_clean_from(self.models) or paper)

    def fingerprint(self) -> str:
        """Same economic idea from a different paper or version -> same hash."""
        norm = {
            "method": self.method_kind,
            "data": sorted(d.strip().lower() for d in self.required_datasets),
            "universe": sorted(a.strip().upper() for a in self.asset_universe),
            "rebalance": self.rebalance_days,
            "summary": " ".join(self.idea_summary.lower().split()),
        }
        raw = json.dumps(norm, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


class ScreenPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    version: str = "paper-screen/1"
    min_holdout_calendar_days: int = Field(default=365, ge=30)
    max_free_parameters: int = Field(default=6, ge=0)
    max_annual_turnover: float = Field(default=24.0, gt=0)
    daily_cap: int = Field(default=3, ge=1, le=20)


class ScreenResult(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    paper_key: str
    idea_fingerprint: str
    passed: bool
    selected: bool
    score: float
    reasons: tuple[str, ...]
    components: dict[str, float]


def _score(idea: IdeaSpec, holdout_days: int, policy: ScreenPolicy) -> dict:
    years = min(holdout_days / 365.0, 5.0) / 5.0
    simplicity = 1.0 - min(idea.free_parameters / max(policy.max_free_parameters, 1), 1)
    turnover = (
        0.5
        if idea.claimed_annual_turnover is None
        else 1.0 - min(idea.claimed_annual_turnover / policy.max_annual_turnover, 1.0)
    )
    comps = {
        "holdout_length": round(0.4 * years, 6),
        "simplicity": round(0.3 * simplicity, 6),
        "method_reproducibility": round(0.2 * METHOD_WEIGHTS[idea.method_kind], 6),
        "low_turnover": round(0.1 * turnover, 6),
    }
    return comps


def screen_ideas(
    ideas: Iterable[IdeaSpec],
    *,
    asof: date,
    available_datasets: Iterable[str],
    seen_fingerprints: Iterable[str] = (),
    policy: ScreenPolicy | None = None,
) -> list[ScreenResult]:
    """Hard gates, then a fixed score, then the daily cap. Deterministic."""
    policy = policy or ScreenPolicy()
    available = {d.strip().lower() for d in available_datasets}
    seen = set(seen_fingerprints)
    staged = []
    today_fps: set[str] = set()
    for idea in ideas:
        reasons = []
        fp = idea.fingerprint()
        pub = _aware(idea.paper.published_at, "published_at").date()
        if pub > asof:
            reasons.append("FUTURE_DATED")
        holdout_days = (asof - idea.holdout_start()).days
        if idea.model_cutoff_unknown():
            reasons.append("MODEL_CUTOFF_UNKNOWN")
        if holdout_days < policy.min_holdout_calendar_days:
            reasons.append("INSUFFICIENT_POST_PUBLICATION_HISTORY")
        missing = sorted({d.strip().lower() for d in idea.required_datasets} - available)
        if missing:
            reasons.append("DATA_UNAVAILABLE")
        if fp in seen or fp in today_fps:
            reasons.append("DUPLICATE_IDEA")
        if idea.free_parameters > policy.max_free_parameters:
            reasons.append("TOO_MANY_FREE_PARAMETERS")
        if (
            idea.claimed_annual_turnover is not None
            and idea.claimed_annual_turnover > policy.max_annual_turnover
        ):
            reasons.append("TURNOVER_IMPLAUSIBLE_FOR_COSTS")
        today_fps.add(fp)
        comps = _score(idea, max(holdout_days, 0), policy)
        staged.append((idea, fp, not reasons, round(sum(comps.values()), 6), reasons, comps))

    passing = sorted(
        (s for s in staged if s[2]), key=lambda s: (-s[3], s[0].paper.key)
    )
    chosen = {id(s[0]) for s in passing[: policy.daily_cap]}
    out = []
    for idea, fp, ok, score, reasons, comps in staged:
        selected = id(idea) in chosen
        if ok and not selected:
            reasons = [*reasons, "DEFERRED_DAILY_CAP"]
        out.append(
            ScreenResult(
                paper_key=idea.paper.key,
                idea_fingerprint=fp,
                passed=ok,
                selected=selected,
                score=score,
                reasons=tuple(reasons),
                components=comps,
            )
        )
    return out
