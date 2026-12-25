"""Contracts of the four fake-skill checks. Shapes and rules only; no data.

``SkillPanel`` is what your backtest flow adds for one strategy so the checks
can be run: the positions it held, the returns they earned, and the same flow
run on the simplest input alone. ``SkillChecks`` is the answer every strategy
verdict carries.

``SkillChecks.decides`` says whether the pass rule in force read them. From
``paper-fate/3`` and ``exploration/3`` on it does, and a check can stop an
approval. Under earlier versions they were reported only, and
``decision_if_checks_decided`` says what the verdict would have been.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_SHA = re.compile(r"^[0-9a-f]{64}$")
_FROZEN = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)

CheckStatus = Literal["passed", "failed", "not_run", "not_applicable"]


class SimplestInput(BaseModel):
    """The same flow fed one plain input: what is left without the clever part.

    Choose it before looking at any result: price only for a news signal, the
    last return for a network of lagged returns, an equal weight for a sizing
    model. When the strategy already is one plain input, say so with
    ``is_whole_signal`` and leave the series out.
    """

    model_config = _FROZEN
    description: str = Field(min_length=3, max_length=300)
    is_whole_signal: bool = False
    gross: tuple[float, ...] = ()
    turnover: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _check(self):
        if self.is_whole_signal and (self.gross or self.turnover):
            raise ValueError("a strategy that is its own simplest input has no second series")
        if not self.is_whole_signal and not self.gross:
            raise ValueError("give the simplest input's returns, or set is_whole_signal")
        if len(self.gross) != len(self.turnover):
            raise ValueError("simplest-input returns and turnover must be aligned")
        if any(r < -1 for r in self.gross):
            raise ValueError("returns below -100% are not realizable")
        if any(t < 0 for t in self.turnover):
            raise ValueError("turnover must be non-negative")
        return self


class SkillPanel(BaseModel):
    """Positions and returns behind one strategy's daily series.

    ``positions[t][j]`` is the weight in instrument j that EARNED day t's return
    ``asset_returns[t][j]``, so the row sums of their product are the strategy's
    gross returns. A panel that does not add up to them is refused by the
    checks, and from ``paper-fate/6`` on so is one whose positions need more trading
    than the series reports. A position held for part of a day is its own column ("AAPL@open").
    Costs are the ones of the strategy's series.
    """

    model_config = _FROZEN
    schema_version: Literal["rfa/skill-panel/1"] = "rfa/skill-panel/1"
    strategy_id: str = Field(min_length=1, max_length=120)
    spec_sha256: str = ""
    dates: tuple[str, ...]
    instruments: tuple[str, ...] = Field(min_length=1, max_length=5000)
    positions: tuple[tuple[float, ...], ...]
    asset_returns: tuple[tuple[float, ...], ...]
    simplest: SimplestInput | None = None

    @model_validator(mode="after")
    def _check(self):
        n, m = len(self.dates), len(self.instruments)
        for d in self.dates:
            date.fromisoformat(d)
        if list(self.dates) != sorted(set(self.dates)):
            raise ValueError("dates must be strictly increasing")
        if len(set(self.instruments)) != m:
            raise ValueError("instruments must be unique")
        for name in ("positions", "asset_returns"):
            rows = getattr(self, name)
            if len(rows) != n or any(len(row) != m for row in rows):
                raise ValueError(f"{name} must have one row per date and one value per instrument")
        if self.simplest is not None and self.simplest.gross \
                and len(self.simplest.gross) != n:
            raise ValueError("simplest-input returns must be aligned to dates")
        if self.spec_sha256 and not _SHA.fullmatch(self.spec_sha256):
            raise ValueError("spec_sha256 must be a SHA-256 hex digest")
        return self

    def sha256(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


class SkillPolicy(BaseModel):
    """Settings of the checks. From ``paper-fate/3`` on they are pass-rule settings.

    What a check that was not run does is ``FatePolicy.check_not_run``.
    """

    model_config = _FROZEN
    version: Literal["skill-checks/1"] = "skill-checks/1"
    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    # Chance with which the test should find an effect for it to count as visible.
    power: float = Field(default=0.8, gt=0.5, lt=1)
    block_days: int = Field(default=21, ge=1)
    n_boot: int = Field(default=2000, ge=199, le=20_000)
    min_shift_days: int = Field(default=21, ge=1)
    max_shifts: int = Field(default=1000, ge=19, le=20_000)
    # How closely the panel must add up to the strategy's gross return, per day.
    tolerance: float = Field(default=1e-6, gt=0, le=1e-3)
    seed: int = Field(default=0, ge=0)


class SkillCheck(BaseModel):
    """One of the first three checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: CheckStatus
    p_value: float | None = None
    # Yearly gain of the strategy over what it is compared with, after cost. For
    # ``shuffled`` it is before cost: every slide trades as much as the original.
    # For ``simplest`` it is what is left beyond the simplest input's share.
    gain_annual: float | None = None
    compared_with: str = ""
    reason: str = ""  # why it was not run or does not apply
    text: str


class SmallestEffect(BaseModel):
    """The fourth check: what the existing tests could have seen at all."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: Literal["measured", "not_run", "not_applicable"]
    power: float
    # Smallest yearly gain over the matched baseline, and smallest yearly
    # Sharpe ratio, that the pass rules would find with that chance.
    gain_annual: float | None = None
    sharpe_annual: float | None = None
    alpha: float | None = None  # after sharing it out over the batch
    text: str


class SkillChecks(BaseModel):
    """The four results that every strategy verdict carries."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal["rfa/skill-checks/1"] = "rfa/skill-checks/1"
    no_change: SkillCheck
    shuffled: SkillCheck
    simplest: SkillCheck
    smallest_effect: SmallestEffect
    n_days: int
    panel_sha256: str = ""
    policy: SkillPolicy
    # When ``decides``, these are the decision reached and whether the checks
    # took an approval away.
    decision_if_checks_decided: str
    would_change_decision: bool
    decides: bool = False

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(n for n in ("no_change", "shuffled", "simplest")
                     if getattr(self, n).status == "failed")

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(n for n in ("no_change", "shuffled", "simplest")
                     if getattr(self, n).status == "not_run")


__all__ = [
    "SimplestInput",
    "SkillCheck",
    "SkillChecks",
    "SkillPanel",
    "SkillPolicy",
    "SmallestEffect",
]
