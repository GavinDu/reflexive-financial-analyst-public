"""Fixed, versioned thresholds for an exploration run.

Every number that turns statistics into a verdict lives here, so a verdict
names the policy version it was decided under and two runs on the same
inputs reach the same verdict.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..research.papers.fates import FatePolicy


class ExplorationPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    # exploration/2 (2026-12-23) compares each condition bucket with the baseline
    # at the exposure the candidate had in that bucket; exploration/1 used its
    # average exposure everywhere (see conditions). exploration/3 (2026-12-23) lets
    # the fake-skill checks stop an approval; everything else is exploration/2. It
    # goes with paper-fate/3, whose ``check_not_run`` is the setting for both.
    version: Literal["exploration/1", "exploration/2", "exploration/3"] = "exploration/3"
    fate: FatePolicy = Field(default_factory=FatePolicy)
    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    # Conditions: a bucket needs this many sessions before it can support
    # or forbid anything; fewer and it is reported as untested.
    min_bucket_days: int = Field(default=63, ge=10)
    bucket_block_days: int = Field(default=5, ge=1)
    # Production comparison.
    blend_weight: float = Field(default=0.10, gt=0, le=1)
    max_corr_complement: float = Field(default=0.5, gt=0, le=1)
    redundant_corr: float = Field(default=0.8, gt=0, le=1)
    tail_quantile: float = Field(default=0.10, gt=0, lt=0.5)
    max_drawdown_worsening: float = Field(default=0.02, ge=0)
    n_boot: int = Field(default=2000, ge=199, le=20_000)
    seed: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _earlier_versions_keep_their_fate_rule(cls, data: Any) -> Any:
        if isinstance(data, dict) and "fate" not in data \
                and data.get("version") in ("exploration/1", "exploration/2"):
            return {**data, "fate": FatePolicy(version="paper-fate/2")}
        return data

    @model_validator(mode="after")
    def _checks_decide_in_both_or_neither(self):
        if (self.version == "exploration/3") != self.fate.checks_decide:
            raise ValueError(
                f"{self.version} does not go with {self.fate.version}: the fake-skill checks "
                "decide under exploration/3 with paper-fate/3 and under no earlier version")
        return self


class EvolutionPolicy(BaseModel):
    """Bounds on how many new candidates one verdict may spawn.

    Every child is a new trial and raises the bar for all later ones, so the
    budget is small on purpose.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    version: str = "evolution/1"
    max_children_per_parent: int = Field(default=4, ge=0, le=12)
    max_generation: int = Field(default=3, ge=1, le=10)
    overlay_weight: float = Field(default=0.10, gt=0, le=0.5)
    robustness_factors: tuple[float, ...] = (0.75, 1.25)
