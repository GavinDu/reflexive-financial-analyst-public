"""Fixed, versioned thresholds for an exploration run.

Every number that turns statistics into a verdict lives here, so a verdict
names the policy version it was decided under and two runs on the same
inputs reach the same verdict.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..research.papers.fates import FatePolicy


class ExplorationPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    # exploration/2 (2026-12-23) compares each condition bucket with the baseline
    # at the exposure the candidate had in that bucket; exploration/1 used its
    # average exposure everywhere (see conditions).
    version: Literal["exploration/1", "exploration/2"] = "exploration/2"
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
