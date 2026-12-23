"""The settings of idea discovery, in one place.

``quarterly_limit`` is the one number to change to allow more or fewer tries.
Everything else follows from it. None of these settings touches the pass rules:
the threshold and the minimum history are read from ``FatePolicy``.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .contracts import Direction


class DiscoveryPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)
    version: Literal["idea-discovery/1"] = "idea-discovery/1"

    # -- how many tries, and where they go --------------------------------
    quarterly_limit: int = Field(default=12, ge=1, le=200)
    # Shares of the limit. Moved once a year, on how many ideas survived.
    share_older_research: int = Field(default=5, ge=0)
    share_forced_flows: int = Field(default=3, ge=0)
    share_positioning_macro: int = Field(default=3, ge=0)
    share_spare: int = Field(default=1, ge=0)
    # Tries before this date count towards the pass bar but not the limit,
    # because the limit did not exist yet.
    limit_from: str = "2026-12-23"

    # -- how much of a claim is kept --------------------------------------
    keep_published: float = Field(default=0.5, ge=0, le=1)
    keep_bank_product: float = Field(default=0.25, ge=0, le=1)
    # Expected Sharpe ratio when the source's own size is missing or useless.
    unsized_sharpe: float = Field(default=0.2, ge=0, le=1)
    default_volatility: float = Field(default=0.10, gt=0, le=1)
    index_addition_years: int = Field(default=10, ge=1)

    # -- gates and lanes ---------------------------------------------------
    min_gain_to_cost: float = Field(default=2.0, ge=1)
    cost_bps: float = Field(default=5.0, ge=0, le=500)
    # Below this chance of passing, a try is better spent elsewhere: watch the
    # idea forward instead.
    min_pass_chance: float = Field(default=0.05, ge=0, le=1)

    # -- repeats -----------------------------------------------------------
    same_returns_correlation: float = Field(default=0.9, gt=0, le=1)

    def quotas(self) -> dict[Direction, int]:
        """Split the quarterly limit by share (largest remainder, fixed tie order)."""
        shares: dict[Direction, int] = {
            "older_research": self.share_older_research,
            "forced_flows": self.share_forced_flows,
            "positioning_macro": self.share_positioning_macro,
            "spare": self.share_spare,
        }
        total = sum(shares.values())
        if total == 0:
            raise ValueError("at least one share must be positive")
        exact = {k: self.quarterly_limit * v / total for k, v in shares.items()}
        out: dict[Direction, int] = {k: int(v) for k, v in exact.items()}
        left = self.quarterly_limit - sum(out.values())
        for k in sorted(shares, key=lambda k: -(exact[k] - out[k]))[:left]:
            out[k] += 1
        return out

    def keep_rate(self, claim_class: str) -> float | None:
        """Share of a claimed size to keep; None means the size is ignored."""
        return {"published": self.keep_published,
                "bank_product": self.keep_bank_product}.get(claim_class)

    def limit_start(self) -> date:
        return date.fromisoformat(self.limit_from)
