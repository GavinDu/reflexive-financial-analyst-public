"""Contracts for inputs that a backtest may run without. Shapes and rules only; no data.

``StandIns`` turns the stand-ins on. ``StandIn`` is the note every verdict
carries for each input that was filled in, so a result always says what it rests
on. What is filled, how, and what never is: docs/research/stand-ins.md.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_FROZEN = ConfigDict(frozen=True, strict=True, extra="forbid", allow_inf_nan=False)


class StandIns(BaseModel):
    """Fill a missing baseline and a missing main book. Off unless it is passed.

    Only an input that is absent is filled. One that was supplied and is broken
    still fails as it did.
    """

    model_config = _FROZEN
    version: Literal["stand-ins/1"] = "stand-ins/1"
    # Draws the made-up main book. No decision depends on it.
    seed: int = Field(default=0, ge=0)


class StandIn(BaseModel):
    """One input that your flow did not supply as real, and what was used."""

    model_config = _FROZEN
    fills: Literal["baseline", "main_book"]
    # ``derived``: computed from the strategy's own positions and returns.
    # ``synthetic``: made up; it is reported and decides nothing.
    kind: Literal["derived", "synthetic"]
    text: str = Field(min_length=1, max_length=300)
    returns_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


__all__ = ["StandIn", "StandIns"]
