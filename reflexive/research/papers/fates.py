"""Deterministic fate recommendation: integrate, keep independent, or discard.

Inputs are post-publication returns only (see intake.PaperRef.holdout_start):
anything earlier is the authors' own sample and only counts as a replication
check. The rule, in order:

1. Not enough post-publication days            -> DISCARD (INSUFFICIENT_HOLDOUT)
2. Paper's effect not reproduced in its sample -> DISCARD (REPLICATION_FAILED)
3. Net mean <= 0 at the stressed cost           -> DISCARD (COST_FRAGILE)
4. No standalone edge (DSR below bar, or excess over the B1-sized baseline
   not significant after Holm across the day's family)
                                                -> DISCARD (BAD_PERFORMANCE or
                                                   NO_USABLE_EDGE)
5. Adding it to the main flow improves the main flow significantly (Holm)
   without worsening max drawdown beyond the limit
                                                -> INTEGRATE
6. Standalone edge and low correlation with main -> KEEP_INDEPENDENT
7. Otherwise                                    -> DISCARD (REDUNDANT_WITH_MAIN)

A recommendation never changes anything by itself (``live_effect`` is
always False). INTEGRATE and KEEP_INDEPENDENT need a human approval
(papers.approval) before anything runs outside the sandbox.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..selection_bias import (
    block_bootstrap_pvalue,
    cost_stress,
    deflated_sharpe_ratio,
    holm_adjust,
    max_drawdown,
    sharpe_moments,
)

_SHA256 = re.compile(r"[0-9a-f]{64}")

class Fate(StrEnum):
    INTEGRATE = "integrate"
    KEEP_INDEPENDENT = "keep_independent"
    DISCARD = "discard"


class FatePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    version: str = "paper-fate/1"
    min_holdout_days: int = Field(default=252, ge=21)
    dsr_min: float = Field(default=0.95, gt=0, lt=1)
    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    cost_stress_multiplier: float = Field(default=2.0, ge=1.0)
    integrate_weight: float = Field(default=0.10, gt=0, le=1.0)
    max_drawdown_worsening: float = Field(default=0.02, ge=0)
    max_corr_independent: float = Field(default=0.5, gt=0, le=1.0)
    block_days: int = Field(default=21, ge=1)
    n_boot: int = Field(default=2000, ge=199, le=20_000)
    seed: int = Field(default=0, ge=0)


class EvidenceBundle(BaseModel):
    """Aligned post-publication daily series for one candidate.

    gross: candidate return before costs. turnover: traded fraction of
    capital per day. baseline: B1-ladder-sized benchmark return (net).
    main: current main-flow return (net). replication: candidate gross
    returns inside the paper's own sample (may be empty).
    """

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )
    candidate_id: str = Field(min_length=1)
    paper_key: str = Field(min_length=1)
    holdout_start: str
    dates: tuple[str, ...]
    gross: tuple[float, ...]
    turnover: tuple[float, ...]
    baseline: tuple[float, ...]
    main: tuple[float, ...]
    replication: tuple[float, ...] = ()
    claimed_sign: int = 1
    cost_bps: float = Field(default=5.0, ge=0)
    data_panel_sha256: str = ""
    data_vintage_asof: str = ""
    # What the holdout series is (#106). Anything an evaluator doesn't
    # declare is synthetic; only provider-backed evaluation with verified
    # lineage may say post_publication_oos.
    evidence_kind: Literal["synthetic", "replication", "post_publication_oos"] = "synthetic"
    lineage_sha256: str = ""

    @model_validator(mode="after")
    def _aligned(self):
        n = len(self.dates)
        if not (len(self.gross) == len(self.turnover) == len(self.baseline)
                == len(self.main) == n):
            raise ValueError("evidence series must be aligned to dates")
        if list(self.dates) != sorted(set(self.dates)):
            raise ValueError("dates must be strictly increasing")
        if n and self.dates[0] < self.holdout_start:
            raise ValueError("holdout evidence starts before the paper's holdout start")
        if self.claimed_sign not in (1, -1):
            raise ValueError("claimed_sign must be 1 or -1")
        if any(t < 0 for t in self.turnover):
            raise ValueError("turnover must be non-negative")
        if any(r < -1 for r in (*self.gross, *self.baseline, *self.main)):
            raise ValueError("returns below -100% are not realizable")
        if self.evidence_kind == "post_publication_oos" and not (
            _SHA256.fullmatch(self.lineage_sha256)
            and _SHA256.fullmatch(self.data_panel_sha256)
        ):
            raise ValueError(
                "post-publication evidence needs a data panel digest and a lineage digest"
            )
        return self

    def sha256(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True,
                         separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


class Assessment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    candidate_id: str
    paper_key: str
    evidence_sha256: str
    n_days: int
    hard_fail: tuple[str, ...]
    metrics: dict
    p_standalone: float
    p_incremental: float
    corr_with_main: float | None
    drawdown_worsening: float | None


class FateRecommendation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    candidate_id: str
    paper_key: str
    fate: Fate
    reason_codes: tuple[str, ...]
    metrics: dict
    policy_version: str
    evidence_sha256: str
    recommended_at: str
    requires_human_approval: bool
    live_effect: bool = False

    def sha256(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True,
                         separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return v


def assess(
    ev: EvidenceBundle,
    *,
    n_trials: int,
    trial_sharpe_variance: float,
    policy: FatePolicy | None = None,
) -> Assessment:
    """Compute every statistic the fate rule needs. No decision here."""
    policy = policy or FatePolicy()
    hard = []
    n = len(ev.dates)
    if n < policy.min_holdout_days:
        hard.append("INSUFFICIENT_HOLDOUT")
    if ev.replication:
        rep_mean = float(np.mean(ev.replication)) * ev.claimed_sign
        if rep_mean <= 0:
            hard.append("REPLICATION_FAILED")
    g = np.asarray(ev.gross, dtype=float)
    t = np.asarray(ev.turnover, dtype=float)
    net = g - t * ev.cost_bps / 1e4
    base = np.asarray(ev.baseline, dtype=float)
    main = np.asarray(ev.main, dtype=float)
    metrics: dict = {"n_days": n, "cost_bps": ev.cost_bps}
    p_alone = p_incr = 1.0
    corr = dd_worse = None
    if n >= 3:
        stress = cost_stress(g, t, ev.cost_bps, (1.0, policy.cost_stress_multiplier))
        metrics["cost_stress"] = stress
        stressed = stress["by_multiplier"][f"x{policy.cost_stress_multiplier:g}"]
        if not stressed["annualized_mean"] > 0:
            hard.append("COST_FRAGILE")
        dsr = deflated_sharpe_ratio(net, max(n_trials, 1), trial_sharpe_variance)
        metrics["deflated_sharpe"] = dsr
        metrics["net_sharpe_annualized"] = (
            dsr["sharpe"] * math.sqrt(252) if math.isfinite(dsr["sharpe"]) else None
        )
        metrics["baseline_sharpe_annualized"] = (
            sharpe_moments(base)["sharpe"] * math.sqrt(252)
        )
        excess = block_bootstrap_pvalue(
            net - base, block=policy.block_days, n_boot=policy.n_boot, seed=policy.seed
        )
        p_alone = excess["p_value"]
        metrics["excess_vs_baseline"] = excess
        w = policy.integrate_weight
        blended = (1 - w) * main + w * net
        incr = block_bootstrap_pvalue(
            blended - main, block=policy.block_days, n_boot=policy.n_boot,
            seed=policy.seed + 1,
        )
        p_incr = incr["p_value"]
        metrics["incremental_vs_main"] = incr
        dd_worse = max_drawdown(main) - max_drawdown(blended)  # >0 = worse
        metrics["drawdown_main"] = max_drawdown(main)
        metrics["drawdown_blended"] = max_drawdown(blended)
        if np.std(net) > 0 and np.std(main) > 0:
            corr = float(np.corrcoef(net, main)[0, 1])
        metrics["corr_with_main"] = corr
    return Assessment(
        candidate_id=ev.candidate_id,
        paper_key=ev.paper_key,
        evidence_sha256=ev.sha256(),
        n_days=n,
        hard_fail=tuple(hard),
        metrics=_clean(metrics),
        p_standalone=p_alone,
        p_incremental=p_incr,
        corr_with_main=corr,
        drawdown_worsening=dd_worse,
    )


def decide(
    a: Assessment,
    *,
    p_standalone_adj: float,
    p_incremental_adj: float,
    policy: FatePolicy | None = None,
    now: str | None = None,
) -> FateRecommendation:
    """Apply the fate rule to one assessment with family-adjusted p-values."""
    policy = policy or FatePolicy()
    reasons: list[str] = list(a.hard_fail)
    dsr = (a.metrics.get("deflated_sharpe") or {}).get("dsr") or 0.0
    standalone = (
        not reasons and dsr >= policy.dsr_min and p_standalone_adj < policy.alpha
    )
    if reasons:
        fate = Fate.DISCARD
    elif not standalone:
        fate = Fate.DISCARD
        sr = a.metrics.get("net_sharpe_annualized")
        reasons.append("BAD_PERFORMANCE" if sr is not None and sr < 0 else "NO_USABLE_EDGE")
        if dsr < policy.dsr_min:
            reasons.append("DEFLATED_SHARPE_BELOW_BAR")
        if p_standalone_adj >= policy.alpha:
            reasons.append("NOT_BETTER_THAN_B1_BASELINE")
    elif (
        p_incremental_adj < policy.alpha
        and a.drawdown_worsening is not None
        and a.drawdown_worsening <= policy.max_drawdown_worsening
    ):
        fate = Fate.INTEGRATE
        reasons.append("IMPROVES_MAIN_FLOW")
    elif a.corr_with_main is not None and abs(a.corr_with_main) <= policy.max_corr_independent:
        fate = Fate.KEEP_INDEPENDENT
        reasons.append("STANDALONE_EDGE_LOW_CORRELATION")
    else:
        fate = Fate.DISCARD
        reasons.append("REDUNDANT_WITH_MAIN")
    metrics = {
        **a.metrics,
        "p_standalone_raw": a.p_standalone,
        "p_standalone_holm": p_standalone_adj,
        "p_incremental_raw": a.p_incremental,
        "p_incremental_holm": p_incremental_adj,
    }
    return FateRecommendation(
        candidate_id=a.candidate_id,
        paper_key=a.paper_key,
        fate=fate,
        reason_codes=tuple(reasons),
        metrics=metrics,
        policy_version=policy.version,
        evidence_sha256=a.evidence_sha256,
        recommended_at=now or datetime.now(UTC).isoformat(),
        requires_human_approval=fate != Fate.DISCARD,
    )


def decide_family(
    assessments: list[Assessment],
    *,
    policy: FatePolicy | None = None,
    now: str | None = None,
) -> list[FateRecommendation]:
    """Holm-adjust both p-value families across the day's candidates, then decide."""
    if not assessments:
        return []
    p1 = holm_adjust([a.p_standalone for a in assessments])
    p2 = holm_adjust([a.p_incremental for a in assessments])
    return [
        decide(a, p_standalone_adj=x, p_incremental_adj=y, policy=policy, now=now)
        for a, x, y in zip(assessments, p1, p2, strict=True)
    ]
