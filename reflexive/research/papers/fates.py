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

Policy versions. ``paper-fate/1`` is the rule above. ``paper-fate/2``
(docs/FATE_VALUE_AND_RUST_CORE.md, decided 2026-12-20) changes two things:

* Step 5 tests compounded value, not the mean return: the mean of
  ``log(1 + blended) - log(1 + main)`` must be > 0 (same block bootstrap,
  same Holm family, same drawdown limit). Its sum is the log of the final
  value ratio of the book with the candidate layered on against the book
  alone, so the test is on compounded holding value.
* Risk overlays get their own path. A candidate that declares an
  ``overlay_comparator`` (the same book under the sizing the overlay would
  replace) does not claim a return edge, so steps 4-6 do not apply to it.
  Instead, with the comparator scaled to the candidate's realised
  volatility (so lower exposure alone earns nothing):

  4'. its downside semivariance (mean squared loss on losing days) must be
      lower: at the same total volatility, less of it falls on down days
      (paired block bootstrap); its daily log growth must not fall short by
      more than ``overlay_growth_margin`` a year (non-inferiority, same
      bootstrap); both must hold, and the larger p-value is Holm-adjusted
      across the day's overlays. Its max drawdown must also be no deeper
      than the matched comparator's            -> INTEGRATE (replace sizing)
  Otherwise                                     -> DISCARD (NO_USABLE_EDGE)

  Why not test max drawdown directly: it is set by one or two episodes, and
  a sizing rule unrelated to risk is shallow in the worst one about half the
  time by luck. In a check with sizing unrelated to the crash state, a
  bootstrap test on max drawdown credited 20-23% of such overlays at a 5%
  gate; the downside-semivariance test credited 5%. Drawdown is reported
  and must not be worse; the tested claim is the per-day one.
  Step 3 for an overlay: the growth shortfall must stay inside the margin
  at the stressed cost, or it is COST_FRAGILE.

``paper-fate/3`` (docs/research/skill-checks.md, decided 2026-12-23) keeps every
number of ``paper-fate/2`` and adds one step after it: the fake-skill checks
(``papers.skill``) can stop an approval. INTEGRATE or KEEP_INDEPENDENT becomes
DISCARD when ``no_change``, ``shuffled`` or ``simplest`` failed, and, with
``check_not_run="blocks"``, also when one of them was not run. A check that does
not apply stops nothing, so risk overlays are judged as in ``paper-fate/2``. The
checks need the positions behind the returns, so they run after ``decide``:
``papers.skill.apply_checks`` is the step, and ``papers.approval`` refuses a
``paper-fate/3`` approval that did not go through it.

A made-up main book (``EvidenceBundle.main_is_synthetic``, docs/research/stand-ins.md)
decides nothing. Steps 5 to 7 ask how the candidate fits the main book, and a
made-up one can't say, so a standalone edge is KEEP_INDEPENDENT with
SYNTHETIC_MAIN_BOOK among its reasons: never INTEGRATE, never
REDUNDANT_WITH_MAIN. The numbers against that book are still reported.

``paper-fate/4`` (docs/research/no-main-book.md, 2026-12-23) is ``paper-fate/3``
with one change: a main book that nobody supplied (``main_is_absent``) decides
nothing either. Before, its place was taken by zeros. Against zeros steps 5 to 7
only measure the candidate itself: it "improves" them whenever it makes money, and
"deepens their drawdown" past the limit when its own drawdown is past about 20%,
which was then called REDUNDANT_WITH_MAIN. Now a standalone edge is
KEEP_INDEPENDENT with NO_MAIN_BOOK among its reasons. A book that was supplied is
judged as before, also one that happens to be flat.

``paper-fate/5`` (docs/research/news-sources-and-scoring.md, 2026-12-24) is
``paper-fate/4`` with one more reason why evidence can't be judged. A model that
scored a story after the moment the story counts from may have known what the
price did next. When the evidence says that its signal read such stories
(``news_scoring.after_the_fact``) the answer is DISCARD with
NEWS_SCORED_AFTER_THE_FACT first, whatever the numbers are. Like
INSUFFICIENT_HOLDOUT it says "not tested", not "does not work". Evidence without
the statement is judged as before.

``paper-fate/6`` (docs/research/reported-trading.md, 2026-12-25) is ``paper-fate/5``
with one more condition on the positions behind the returns. The trading that the
flow reports must be enough to get from each day's positions to the next. If it is
less, trading cost is missing from every number above, so the fake-skill checks
read "not run" and, with ``check_not_run="blocks"``, an approval is stopped.

Earlier recommendations keep their version; nothing is re-decided.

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
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from ..model_training import NewsScoring
from ..selection_bias import (
    block_bootstrap_pvalue,
    cost_stress,
    deflated_sharpe_ratio,
    holm_adjust,
    max_drawdown,
    paired_block_bootstrap_pvalue,
    sharpe_moments,
)
from ..skill_contracts import SkillPanel

_SHA256 = re.compile(r"[0-9a-f]{64}")

class Fate(StrEnum):
    INTEGRATE = "integrate"
    KEEP_INDEPENDENT = "keep_independent"
    DISCARD = "discard"


FATE_VERSIONS = (
    "paper-fate/1", "paper-fate/2", "paper-fate/3", "paper-fate/4", "paper-fate/5",
    "paper-fate/6")
# Versions under which an approval must have been through the fake-skill checks.
CHECKED_VERSIONS = ("paper-fate/3", "paper-fate/4", "paper-fate/5", "paper-fate/6")


class FatePolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    version: Literal[
        "paper-fate/1", "paper-fate/2", "paper-fate/3", "paper-fate/4",
        "paper-fate/5", "paper-fate/6"] = "paper-fate/6"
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
    # Risk overlays (from paper-fate/2): annual log growth an overlay may give up
    # against its volatility-matched comparator and still count as "same
    # return".
    overlay_growth_margin: float = Field(default=0.005, ge=0, le=0.05)
    # From paper-fate/3 on: what a fake-skill check that was NOT RUN does to an approval.
    # "blocks" stops it, as a failed check does; "allowed" lets it through with
    # SKILL_CHECK_NOT_RUN among its reasons. A failed check stops it either way.
    check_not_run: Literal["blocks", "allowed"] = "blocks"

    @property
    def judges_overlays(self) -> bool:
        return self.version != "paper-fate/1"

    @property
    def checks_decide(self) -> bool:
        return self.version in CHECKED_VERSIONS

    @property
    def absent_book_decides_nothing(self) -> bool:
        return self.version in ("paper-fate/4", "paper-fate/5", "paper-fate/6")

    @property
    def reads_news_scoring(self) -> bool:
        return self.version in ("paper-fate/5", "paper-fate/6")

    @property
    def checks_reported_trading(self) -> bool:
        return self.version == "paper-fate/6"

    @model_validator(mode="after")
    def _setting_has_a_reader(self):
        if self.check_not_run != "blocks" and not self.checks_decide:
            raise ValueError(f"{self.version} does not read check_not_run")
        return self

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        out = handler(self)
        if not self.checks_decide:  # earlier policies dump, and hash, as they did
            out.pop("check_not_run", None)
        return out


class OverlayComparator(BaseModel):
    """The book under the sizing a risk overlay would replace, same dates.

    Same units as the candidate: daily gross return and traded fraction of
    capital, costed at the bundle's ``cost_bps``.
    """

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )
    name: str = Field(min_length=1, max_length=120)
    gross: tuple[float, ...]
    turnover: tuple[float, ...]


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
    # Present only for a risk overlay (from paper-fate/2). Left out of the digest
    # when absent, so bundles from before this field hash as they did.
    overlay_comparator: OverlayComparator | None = None
    # Positions behind the series, for the fake-skill checks (``papers.skill``).
    # Not part of the evidence digest: the checks record its own digest, and a
    # checked recommendation carries that digest with their answers.
    skill_panel: SkillPanel | None = None
    # ``main`` is a stand-in for a book nobody supplied (``research.stand_ins``).
    # Left out of the digest when false, so bundles from before hash as they did.
    # The simulation bench does not set it: all of its evidence is synthetic.
    main_is_synthetic: bool = False
    # Nobody supplied a main book: ``main`` is zeros that stand for nothing. Read
    # from paper-fate/4 on; left out of the digest when false. A book that was
    # supplied and earned nothing is not absent.
    main_is_absent: bool = False
    # Who scored the news behind the signal. None = it reads none, or nobody said.
    # Read from paper-fate/5 on; left out of the digest when None.
    news_scoring: NewsScoring | None = None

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
        if self.main_is_absent and (self.main_is_synthetic or any(self.main)):
            raise ValueError("an absent main book is neither made up nor has returns")
        if self.evidence_kind == "post_publication_oos" and not (
            _SHA256.fullmatch(self.lineage_sha256)
            and _SHA256.fullmatch(self.data_panel_sha256)
        ):
            raise ValueError(
                "post-publication evidence needs a data panel digest and a lineage digest"
            )
        c = self.overlay_comparator
        if c is not None:
            if not (len(c.gross) == len(c.turnover) == n):
                raise ValueError("overlay comparator must be aligned to dates")
            if any(t < 0 for t in c.turnover):
                raise ValueError("turnover must be non-negative")
            if any(r < -1 for r in c.gross):
                raise ValueError("returns below -100% are not realizable")
        return self

    def sha256(self) -> str:
        d = self.model_dump(mode="json", exclude={"skill_panel"})
        if d.get("overlay_comparator") is None:
            d.pop("overlay_comparator", None)
        if not self.main_is_synthetic:
            del d["main_is_synthetic"]
        if not self.main_is_absent:
            del d["main_is_absent"]
        if self.news_scoring is None:
            del d["news_scoring"]
        raw = json.dumps(d, sort_keys=True, separators=(",", ":"))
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
    policy_version: str = ""
    # Risk overlays only (from paper-fate/2): max of the drawdown and growth
    # p-values (both must hold); None for every other candidate.
    p_overlay: float | None = None
    main_is_synthetic: bool = False
    main_is_absent: bool = False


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


def _log_growth(r: np.ndarray) -> np.ndarray | None:
    """Daily log growth, or None if any day wipes the path out."""
    return None if (r <= -1).any() else np.log1p(r)


def _vol_match(x: np.ndarray, c: np.ndarray) -> float:
    """Scale that gives ``c`` the realised volatility of ``x``."""
    if len(x) < 2:
        return math.nan
    sx, sc = float(np.std(x, ddof=1)), float(np.std(c, ddof=1))
    return sx / sc if sx > 0 and sc > 0 else math.nan


def _matched(x: np.ndarray, c: np.ndarray) -> np.ndarray | None:
    k = _vol_match(x, c)
    if not math.isfinite(k):
        return None
    kc = k * c
    return None if (kc <= -1).any() or (x <= -1).any() else kc


def _overlay_downside_gain(x: np.ndarray, c: np.ndarray) -> float:
    """Downside semivariance of the vol-matched comparator minus the overlay's (> 0 = overlay better)."""
    kc = _matched(x, c)
    if kc is None:
        return math.nan
    return float(np.mean(np.minimum(kc, 0.0) ** 2) - np.mean(np.minimum(x, 0.0) ** 2))


def _overlay_growth_gap(x: np.ndarray, c: np.ndarray, margin_daily: float) -> float:
    """Mean daily log growth of the overlay minus the vol-matched comparator, plus the margin."""
    kc = _matched(x, c)
    if kc is None:
        return math.nan
    return float(np.mean(np.log1p(x) - np.log1p(kc))) + margin_daily


def _es(r: np.ndarray, level: float = 0.975) -> float:
    k = max(round((1 - level) * len(r)), 1)
    return float(-np.sort(r)[:k].mean()) if len(r) else math.nan


def _overlay_metrics(net, cnet, name, policy, margin_daily, risk, growth) -> dict:
    k = _vol_match(net, cnet)
    kc = _matched(net, cnet)
    out = {
        "comparator": name,
        "vol_match_scale": k,
        "growth_margin_annual": policy.overlay_growth_margin,
        "drawdown_candidate": max_drawdown(net),
        "drawdown_comparator": max_drawdown(cnet),
        "es975_candidate": _es(net),
        "es975_comparator": _es(cnet),
        "log_growth_annual_candidate": (
            float(np.mean(np.log1p(net)) * 252) if (net > -1).all() else None),
        "downside_test": risk,
        "growth_noninferiority_test": growth,
    }
    if kc is not None:
        out["downside_semivariance_candidate"] = float(np.mean(np.minimum(net, 0.0) ** 2))
        out["downside_semivariance_comparator_matched"] = float(
            np.mean(np.minimum(kc, 0.0) ** 2))
        out["drawdown_comparator_matched"] = max_drawdown(kc)
        out["es975_comparator_matched"] = _es(kc)
        out["log_growth_annual_comparator_matched"] = float(np.mean(np.log1p(kc)) * 252)
        out["drawdown_gain_matched"] = out["drawdown_candidate"] - out["drawdown_comparator_matched"]
        out["log_growth_gap_annual"] = (
            (_overlay_growth_gap(net, cnet, margin_daily) - margin_daily) * 252)
    return out


def assess(
    ev: EvidenceBundle,
    *,
    n_trials: int,
    trial_sharpe_variance: float,
    policy: FatePolicy | None = None,
) -> Assessment:
    """Compute every statistic the fate rule needs. No decision here."""
    policy = policy or FatePolicy()
    v2 = policy.version != "paper-fate/1"
    overlay = policy.judges_overlays and ev.overlay_comparator is not None
    hard = []
    if policy.reads_news_scoring and ev.news_scoring and ev.news_scoring.after_the_fact:
        hard.append("NEWS_SCORED_AFTER_THE_FACT")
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
    p_overlay = None
    corr = dd_worse = None
    if n >= 3:
        stress = cost_stress(g, t, ev.cost_bps, (1.0, policy.cost_stress_multiplier))
        metrics["cost_stress"] = stress
        stressed = stress["by_multiplier"][f"x{policy.cost_stress_multiplier:g}"]
        if not overlay and not stressed["annualized_mean"] > 0:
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
        if v2:
            lg_b, lg_m = _log_growth(blended), _log_growth(main)
            if lg_b is None or lg_m is None:
                incr = {"mean": None, "p_value": 1.0, "n": n,
                        "block": policy.block_days, "note": "a path is wiped out"}
            else:
                incr = block_bootstrap_pvalue(
                    lg_b - lg_m, block=policy.block_days, n_boot=policy.n_boot,
                    seed=policy.seed + 1,
                )
                metrics["value_main_final"] = float(np.exp(lg_m.sum()))
                metrics["value_blended_final"] = float(np.exp(lg_b.sum()))
                metrics["value_ratio_final"] = float(np.exp(lg_b.sum() - lg_m.sum()))
            metrics["log_growth_incremental"] = incr
        else:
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
        if overlay:
            oc = ev.overlay_comparator
            cg = np.asarray(oc.gross, dtype=float)
            ct = np.asarray(oc.turnover, dtype=float)
            cnet = cg - ct * ev.cost_bps / 1e4
            md = policy.overlay_growth_margin / 252
            risk = paired_block_bootstrap_pvalue(
                net, cnet, _overlay_downside_gain, block=policy.block_days,
                n_boot=policy.n_boot, seed=policy.seed + 2,
            )
            growth = paired_block_bootstrap_pvalue(
                net, cnet, lambda x, c: _overlay_growth_gap(x, c, md),
                block=policy.block_days, n_boot=policy.n_boot, seed=policy.seed + 3,
            )
            p_overlay = max(risk["p_value"], growth["p_value"])
            mult = policy.cost_stress_multiplier
            gap_stressed = _overlay_growth_gap(
                g - t * ev.cost_bps * mult / 1e4, cg - ct * ev.cost_bps * mult / 1e4, md)
            # Cost-fragile: inside the margin at the assumed cost, outside it
            # at the stressed cost. A shortfall at the assumed cost already
            # fails the growth test and is reported there.
            if (_overlay_growth_gap(net, cnet, md) > 0) and not gap_stressed > 0:
                hard.append("COST_FRAGILE")
            om = _overlay_metrics(net, cnet, oc.name, policy, md, risk, growth)
            om["growth_gap_stressed_annual"] = (
                (gap_stressed - md) * 252 if math.isfinite(gap_stressed) else None)
            om["p_overlay"] = p_overlay
            metrics["overlay"] = om
    if overlay and p_overlay is None:
        p_overlay = 1.0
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
        policy_version=policy.version,
        p_overlay=p_overlay,
        main_is_synthetic=ev.main_is_synthetic,
        main_is_absent=ev.main_is_absent,
    )


def _overlay_fate(a: Assessment, reasons: list[str], p_overlay_adj: float,
                  policy: FatePolicy) -> Fate:
    if reasons:
        return Fate.DISCARD
    om = a.metrics.get("overlay") or {}
    dd_gain = om.get("drawdown_gain_matched")
    dd_ok = dd_gain is not None and dd_gain >= 0
    if p_overlay_adj < policy.alpha and dd_ok:
        reasons.append("RISK_OVERLAY_LESS_DOWNSIDE_SAME_GROWTH")
        return Fate.INTEGRATE
    reasons.append("NO_USABLE_EDGE")
    p_risk = (om.get("downside_test") or {}).get("p_value", 1.0)
    p_growth = (om.get("growth_noninferiority_test") or {}).get("p_value", 1.0)
    if p_risk >= policy.alpha:
        reasons.append("OVERLAY_DOWNSIDE_NOT_LOWER_AT_MATCHED_VOL")
    if p_growth >= policy.alpha:
        reasons.append("OVERLAY_GROWTH_SHORTFALL_NOT_RULED_OUT")
    if p_risk < policy.alpha and p_growth < policy.alpha and p_overlay_adj >= policy.alpha:
        reasons.append("NOT_SIGNIFICANT_AFTER_HOLM")
    if not dd_ok:
        reasons.append("OVERLAY_DRAWDOWN_DEEPER_AT_MATCHED_VOL")
    return Fate.DISCARD


def decide(
    a: Assessment,
    *,
    p_standalone_adj: float,
    p_incremental_adj: float,
    p_overlay_adj: float | None = None,
    policy: FatePolicy | None = None,
    now: str | None = None,
) -> FateRecommendation:
    """Apply the fate rule to one assessment with family-adjusted p-values.

    From ``paper-fate/3`` on this is the fate before the fake-skill checks; put it
    through ``papers.skill.apply_checks``.
    """
    policy = policy or FatePolicy()
    if a.policy_version and a.policy_version != policy.version:
        raise ValueError(
            f"assessment made under {a.policy_version}, decided under {policy.version}")
    reasons: list[str] = list(a.hard_fail)
    dsr = (a.metrics.get("deflated_sharpe") or {}).get("dsr") or 0.0
    no_book = a.main_is_absent and policy.absent_book_decides_nothing
    standalone = (
        not reasons and dsr >= policy.dsr_min and p_standalone_adj < policy.alpha
    )
    if a.p_overlay is not None:
        if p_overlay_adj is None:
            raise ValueError("a risk overlay needs its family-adjusted overlay p-value")
        fate = _overlay_fate(a, reasons, p_overlay_adj, policy)
    elif reasons:
        fate = Fate.DISCARD
    elif not standalone:
        fate = Fate.DISCARD
        sr = a.metrics.get("net_sharpe_annualized")
        reasons.append("BAD_PERFORMANCE" if sr is not None and sr < 0 else "NO_USABLE_EDGE")
        if dsr < policy.dsr_min:
            reasons.append("DEFLATED_SHARPE_BELOW_BAR")
        if p_standalone_adj >= policy.alpha:
            reasons.append("NOT_BETTER_THAN_B1_BASELINE")
    elif a.main_is_synthetic or no_book:  # nothing to compare it with
        fate = Fate.KEEP_INDEPENDENT
        reasons.append("STANDALONE_EDGE")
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
    if a.p_overlay is not None:
        metrics["p_overlay_raw"] = a.p_overlay
        metrics["p_overlay_holm"] = p_overlay_adj
    if a.main_is_synthetic:
        metrics["main_is_synthetic"] = True
        if fate != Fate.DISCARD:
            reasons.append("SYNTHETIC_MAIN_BOOK")
    if no_book:
        metrics["main_is_absent"] = True
        if fate != Fate.DISCARD:
            reasons.append("NO_MAIN_BOOK")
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
    """Holm-adjust each p-value family across the day's candidates, then decide.

    Families: standalone edge and incremental value (return candidates), and
    from paper-fate/2 on the overlay test (risk overlays only).
    """
    if not assessments:
        return []
    returns = [i for i, a in enumerate(assessments) if a.p_overlay is None]
    overlays = [i for i, a in enumerate(assessments) if a.p_overlay is not None]
    p1 = [1.0] * len(assessments)
    p2 = [1.0] * len(assessments)
    p3: list[float | None] = [None] * len(assessments)
    for i, x, y in zip(
        returns,
        holm_adjust([assessments[i].p_standalone for i in returns]),
        holm_adjust([assessments[i].p_incremental for i in returns]),
        strict=True,
    ):
        p1[i], p2[i] = x, y
    for i, z in zip(overlays, holm_adjust([assessments[i].p_overlay for i in overlays]),
                    strict=True):
        p3[i] = z
    return [
        decide(a, p_standalone_adj=x, p_incremental_adj=y, p_overlay_adj=z,
               policy=policy, now=now)
        for a, x, y, z in zip(assessments, p1, p2, p3, strict=True)
    ]
