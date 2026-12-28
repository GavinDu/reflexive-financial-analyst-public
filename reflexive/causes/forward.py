"""From a confirmed cause to a claim that the future can prove wrong."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256

from rfa_core import native as _native

from ..research.causal_claims import CausalEdgeHypothesis
from .contracts import CauseReport, CauseResult, ForwardCount


def _digest(report: CauseReport) -> str:
    return sha256(report.model_dump_json().encode()).hexdigest()


def _confirmed(report: CauseReport, cause_id: str) -> CauseResult:
    result = report.result(cause_id)
    if result.answer != "confirmed":
        raise ValueError(f"{cause_id} is {result.answer}, so it makes no claim about the future")
    if report.data_kind != "real":
        raise ValueError("a claim about the future needs a check on real data")
    return result


def forward_count(report: CauseReport, cause_id: str, coming: Iterable[date], *,
                  chance: float = 0.05) -> ForwardCount:
    """How many big moves the coming dates must bring to count as more than chance."""
    result = _confirmed(report, cause_id)
    days = sorted(set(coming))
    if len(days) < 2 or days[0] <= report.last_session:
        raise ValueError("a forward count needs two or more dates after the checked period")
    if not 0 < result.all_days.usual < result.all_days.cause_days:
        raise ValueError("ordinary days had no big move, so no usual number is known")
    rate = result.all_days.usual / result.all_days.cause_days
    least = _native.unusual_count(len(days), rate, chance)
    if least is None:
        raise ValueError("too few dates: even a big move on each would not be unusual")
    return ForwardCount(cause_id=cause_id, from_day=days[0], to_day=days[-1], dates=len(days),
                        least=least, usual_rate=rate, chance=chance,
                        report_sha256=_digest(report))


def registry_fields(claim: ForwardCount, report: CauseReport, *, source_id: str) -> dict:
    """The statement and resolution rule for ``hypothesis_registry.Hypothesis``.

    Its id, owner, factors and protocol version are yours to add. It belongs in a
    new cohort; a frozen one takes no new rows.
    """
    if claim.report_sha256 != _digest(report):
        raise ValueError("this claim comes from another report")
    slug = claim.cause_id.replace("_", "-")
    end = datetime.combine(claim.to_day + timedelta(days=1), time(), UTC) + timedelta(hours=12)
    markets = ", ".join(report.instruments)
    return {
        "statement": (
            f"From {claim.from_day} to {claim.to_day}, at least {claim.least} of the "
            f"{claim.dates} days of {slug} are the first day of a move of "
            f"{report.rule.size:g} normal daily moves in one of: {markets}."),
        "resolution": {
            "source_id": source_id, "observable": f"big-moves-on.{slug}", "kind": "threshold",
            "comparator": ">=", "threshold": float(claim.least), "window_end": end,
            "resolve_by": end + timedelta(days=30),
            "for_period": f"{claim.from_day}.{claim.to_day}"},
    }


def causal_edge(report: CauseReport, cause_id: str, *, mechanism: str,
                alternative_explanation: str, confidence: float,
                checked_at: datetime) -> CausalEdgeHypothesis:
    """A confirmed cause as a proposed edge.

    A person writes why it would work, what else could explain it, and how sure they are.
    One minus the chance of passing by luck is not that number.
    """
    result = _confirmed(report, cause_id)
    cause = next(c for c in report.cause_list.causes if c.cause_id == cause_id)
    observed = datetime.combine(report.last_session, time(), UTC) + timedelta(days=1)
    return CausalEdgeHypothesis(
        cause=cause_id, effect="big_market_move", mechanism=mechanism,
        source_family=cause.kind, source_id=f"{report.cause_list.list_id}."
                                            f"v{report.cause_list.version}",
        observed_at=observed, first_available_at=checked_at,
        strength_estimate=result.all_days.times_as_likely,
        confidence=confidence,
        falsification_test="forward count of big moves on its coming dates",
        alternative_explanation=alternative_explanation, version=1)


__all__ = ["causal_edge", "forward_count", "registry_fields"]
