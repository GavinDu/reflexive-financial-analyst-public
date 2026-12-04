"""Strict, evidence-bound paper promotion *validation*, never broker authority.

The proposal's claimed state is ignored. This pure validator does not issue
human approvals, sign permits, mutate ledgers, or authorize live execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any

from reflexive.research.broker_boundary import DecisionState


REQUIRED_ARTIFACTS = (
    "strategy_code", "model_artifact", "feature_schema", "data_schema",
    "parameters", "universe", "cost_model", "scenario_generator",
)
_SHA = re.compile(r"^[0-9a-f]{64}$")


def _utc(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be text")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timezone required")
    return dt.astimezone(timezone.utc)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PromotionVerdict:
    state: DecisionState
    paper_eligible: bool
    broker_execution_allowed: bool
    reason_codes: tuple[str, ...]


def evaluate_promotion(
    *,
    observed_artifact_hashes: dict[str, str],
    signed_approval: dict[str, Any] | None,
    independent_quant_gates: dict[str, Any] | None,
    now: str,
    operator_halt: bool = True,
) -> PromotionVerdict:
    """Evaluate independent evidence; never trust a model-supplied state.

    signed_approval must already be authenticated by a separately governed
    verifier. Since this function has no signature verifier, it cannot
    grant human_approved or paper_eligible. Fail closed on all inputs.
    """
    reasons: list[str] = []
    try:
        _utc(now)
        if (not isinstance(observed_artifact_hashes, dict)
                or set(observed_artifact_hashes) != set(REQUIRED_ARTIFACTS)
                or any(not isinstance(v, str) or not _SHA.fullmatch(v)
                       for v in observed_artifact_hashes.values())):
            reasons.append("artifact_inventory_incomplete_or_invalid")
        if not isinstance(independent_quant_gates, dict) or not all(
            independent_quant_gates.get(k) is True
            for k in ("pit_verified", "calibrated", "oos_net_cost_validated",
                      "risk_passed", "replay_verified")
        ):
            reasons.append("independent_quant_gates_missing_or_inconclusive")
        if not isinstance(signed_approval, dict):
            reasons.append("independent_human_approval_missing")
        else:
            bound = signed_approval.get("artifact_hashes")
            if bound != observed_artifact_hashes:
                reasons.append("approval_artifact_binding_mismatch")
            if not isinstance(signed_approval.get("reviewer"), str) or not signed_approval["reviewer"].strip():
                reasons.append("approval_reviewer_missing")
            try:
                if _utc(now) >= _utc(signed_approval["expires_at"]):
                    reasons.append("approval_expired")
            except (KeyError, TypeError, ValueError):
                reasons.append("approval_expiry_invalid")
            # Self-asserted approval is NOT an authenticated signature.
            reasons.append("independent_approval_signature_not_verified")
        if operator_halt is not False:
            reasons.append("independent_kill_switch_not_cleared")
    except (ValueError, TypeError, OverflowError):
        reasons.append("promotion_evidence_malformed")
    return PromotionVerdict(
        state=DecisionState.RESEARCH_ONLY, paper_eligible=False,
        broker_execution_allowed=False, reason_codes=tuple(sorted(set(reasons)))
    )
