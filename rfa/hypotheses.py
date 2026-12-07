"""Strict data-only ingress for manual/third-party hypothesis proposals.

Legacy validate_proposal filters three known inline authority aliases.
apply() is a strict trust boundary: no model text is an approval or order.
"""

from __future__ import annotations

import math
import re
from copy import deepcopy
from typing import Any

SCHEMA = "rfa/hypothesis-proposal/1"
_REQUIRED_HYPOTHESIS = {
    "id",
    "label",
    "claim_type",
    "direction",
    "target_product",
    "prior",
    "mechanism",
    "predictions",
    "falsifiers",
    "rationale",
    "source_refs",
}
_ALLOWED_CLAIM_TYPES = {"mechanism", "null_or_transient", "alternative"}
_ALLOWED_DIRECTIONS = {"bullish", "bearish", "neutral", "mixed"}
_ALLOWED_PREDICTION_DIRECTIONS = {
    "positive_for_hypothesis",
    "negative_for_hypothesis",
    "neutral",
}
_LEGACY_DISCARDED = {"posterior", "approved", "tradeable"}


def _fail(message: str) -> None:
    raise ValueError(f"invalid hypothesis proposal: {message}")


def _text(value: Any, field: str, *, limit: int = 2048) -> str:
    if type(value) is not str or not value.strip() or len(value) > limit:
        _fail(f"{field} requires a bounded nonempty string")
    return value


def _text_list(
    value: Any, field: str, *, allow_empty: bool = False, max_items: int = 40
) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) > max_items
        or (not allow_empty and not value)
    ):
        _fail(f"{field} requires a bounded list of strings")
    return [_text(item, field) for item in value]


def _identity(value: Any, field: str) -> str:
    result = _text(value, field, limit=160)
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", result):
        _fail(f"invalid {field} identifier")
    return result


def _proposer(raw: Any) -> dict[str, str]:
    if raw is None:
        return {"name": "unidentified"}
    if (
        not isinstance(raw, dict)
        or not raw
        or set(raw) - {"name", "model", "effort"}
        or "name" not in raw
    ):
        _fail("untrusted proposer metadata contains unknown or authority fields")
    return {
        key: _text(raw[key], "proposer." + key, limit=128)
        for key in ("name", "model", "effort")
        if key in raw
    }


def validate_proposal(
    raw: dict[str, Any],
    *,
    case_id: str | None = None,
    strict_untrusted: bool = False,
) -> dict[str, Any]:
    """Legacy direct validator strips known authority aliases; CLI is strict."""
    if not isinstance(raw, dict):
        _fail("proposal must be an object")
    if set(raw) - {"schema", "case_id", "proposer", "hypotheses", "uncertainties"}:
        _fail("unknown top-level policy, tool or approval fields")
    if raw.get("schema") != SCHEMA:
        _fail(f"schema must be {SCHEMA!r}")
    given_case = _identity(raw.get("case_id"), "case_id")
    if case_id is not None and given_case != _identity(case_id, "trusted case_id"):
        _fail("case_id does not match the RFA context")
    proposer = _proposer(raw.get("proposer"))
    hypotheses = raw.get("hypotheses")
    if not isinstance(hypotheses, list) or not 2 <= len(hypotheses) <= 12:
        _fail("2-12 competing hypotheses are required")
    ids: set[str] = set()
    clean: list[dict[str, Any]] = []
    discarded = 0
    for h in hypotheses:
        if not isinstance(h, dict):
            _fail("each hypothesis must be an object")
        missing = sorted(_REQUIRED_HYPOTHESIS - set(h))
        if missing:
            _fail(f"hypothesis missing fields: {', '.join(missing)}")
        extras = set(h) - _REQUIRED_HYPOTHESIS
        if extras:
            if strict_untrusted or extras - _LEGACY_DISCARDED:
                _fail("unknown or executable hypothesis fields")
            discarded += len(extras)
        hid = _identity(h["id"], "hypothesis id")
        if hid in ids:
            _fail(f"duplicate hypothesis id: {hid!r}")
        ids.add(hid)
        prior = h["prior"]
        if (
            type(prior) not in (int, float)
            or not 0 < prior < 1
            or not math.isfinite(prior)
        ):
            _fail(f"{hid}.prior must be finite and between 0 and 1")
        if (
            type(h["claim_type"]) is not str
            or h["claim_type"] not in _ALLOWED_CLAIM_TYPES
        ):
            _fail(f"{hid}.claim_type is unsupported")
        if type(h["direction"]) is not str or h["direction"] not in _ALLOWED_DIRECTIONS:
            _fail(f"{hid}.direction is unsupported")
        preds = h["predictions"]
        if not isinstance(preds, list) or not 1 <= len(preds) <= 40:
            _fail(f"{hid}.predictions requires a bounded list")
        parsed_predictions = []
        for pred in preds:
            if not isinstance(pred, dict) or set(pred) != {
                "observation_id",
                "expected",
                "direction",
            }:
                _fail(f"{hid} prediction has unknown or missing fields")
            if (
                type(pred["direction"]) is not str
                or pred["direction"] not in _ALLOWED_PREDICTION_DIRECTIONS
            ):
                _fail(f"{hid} prediction direction is unsupported")
            parsed_predictions.append(
                {
                    "observation_id": _identity(
                        pred["observation_id"], "observation_id"
                    ),
                    "expected": _text(pred["expected"], "prediction expected"),
                    "direction": pred["direction"],
                }
            )
        clean.append(
            {
                "id": hid,
                "label": _text(h["label"], f"{hid}.label"),
                "claim_type": h["claim_type"],
                "direction": h["direction"],
                "target_product": _text(h["target_product"], f"{hid}.target"),
                "prior": float(prior),
                "mechanism": _text_list(h["mechanism"], f"{hid}.mechanism"),
                "predictions": parsed_predictions,
                "falsifiers": _text_list(h["falsifiers"], f"{hid}.falsifiers"),
                "rationale": _text(h["rationale"], f"{hid}.rationale"),
                "source_refs": _text_list(
                    h["source_refs"],
                    f"{hid}.source_refs",
                    allow_empty=True,
                ),
            }
        )
    if abs(math.fsum(h["prior"] for h in clean) - 1.0) > 1e-6:
        _fail("hypothesis priors must sum to 1.0")
    if "null_or_transient" not in {h["claim_type"] for h in clean}:
        _fail("a null_or_transient hypothesis is required")
    uncertainties = _text_list(
        raw.get("uncertainties", []), "uncertainties", allow_empty=True, max_items=40
    )
    return {
        "schema": SCHEMA,
        "case_id": given_case,
        "proposer": proposer,
        "hypotheses": clean,
        "uncertainties": uncertainties,
        "validation": {
            "status": "validated_untrusted_proposal",
            "llm_can_not_set_posterior": True,
            "proposer_claim_verified": False,
            "untrusted_authority_fields_discarded": discarded,
            "tool_execution_allowed": False,
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
        },
    }


def apply(doc: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(doc, dict):
        _fail("RFA document required")
    context = doc.get("context") or {}
    if not isinstance(context, dict):
        _fail("RFA context must be a mapping")
    trusted_case = context.get("case_id") or doc.get("case_id")
    if not trusted_case:
        _fail("trusted RFA case_id required before hypothesis ingestion")
    if (
        context.get("case_id")
        and doc.get("case_id")
        and context["case_id"] != doc["case_id"]
    ):
        _fail("conflicting RFA case_id values")
    validated = validate_proposal(proposal, case_id=trusted_case, strict_untrusted=True)
    out = deepcopy(doc)
    out["hypotheses"] = validated
    # Stale evaluated evidence/recommendations are not a new authority.
    for name in ("brief", "bayes", "answer", "exploration"):
        out.pop(name, None)
    out["new_risk_authorized"] = False
    out["broker_execution_allowed"] = False
    out["tool_execution_allowed"] = False
    if "gate" in out:
        out["gate"] = {
            "act": False,
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
            "reason_codes": ["untrusted_hypothesis_not_an_approval"],
        }
    if "execution_gate" in out:
        out["execution_gate"] = {
            "paper_plan_valid": False,
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
            "reason_codes": ["untrusted_hypothesis_not_an_execution_approval"],
        }
    if "order_plan" in out:
        out["order_plan"] = {
            "status": "not_ready",
            "orders": [],
            "order_submission_authorized": False,
            "new_risk_authorized": False,
            "broker_execution_allowed": False,
            "reason_code": "untrusted_hypothesis_cannot_reuse_order_intents",
        }
    return out
