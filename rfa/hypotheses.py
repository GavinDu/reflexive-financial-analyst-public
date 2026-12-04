"""Validate and attach untrusted LLM hypothesis proposals.

The LLM proposes competing explanations; this module never evaluates them and
never accepts posterior, approval, or tradeability fields from the proposer.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

SCHEMA = "rfa/hypothesis-proposal/1"
_REQUIRED_HYPOTHESIS = {
    "id", "label", "claim_type", "direction", "target_product", "prior",
    "mechanism", "predictions", "falsifiers", "rationale", "source_refs",
}
_ALLOWED_CLAIM_TYPES = {"mechanism", "null_or_transient", "alternative"}
_ALLOWED_DIRECTIONS = {"bullish", "bearish", "neutral", "mixed"}


def _fail(message: str) -> None:
    raise ValueError(f"invalid hypothesis proposal: {message}")


def validate_proposal(raw: dict[str, Any], *, case_id: str | None = None) -> dict[str, Any]:
    if not isinstance(raw, dict):
        _fail("proposal must be an object")
    if raw.get("schema") != SCHEMA:
        _fail(f"schema must be {SCHEMA!r}")
    if case_id and raw.get("case_id") != case_id:
        _fail("case_id does not match the RFA context")
    hypotheses = raw.get("hypotheses")
    if not isinstance(hypotheses, list) or len(hypotheses) < 2:
        _fail("at least two competing hypotheses are required")
    ids: set[str] = set()
    total_prior = 0.0
    clean: list[dict[str, Any]] = []
    for h in hypotheses:
        if not isinstance(h, dict):
            _fail("each hypothesis must be an object")
        missing = sorted(_REQUIRED_HYPOTHESIS - set(h))
        if missing:
            _fail(f"hypothesis missing fields: {', '.join(missing)}")
        hid = str(h["id"])
        if not hid or hid in ids:
            _fail(f"duplicate or empty hypothesis id: {hid!r}")
        ids.add(hid)
        prior = h["prior"]
        if not isinstance(prior, (int, float)) or not 0 < float(prior) < 1:
            _fail(f"{hid}.prior must be between 0 and 1")
        total_prior += float(prior)
        if h["claim_type"] not in _ALLOWED_CLAIM_TYPES:
            _fail(f"{hid}.claim_type is unsupported")
        if h["direction"] not in _ALLOWED_DIRECTIONS:
            _fail(f"{hid}.direction is unsupported")
        if not isinstance(h["mechanism"], list) or not h["mechanism"]:
            _fail(f"{hid}.mechanism must be non-empty")
        if not isinstance(h["predictions"], list) or not h["predictions"]:
            _fail(f"{hid}.predictions must be non-empty")
        if not isinstance(h["falsifiers"], list) or not h["falsifiers"]:
            _fail(f"{hid}.falsifiers must be non-empty")
        if not isinstance(h["source_refs"], list):
            _fail(f"{hid}.source_refs must be a list")
        predictions = []
        for p in h["predictions"]:
            if not isinstance(p, dict) or not p.get("observation_id") or not p.get("expected"):
                _fail(f"{hid} predictions need observation_id and expected")
            if p.get("direction") not in {"positive_for_hypothesis", "negative_for_hypothesis", "neutral"}:
                _fail(f"{hid} prediction direction is unsupported")
            predictions.append({
                "observation_id": str(p["observation_id"]),
                "expected": str(p["expected"]),
                "direction": p["direction"],
            })
        # Copy only proposal fields. In particular, discard any attempted
        # posterior/approved/tradeable/order fields from an LLM response.
        clean.append({
            "id": hid,
            "label": str(h["label"]),
            "claim_type": h["claim_type"],
            "direction": h["direction"],
            "target_product": str(h["target_product"]),
            "prior": float(prior),
            "mechanism": [str(x) for x in h["mechanism"]],
            "predictions": predictions,
            "falsifiers": [str(x) for x in h["falsifiers"]],
            "rationale": str(h["rationale"]),
            "source_refs": [str(x) for x in h["source_refs"]],
        })
    if abs(total_prior - 1.0) > 1e-6:
        _fail(f"hypothesis priors must sum to 1.0, got {total_prior:.6f}")
    claim_types = {h["claim_type"] for h in clean}
    if "null_or_transient" not in claim_types:
        _fail("a null_or_transient hypothesis is required")
    return {
        "schema": SCHEMA,
        "case_id": str(raw["case_id"]),
        "proposer": deepcopy(raw.get("proposer") or {"name": "unidentified"}),
        "hypotheses": clean,
        "uncertainties": [str(x) for x in raw.get("uncertainties", [])],
        "validation": {"status": "validated_untrusted_proposal", "llm_can_not_set_posterior": True},
    }


def apply(doc: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(doc)
    context = out.get("context") or {}
    case_id = context.get("case_id") or out.get("case_id")
    validated = validate_proposal(proposal, case_id=case_id)
    out["hypotheses"] = validated
    return out
