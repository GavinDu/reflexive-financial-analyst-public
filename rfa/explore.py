"""LLM-assisted research exploration for the RFA question pipeline.

The model proposes a research frame and competing hypotheses. It does not
produce posterior probabilities, approve trades, or replace the deterministic
Bayesian evaluator.
"""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from rfa.hypotheses import validate_proposal

SCHEMA = "rfa/exploration/1"
DEFAULT_MODEL = "gpt-6.1-sol"

_JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["proposal", "exploration"],
    "properties": {
        "proposal": {
            "type": "object",
            "additionalProperties": False,
            "required": ["hypotheses", "uncertainties"],
            "properties": {
                "hypotheses": {
                    "type": "array",
                    "minItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "label", "claim_type", "direction", "target_product", "prior", "mechanism", "predictions", "falsifiers", "rationale", "source_refs"],
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "claim_type": {"type": "string", "enum": ["mechanism", "null_or_transient", "alternative"]},
                            "direction": {"type": "string", "enum": ["bullish", "bearish", "neutral", "mixed"]},
                            "target_product": {"type": "string"},
                            "prior": {"type": "number", "minimum": 0.001, "maximum": 0.999},
                            "mechanism": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                            "predictions": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["observation_id", "expected", "direction"], "properties": {"observation_id": {"type": "string"}, "expected": {"type": "string"}, "direction": {"type": "string", "enum": ["positive_for_hypothesis", "negative_for_hypothesis", "neutral"]}}}, "minItems": 1},
                            "falsifiers": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                            "rationale": {"type": "string"},
                            "source_refs": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
                "uncertainties": {"type": "array", "items": {"type": "string"}},
            },
        },
        "exploration": {
            "type": "object",
            "additionalProperties": False,
            "required": ["framing", "decomposition", "horizon_windows", "hidden_factors", "evidence_requests", "follow_up_questions", "uncertainty_notes"],
            "properties": {
                "framing": {"type": "string"},
                "decomposition": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["id", "label", "test"], "properties": {"id": {"type": "string"}, "label": {"type": "string"}, "test": {"type": "string"}}}},
                "horizon_windows": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "hidden_factors": {"type": "array", "items": {"type": "string"}},
                "evidence_requests": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["id", "family", "query", "priority"], "properties": {"id": {"type": "string"}, "family": {"type": "string"}, "query": {"type": "string"}, "priority": {"type": "string", "enum": ["required", "high", "medium", "low"]}}}},
                "follow_up_questions": {"type": "array", "items": {"type": "string"}},
                "uncertainty_notes": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}

_SYSTEM = """You are the research-planning layer of a financial analysis system. Turn one market question into a disciplined exploration plan. Your output is an untrusted hypothesis proposal, not an answer or trade recommendation.

Use the reasoning pattern: separate nominal price effects from real repricing; compare 10-, 20-, and 30-year windows when relevant; split the sample into regimes; test textbook drivers; quantify residuals; search for structural or hidden factors; and state falsifiers. For every question, retain a null or transient explanation and at least one alternative mechanism. Do not invent observations, prices, sources, or facts. Do not output posterior probabilities, confidence, approval, tradeability, allocations, or orders. Priors must sum exactly to 1.0. Use only the allowed claim_type and direction values."""


def _client_response(client: Any, model: str, messages: list[dict[str, str]], effort: str, max_completion_tokens: int) -> Any:
    return client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_schema", "json_schema": {"name": "rfa_exploration", "strict": True, "schema": _JSON_SCHEMA}},
        max_completion_tokens=max_completion_tokens,
        # The installed OpenAI SDK validates its keyword arguments before
        # sending; the Manus proxy still expects provider-specific reasoning
        # at the top level, so forward it through extra_body.
        extra_body={"reasoning": {"effort": effort}},
    )


def _content(response: Any) -> dict[str, Any]:
    message = response.choices[0].message
    content = message.content
    if not content:
        raise ValueError("LLM exploration returned empty content")
    parsed = json.loads(content) if isinstance(content, str) else content
    if not isinstance(parsed, dict):
        raise ValueError("LLM exploration output must be a JSON object")
    return parsed


def _prompt(doc: dict[str, Any]) -> str:
    q = doc.get("question") or {}
    context = {
        "case_id": (doc.get("context") or {}).get("case_id", ""),
        "asof": doc.get("asof"),
        "question": q.get("text", ""),
        "kind": q.get("kind", "general_market_question"),
        "entities": q.get("entities", []),
        "deterministic_evidence_requests": q.get("evidence_requests", []),
        "existing_hypotheses": (doc.get("hypotheses") or {}).get("hypotheses", []),
    }
    return "Create a research exploration for this RFA case. Improve or replace the deterministic hypotheses when the question requires it. If the question concerns a long-run price level, explicitly decompose nominal inflation from real repricing and propose 10-year, 20-year, and 30-year tests. If it concerns a shock or event, specify pre-event, event-window, and post-event tests. Make hidden factors observable through evidence requests. Return only the requested JSON schema.\n\nCASE:\n" + json.dumps(context, ensure_ascii=False, indent=2)


def apply(doc: dict[str, Any], *, model: str = DEFAULT_MODEL, effort: str = "medium", max_completion_tokens: int = 9000, client: Any | None = None) -> dict[str, Any]:
    """Call the LLM proposer, validate its hypotheses, and attach exploration metadata."""
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    q = doc.get("question") or {}
    case_id = (doc.get("context") or {}).get("case_id") or q.get("case_id") or doc.get("case_id", "")
    if not case_id:
        raise ValueError("rfa-explore requires a question document with context.case_id")
    response = _client_response(client, model, [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": _prompt(doc)}], effort, max_completion_tokens)
    raw = _content(response)
    raw_proposal = raw.get("proposal")
    if not isinstance(raw_proposal, dict):
        raise ValueError("LLM exploration is missing proposal")
    proposal = {"schema": "rfa/hypothesis-proposal/1", "case_id": case_id, "proposer": {"name": "rfa-explore-llm", "model": model, "effort": effort}, **raw_proposal}
    validated = validate_proposal(proposal, case_id=case_id)
    out = deepcopy(doc)
    out["hypotheses"] = validated
    out["exploration"] = {"schema": SCHEMA, "case_id": case_id, "model": model, "effort": effort, "status": "validated_untrusted_plan", "framing": raw["exploration"]["framing"], "decomposition": raw["exploration"]["decomposition"], "horizon_windows": raw["exploration"]["horizon_windows"], "hidden_factors": raw["exploration"]["hidden_factors"], "evidence_requests": raw["exploration"]["evidence_requests"], "follow_up_questions": raw["exploration"]["follow_up_questions"], "uncertainty_notes": raw["exploration"]["uncertainty_notes"], "guardrails": ["LLM cannot set posterior", "LLM cannot authorize trades", "deterministic family-capped Bayesian evaluation remains downstream"]}
    return out
