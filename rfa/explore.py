"""LLM-assisted research exploration for the RFA question pipeline.

The model proposes a research frame and competing hypotheses. It does not
produce posterior probabilities, approve trades, or replace the deterministic
Bayesian evaluator.
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from rfa.explore_contract import (
    bounded_untrusted_json,
    validate_exploration_envelope,
)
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
                        "required": [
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
                        ],
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "claim_type": {
                                "type": "string",
                                "enum": [
                                    "mechanism",
                                    "null_or_transient",
                                    "alternative",
                                ],
                            },
                            "direction": {
                                "type": "string",
                                "enum": ["bullish", "bearish", "neutral", "mixed"],
                            },
                            "target_product": {"type": "string"},
                            "prior": {
                                "type": "number",
                                "minimum": 0.001,
                                "maximum": 0.999,
                            },
                            "mechanism": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                            },
                            "predictions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": [
                                        "observation_id",
                                        "expected",
                                        "direction",
                                    ],
                                    "properties": {
                                        "observation_id": {"type": "string"},
                                        "expected": {"type": "string"},
                                        "direction": {
                                            "type": "string",
                                            "enum": [
                                                "positive_for_hypothesis",
                                                "negative_for_hypothesis",
                                                "neutral",
                                            ],
                                        },
                                    },
                                },
                                "minItems": 1,
                            },
                            "falsifiers": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1,
                            },
                            "rationale": {"type": "string"},
                            "source_refs": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                    },
                },
                "uncertainties": {"type": "array", "items": {"type": "string"}},
            },
        },
        "exploration": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "framing",
                "decomposition",
                "horizon_windows",
                "hidden_factors",
                "evidence_requests",
                "follow_up_questions",
                "uncertainty_notes",
            ],
            "properties": {
                "framing": {"type": "string"},
                "decomposition": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "label", "test"],
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "test": {"type": "string"},
                        },
                    },
                },
                "horizon_windows": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                },
                "hidden_factors": {"type": "array", "items": {"type": "string"}},
                "evidence_requests": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "family", "query", "priority"],
                        "properties": {
                            "id": {"type": "string"},
                            "family": {"type": "string"},
                            "query": {"type": "string"},
                            "priority": {
                                "type": "string",
                                "enum": ["required", "high", "medium", "low"],
                            },
                        },
                    },
                },
                "follow_up_questions": {"type": "array", "items": {"type": "string"}},
                "uncertainty_notes": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}

_SYSTEM = """You are the research-planning layer of a financial analysis system. Turn one market question into a disciplined exploration plan. Your output is an untrusted hypothesis proposal, not an answer or trade recommendation.

Use the reasoning pattern: separate nominal price effects from real repricing; compare 10-, 20-, and 30-year windows when relevant; split the sample into regimes; test textbook drivers; quantify residuals; search for structural or hidden factors; and state falsifiers. For every question, retain a null or transient explanation and at least one alternative mechanism. Do not invent observations, prices, sources, or facts. Do not output posterior probabilities, confidence, approval, tradeability, allocations, or orders. Priors must sum exactly to 1.0. Use only the allowed claim_type and direction values."""


def _client_response(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    effort: str,
    max_completion_tokens: int,
) -> Any:
    return client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "rfa_exploration",
                "strict": True,
                "schema": _JSON_SCHEMA,
            },
        },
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
    return bounded_untrusted_json(content)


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
    return (
        "Create a research exploration for this RFA case. Improve or replace the deterministic hypotheses when the question requires it. If the question concerns a long-run price level, explicitly decompose nominal inflation from real repricing and propose 10-year, 20-year, and 30-year tests. If it concerns a shock or event, specify pre-event, event-window, and post-event tests. Make hidden factors observable through evidence requests. Return only the requested JSON schema.\n\nCASE:\n"
        + json.dumps(context, ensure_ascii=False, indent=2)
    )


def apply(
    doc: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    max_completion_tokens: int = 9000,
    client: Any | None = None,
) -> dict[str, Any]:
    """Call the LLM proposer, validate its hypotheses, and attach exploration metadata."""
    if client is None:
        from openai import OpenAI

        client = OpenAI()
    q = doc.get("question") or {}
    case_id = (
        (doc.get("context") or {}).get("case_id")
        or q.get("case_id")
        or doc.get("case_id", "")
    )
    if not case_id:
        raise ValueError(
            "rfa-explore requires a question document with context.case_id"
        )
    if (
        type(model) is not str
        or not 1 <= len(model) <= 128
        or type(effort) is not str
        or effort not in {"low", "medium", "high", "xhigh", "max"}
        or type(max_completion_tokens) is not int
        or not 100 <= max_completion_tokens <= 12000
    ):
        raise ValueError("invalid bounded LLM exploration request")
    response = _client_response(
        client,
        model,
        [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _prompt(doc)},
        ],
        effort,
        max_completion_tokens,
    )
    raw = _content(response)
    # Provider-side response_format is NOT a parser/security guarantee.
    # Check every nested field, not only hypotheses/priors.
    plan_proposal, plan_data = validate_exploration_envelope(raw)
    # Trusted metadata LAST: never let **raw_proposal override signed caller
    # context or impersonate a human/model provenance authority.
    proposal = {
        **plan_proposal,
        "schema": "rfa/hypothesis-proposal/1",
        "case_id": case_id,
        "proposer": {"name": "rfa-explore-llm", "model": model, "effort": effort},
    }
    validated = validate_proposal(proposal, case_id=case_id)
    out = deepcopy(doc)
    out["hypotheses"] = validated
    out["exploration"] = {
        "schema": SCHEMA,
        "case_id": case_id,
        "model": model,
        "effort": effort,
        "status": "validated_untrusted_plan",
        **plan_data,
        "data_only": True,
        "model_evidence_eligible": False,
        "tool_execution_allowed": False,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
        "guardrails": [
            "LLM cannot set posterior",
            "LLM cannot authorize trades",
            "deterministic family-capped Bayesian evaluation remains downstream",
        ],
    }
    # An old user-supplied approval in the input document must not emerge
    # from this LLM producer as if the model reissued/ratified it.
    out["new_risk_authorized"] = False
    out["broker_execution_allowed"] = False
    out["tool_execution_allowed"] = False
    for node in ("gate", "execution_gate", "order_plan"):
        # A malformed but truthy inherited gate/order alias must not be
        # forwarded unchanged just because it is not a dictionary.
        if node not in out:
            continue
        if node == "gate":
            out[node] = {
                "act": False,
                "new_risk_authorized": False,
                "broker_execution_allowed": False,
                "reason_codes": ["exploration_is_not_a_risk_approval"],
            }
        elif node == "execution_gate":
            out[node] = {
                "paper_plan_valid": False,
                "new_risk_authorized": False,
                "broker_execution_allowed": False,
                "reason_codes": ["exploration_is_not_an_execution_approval"],
            }
        else:
            out[node] = {
                "status": "not_ready",
                "orders": [],
                "new_risk_authorized": False,
                "broker_execution_allowed": False,
                "order_submission_authorized": False,
                "reason_code": "exploration_cannot_reuse_order_intents",
            }
    # A copied earlier brief must never announce ACT as an LLM-issued result.
    out.pop("brief", None)
    return out
