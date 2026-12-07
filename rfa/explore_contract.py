"""Strict local validation of *untrusted* LLM-generated exploration data.

Provider response_format=json_schema is a hint, NOT a security boundary.
No text or evidence query becomes a Python tool request or trade instruction.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rfa.hypotheses import _REQUIRED_HYPOTHESIS


class _ResearchData(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )


class DecompositionItem(_ResearchData):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_.-]*$")
    label: str = Field(min_length=1, max_length=256)
    test: str = Field(min_length=1, max_length=2048)


class EvidenceRequest(_ResearchData):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_.-]*$")
    family: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    query: str = Field(min_length=1, max_length=2048)
    priority: Literal["required", "high", "medium", "low"]

    @model_validator(mode="after")
    def ensure_research_only_family(self):
        tokens = set(self.family.split("_"))
        if tokens & {
            "broker",
            "order",
            "approval",
            "execution",
            "tool",
            "trade",
            "permission",
            "credential",
            "secret",
        }:
            raise ValueError("evidence family is not a research data category")
        return self


class ExplorationPlan(_ResearchData):
    framing: str = Field(min_length=1, max_length=4000)
    decomposition: list[DecompositionItem] = Field(min_length=1, max_length=24)
    horizon_windows: list[str] = Field(min_length=2, max_length=10)
    hidden_factors: list[str] = Field(max_length=50)
    evidence_requests: list[EvidenceRequest] = Field(max_length=48)
    follow_up_questions: list[str] = Field(max_length=24)
    uncertainty_notes: list[str] = Field(max_length=24)

    @model_validator(mode="after")
    def coherent_data_plan(self):
        if len({p.id for p in self.decomposition}) != len(self.decomposition):
            raise ValueError("duplicate exploration decomposition ID")
        if len({p.id for p in self.evidence_requests}) != len(self.evidence_requests):
            raise ValueError("duplicate exploration evidence request ID")
        for column in (
            self.horizon_windows,
            self.hidden_factors,
            self.follow_up_questions,
            self.uncertainty_notes,
        ):
            if any(
                type(value) is not str or not value.strip() or len(value) > 2048
                for value in column
            ):
                raise ValueError("exploration arrays require bounded nonempty strings")
        return self


_HYPOTHESIS_TEXT = ("id", "label", "target_product", "rationale")
_HYPOTHESIS_TEXT_LISTS = ("mechanism", "falsifiers", "source_refs")
_PRED_KEYS = {"observation_id", "expected", "direction"}


def _text(value: Any, name: str, *, maximum: int = 2048) -> str:
    if type(value) is not str or not value.strip() or len(value) > maximum:
        raise ValueError("invalid untrusted LLM " + name)
    return value


def _text_list(
    value: Any, name: str, *, maximum: int = 40, allow_empty: bool = False
) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) > maximum
        or (not allow_empty and not value)
    ):
        raise ValueError("invalid untrusted LLM " + name)
    return [_text(text, name) for text in value]


def _strict_hypotheses(raw: dict) -> dict:
    """Fail closed on extra executable fields even if other RFA APIs strip them.

    A manual human-provided hypothesis may use the broader (strip) contract;
    this stricter one is for untrusted model generated responses only.
    """
    if not isinstance(raw, dict) or set(raw) != {"hypotheses", "uncertainties"}:
        raise ValueError("untrusted LLM proposal has unknown or missing fields")
    hypotheses = raw["hypotheses"]
    if not isinstance(hypotheses, list) or not 3 <= len(hypotheses) <= 12:
        raise ValueError("untrusted LLM hypotheses must be a bounded list")
    parsed = []
    for h in hypotheses:
        if not isinstance(h, dict) or set(h) != _REQUIRED_HYPOTHESIS:
            raise ValueError(
                "untrusted LLM hypothesis contains unknown or missing field"
            )
        if (
            type(h.get("prior")) not in (float, int)
            or not math.isfinite(h["prior"])
            or not 0 < float(h["prior"]) < 1
        ):
            raise ValueError("untrusted LLM hypothesis has invalid prior")
        clean = dict(h)
        for key in _HYPOTHESIS_TEXT:
            _text(clean[key], key)
        for key in _HYPOTHESIS_TEXT_LISTS:
            clean[key] = _text_list(clean[key], key, allow_empty=(key == "source_refs"))
        preds = clean["predictions"]
        if not isinstance(preds, list) or not 1 <= len(preds) <= 40:
            raise ValueError("invalid untrusted LLM prediction list")
        for pred in preds:
            if not isinstance(pred, dict) or set(pred) != _PRED_KEYS:
                raise ValueError(
                    "untrusted LLM prediction contains unknown or missing fields"
                )
            _text(pred["observation_id"], "observation_id")
            _text(pred["expected"], "expected")
        parsed.append(clean)
    uncertainties = _text_list(raw["uncertainties"], "uncertainties", allow_empty=True)
    return {"hypotheses": parsed, "uncertainties": uncertainties}


def validate_exploration_envelope(value: Any) -> tuple[dict, dict]:
    """Return ONLY the allowed untrusted plan and hypothesis data."""
    if not isinstance(value, dict) or set(value) != {"proposal", "exploration"}:
        raise ValueError("LLM exploration envelope contains unknown or missing fields")
    proposal = _strict_hypotheses(value["proposal"])
    plan = ExplorationPlan.model_validate(value["exploration"])
    # Produces only typed/validated data, not arbitrary nested tool objects.
    return proposal, plan.model_dump(mode="json")


def bounded_untrusted_json(payload: Any) -> dict:
    """Bound the raw untrusted payload before any deeper domain parsing."""
    if isinstance(payload, str):
        if len(payload.encode("utf-8")) > 256 * 1024:
            raise ValueError("LLM response exceeds bounded research payload")
        try:
            result = json.loads(
                payload,
                parse_constant=_reject_nonfinite,
                object_pairs_hook=_reject_duplicate_keys,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            if "duplicate untrusted LLM JSON key" in str(exc):
                raise
            raise ValueError("invalid untrusted LLM response JSON") from exc
    else:
        try:
            canonical = json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid non-JSON LLM data payload") from exc
        if len(canonical.encode("utf-8")) > 256 * 1024:
            raise ValueError("LLM response exceeds bounded research payload")
        result = payload
    if not isinstance(result, dict):
        raise ValueError("LLM exploration output must be a JSON object")
    return result


def _reject_nonfinite(value: str) -> None:
    raise ValueError("nonfinite LLM numeric constant: " + value)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate untrusted LLM JSON key: " + key)
        result[key] = value
    return result
