"""Published JSON Schemas for the event-analog contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .contracts import (
    CONTRACT_VERSION,
    DecomposedEvent,
    EventStudy,
    FactSchema,
    StudyBoundary,
    StudyPolicy,
)
from .curve_contracts import CURVE_VERSION, CurvePolicy, ImpactCurveReport, ImpactKind

PUBLISHED_MODELS: dict[str, type[BaseModel]] = {
    "fact-schema.v1.schema.json": FactSchema,
    "decomposed-event.v1.schema.json": DecomposedEvent,
    "study-boundary.v1.schema.json": StudyBoundary,
    "study-policy.v1.schema.json": StudyPolicy,
    "event-study.v1.schema.json": EventStudy,
    "impact-kind.v1.schema.json": ImpactKind,
    "curve-policy.v1.schema.json": CurvePolicy,
    "impact-curve-report.v1.schema.json": ImpactCurveReport,
}
_CURVE_MODELS = (ImpactKind, CurvePolicy, ImpactCurveReport)


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """JSON Schemas for producers and consumers outside Python, keyed by file name."""
    out: dict[str, dict[str, Any]] = {}
    for name, model in PUBLISHED_MODELS.items():
        schema = model.model_json_schema(mode="validation")
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        version = CURVE_VERSION if model in _CURVE_MODELS else CONTRACT_VERSION
        schema["$id"] = f"{version}/{name}"
        out[name] = schema
    return out
