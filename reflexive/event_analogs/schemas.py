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

PUBLISHED_MODELS: dict[str, type[BaseModel]] = {
    "fact-schema.v1.schema.json": FactSchema,
    "decomposed-event.v1.schema.json": DecomposedEvent,
    "study-boundary.v1.schema.json": StudyBoundary,
    "study-policy.v1.schema.json": StudyPolicy,
    "event-study.v1.schema.json": EventStudy,
}


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """JSON Schemas for producers and consumers outside Python, keyed by file name."""
    out: dict[str, dict[str, Any]] = {}
    for name, model in PUBLISHED_MODELS.items():
        schema = model.model_json_schema(mode="validation")
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = f"{CONTRACT_VERSION}/{name}"
        out[name] = schema
    return out
