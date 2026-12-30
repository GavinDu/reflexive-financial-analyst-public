"""Published JSON Schemas for the cause-finder contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .contracts import (
    CONTRACT_VERSION,
    BigMove,
    CaseFile,
    CauseCheckPolicy,
    CauseList,
    CauseOccurrence,
    CauseReport,
    ForwardCount,
    ToldReason,
    TopicCounts,
)

PUBLISHED_MODELS: dict[str, type[BaseModel]] = {
    "big-move.v1.schema.json": BigMove,
    "cause-list.v1.schema.json": CauseList,
    "cause-occurrence.v1.schema.json": CauseOccurrence,
    "topic-counts.v1.schema.json": TopicCounts,
    "cause-check-policy.v1.schema.json": CauseCheckPolicy,
    "cause-report.v1.schema.json": CauseReport,
    "told-reason.v1.schema.json": ToldReason,
    "case-file.v1.schema.json": CaseFile,
    "forward-count.v1.schema.json": ForwardCount,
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
