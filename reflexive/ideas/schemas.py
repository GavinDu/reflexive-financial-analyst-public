"""Published JSON Schemas for the idea-discovery contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from .contracts import (
    CONTRACT_VERSION,
    IdeaBatch,
    IdeaRecord,
    SourceChannel,
    TryArchive,
    TryRecord,
)
from .policy import DiscoveryPolicy
from .screen import BatchScreen

PUBLISHED_MODELS: dict[str, type[BaseModel]] = {
    "idea-record.v1.schema.json": IdeaRecord,
    "idea-batch.v1.schema.json": IdeaBatch,
    "try-record.v1.schema.json": TryRecord,
    "try-archive.v1.schema.json": TryArchive,
    "source-channel.v1.schema.json": SourceChannel,
    "discovery-policy.v1.schema.json": DiscoveryPolicy,
    "batch-screen.v1.schema.json": BatchScreen,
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
