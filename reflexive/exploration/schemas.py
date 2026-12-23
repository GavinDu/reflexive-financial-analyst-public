"""Published JSON Schemas for the exploration contracts and outputs.

Kept apart from ``contracts`` so the input contracts import nothing from the
modules that compute verdicts (see docs/MODULE_BOUNDARIES.md).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from ..research.skill_contracts import SkillPanel
from .contracts import (
    CONTRACT_VERSION,
    ConditionSeries,
    PaperDigest,
    ProductionStrategy,
    StrategyReturns,
    StrategySpec,
)
from .evolution import EvolutionProposal
from .verdict import ExplorationVerdict

PUBLISHED_MODELS: dict[str, type[BaseModel]] = {
    "paper-digest.v1.schema.json": PaperDigest,
    "strategy-spec.v1.schema.json": StrategySpec,
    "strategy-returns.v1.schema.json": StrategyReturns,
    "production-strategy.v1.schema.json": ProductionStrategy,
    "condition-series.v1.schema.json": ConditionSeries,
    "skill-panel.v1.schema.json": SkillPanel,
    "exploration-verdict.v1.schema.json": ExplorationVerdict,
    "evolution-proposal.v1.schema.json": EvolutionProposal,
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
