"""RFA research-only monitoring adapter, not an executable risk gate."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import yaml

from reflexive.platform.monitoring import (
    MonitoringPolicy,
    evaluate_monitoring,
)


def apply(doc: dict, *, snapshot_path: str | Path,
          policy_path: str | Path, now: str | None = None) -> dict:
    observation = json.loads(Path(snapshot_path).read_text())
    settings = yaml.safe_load(Path(policy_path).read_text())
    if not isinstance(observation, dict) or not isinstance(settings, dict):
        raise ValueError("monitoring snapshot and policy must be mappings")  # noqa: TRY004
    policy = MonitoringPolicy.model_validate(settings)
    stamp = now or doc.get("asof")
    if not stamp:
        raise ValueError("monitoring replay requires an explicit clock")
    result = evaluate_monitoring(observation, policy, now=stamp)
    out = deepcopy(doc)
    out["monitoring"] = {
        **result, "snapshot_source": str(snapshot_path),
        "policy_source": str(policy_path),
        "promotion_authorized": False,
    }
    return out
