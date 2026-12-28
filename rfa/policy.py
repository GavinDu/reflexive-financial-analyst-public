"""Policy loading and recursive merge rules for the RFA document."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from rfa.book import add_targets_not_held


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if value is None:
            continue
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def apply(
    doc: dict[str, Any],
    policy_file: str | None = None,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    policy = deepcopy(defaults or {})
    if policy_file:
        loaded = yaml.safe_load(Path(policy_file).read_text()) or {}
        if not isinstance(loaded, dict):
            raise ValueError("policy YAML must contain a mapping")
        policy = _merge(policy, loaded)
    out = deepcopy(doc)
    out["policy"] = merged = _merge(out.get("policy") or {}, policy)
    allocation = merged.get("allocation", merged)
    target = allocation.get("target_weights") if isinstance(allocation, dict) else None
    book = out.get("book")
    if (
        isinstance(target, dict)
        and isinstance(book, dict)
        and isinstance(book.get("positions"), list)
    ):
        out["book"] = add_targets_not_held(book, target)
    return out
