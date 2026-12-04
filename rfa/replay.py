"""Thin replay CLI adapter; performs no quant evaluation in the frontend."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from reflexive.research.replay import record_bundle, verify_bundle


def record(doc: dict, *, directory: str | Path, steps: list[str],
           files: str | Path | None = None) -> dict:
    inputs = {}
    if files:
        inputs = json.loads(Path(files).read_text())
        if not isinstance(inputs, dict):
            raise ValueError("replay file inventory must be a JSON object")
    result = record_bundle(doc, directory=directory, steps=steps,
                           attachments=inputs)
    out = deepcopy(doc)
    out["replay"] = result
    return out


def verify(*, bundle: str | Path, expected_sha256: str) -> dict:
    result = verify_bundle(bundle, expected_sha256=expected_sha256)
    return {"schema": "rfa/1", "replay": result,
            "broker_execution_allowed": False}
