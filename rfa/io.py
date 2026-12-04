"""JSON document contract shared by the rfa-* command line tools."""
from __future__ import annotations
import json
import math
import sys
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any, TextIO
SCHEMA = "rfa/1"
TOP_LEVEL_KEYS = (
    "schema", "asof", "book", "policy", "regime", "scenarios",
    "strategic", "context", "question", "evidence", "hypotheses", "bayes",
    "answer", "exploration", "proposal", "tax_costs", "gate", "brief",
    "quotes", "open_orders", "order_plan", "execution_gate", "anomalies",
)
def _clean(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value
def load_doc(source: str | TextIO) -> dict[str, Any]:
    if isinstance(source, str):
        candidate = Path(source)
        try:
            is_file = len(source) < 4096 and candidate.exists()
        except OSError:
            is_file = False
        raw = candidate.read_text() if is_file else source
    else:
        raw = source.read()
    doc = json.loads(raw or "{}")
    if not isinstance(doc, dict):
        raise ValueError("RFA input must be one JSON object")
    schema = doc.get("schema", SCHEMA)
    if schema != SCHEMA:
        raise ValueError(f"unsupported schema {schema!r}; expected {SCHEMA!r}")
    doc = deepcopy(doc)
    doc["schema"] = SCHEMA
    return doc
def dump_doc(doc: dict[str, Any], output: TextIO = sys.stdout) -> None:
    if not isinstance(doc, dict):
        raise TypeError("RFA document must be a dict")
    doc = _clean(doc)
    doc.setdefault("schema", SCHEMA)
    json.dump(doc, output, sort_keys=True, separators=(",", ":"))
    output.write("\n")
def replace_key(doc: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    out = deepcopy(doc)
    out[key] = value
    return out
