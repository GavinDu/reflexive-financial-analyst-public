"""JSON document contract shared by all installed rfa-* command line tools.

A serialized research document is never a release or broker authorization.
Reject ambiguous/non-finite JSON before any of its fields reach a domain gate.
"""
from __future__ import annotations

import json
import math
import sys
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any, TextIO

from rfa.source_files import read_regular_source

SCHEMA = "rfa/1"
# A generous research-document cap (not the narrower 256-KiB LLM payload cap).
MAX_RFA_INPUT_BYTES = 8 * 1024 * 1024
TOP_LEVEL_KEYS = (
    "schema", "asof", "book", "policy", "regime", "scenarios",
    "strategic", "context", "question", "evidence", "hypotheses", "bayes",
    "answer", "exploration", "proposal", "tax_costs", "gate", "brief",
    "quotes", "open_orders", "order_plan", "execution_gate", "anomalies",
)


def _clean(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite RFA output number")
    if isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise ValueError("RFA output mapping keys must be strings")
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate RFA JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite RFA JSON number: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_nonfinite(value)
    return number


def _read_json_path(path: str | Path) -> str:
    """Read only an unchanged bounded regular source descriptor.

    Reuse the same local source-boundary as YAML, calendar and CSV. This
    is neither an original vendor source attestation nor broker authority.
    """
    try:
        data = read_regular_source(
            path, context="RFA JSON", max_bytes=MAX_RFA_INPUT_BYTES)
    except ValueError as exc:
        if "exceeds bounded byte limit" in str(exc):
            # Preserve the existing public JSON input-size diagnostic.
            raise ValueError("RFA JSON document exceeds input byte limit") from exc
        raise
    try:
        return data.decode("utf-8")
    except UnicodeError as exc:
        raise ValueError("invalid RFA JSON UTF-8") from exc


def _require_text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("RFA JSON document must be UTF-8 text")
    return value


def _require_object(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("RFA input must be one JSON object")
    return value


def _read_bounded(source: str | TextIO) -> str:
    if isinstance(source, str):
        try:
            is_file = len(source) < 4096 and Path(source).is_file()
        except (OSError, ValueError):
            is_file = False
        if is_file:
            return _read_json_path(Path(source))
        raw = source
    else:
        # A bounded read prevents an untrusted stdin/stream from exhausting RAM.
        raw = source.read(MAX_RFA_INPUT_BYTES + 1)
    try:
        raw = _require_text(raw)
    except TypeError as exc:
        raise ValueError(str(exc)) from None
    try:
        size = len(raw.encode("utf-8"))
    except UnicodeError as exc:
        raise ValueError("invalid RFA JSON UTF-8") from exc
    if size > MAX_RFA_INPUT_BYTES:
        raise ValueError("RFA JSON document exceeds input byte limit")
    return raw


def load_json_object(source: str | Path | TextIO) -> dict[str, Any]:
    """Parse an unambiguous bounded JSON object without imposing rfa/1.

    Quoted market sidecars are data, never independently witnessed prices or
    release authorization. Path explicitly means filesystem input, not JSON.
    """
    if isinstance(source, Path):
        raw = _read_json_path(source)
    else:
        raw = _read_bounded(source)
    try:
        parsed = json.loads(
            raw or "{}",
            object_pairs_hook=_unique_pairs,
            parse_constant=_reject_nonfinite,
            parse_float=_finite_float,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid RFA JSON document") from exc
    try:
        return _require_object(parsed)
    except TypeError as exc:
        raise ValueError(str(exc)) from None


def load_doc(source: str | TextIO) -> dict[str, Any]:
    """Parse one bounded, unambiguous RFA document; no executable semantics."""
    doc = load_json_object(source)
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
    # Validate and render before emitting *any* bytes. Streaming json.dump
    # could leave a believable partial RFA record after a deep JSON error.
    rendered = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
    output.write(rendered + "\n")


def replace_key(doc: dict[str, Any], key: str, value: Any) -> dict[str, Any]:
    out = deepcopy(doc)
    out[key] = value
    return out
