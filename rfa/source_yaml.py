"""Shared bounded, duplicate-free YAML source parser; never executable authority.

Public RFA sidecars and portfolio loader consume the same exact safety
contract. Content hashes and source first-availability remain unverified.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

MAX_SOURCE_YAML_BYTES = 8 * 1024 * 1024
MAX_SOURCE_YAML_DEPTH = 64


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """SafeLoader with a finite nesting bound and scoped rejection reasons."""

    def __init__(self, stream, *, context: str = "book"):
        super().__init__(stream)
        self.context = context
        self._source_depth = 0

    def compose_node(self, parent, index):
        self._source_depth += 1
        try:
            if self._source_depth > MAX_SOURCE_YAML_DEPTH:
                raise ValueError(
                    f"{self.context} YAML nesting depth exceeds safety limit")
            return super().compose_node(parent, index)
        finally:
            self._source_depth -= 1


def _unique_mapping(loader: _UniqueKeySafeLoader, node, deep=False):
    loader.flatten_mapping(node)
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in seen:
                kind = ("portfolio" if loader.context == "book"
                        else loader.context)
                raise ValueError(f"duplicate {kind} YAML key: {key!r}")
            seen.add(key)
        except TypeError as exc:
            raise ValueError(
                f"unhashable {loader.context} YAML mapping key") from exc
    return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_source_yaml(path: str | Path, *, context: str = "book") -> Any:
    """Parse one non-executable bounded YAML document without key collision."""
    if context not in ("book", "RFA sidecar"):
        raise ValueError("unsupported research YAML source context")
    with Path(path).open("rb") as source:
        raw = source.read(MAX_SOURCE_YAML_BYTES + 1)
    if len(raw) > MAX_SOURCE_YAML_BYTES:
        raise ValueError(f"{context} YAML source exceeds bounded byte limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{context} YAML source must be valid UTF-8") from exc
    return yaml.load(
        text, Loader=lambda stream: _UniqueKeySafeLoader(stream, context=context))
