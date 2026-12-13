"""Strict, bounded YAML decoding for local research assumptions.

Prohibits silently duplicated keys and aliases; this does not prove original
source custody, completeness, legal authority, or historical availability.
"""

from __future__ import annotations

from typing import Any

import yaml


class _StrictMappingLoader(yaml.SafeLoader):
    def construct_mapping(
        self, node: yaml.nodes.MappingNode, deep: bool = False
    ) -> dict:
        if not isinstance(node, yaml.MappingNode):
            raise ValueError("strict YAML source mapping is required")  # noqa: TRY004
        self.flatten_mapping(node)
        seen: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if type(key) is not str or not key or key != key.strip():
                raise ValueError("strict YAML requires nonblank string keys")
            if key in seen:
                raise ValueError(f"duplicate strict YAML key: {key}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def decode_strict_yaml(raw: bytes, *, context: str) -> Any:
    """Parse one UTF-8 YAML document, with no anchors, aliases or dup keys.

    Byte length and regular-file authenticity must be enforced by caller.
    """
    if type(raw) is not bytes:
        raise ValueError(f"{context} must be raw bytes")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{context} requires valid UTF-8") from exc
    if "\x00" in text:
        raise ValueError(f"{context} source contains NUL")
    try:
        for token in yaml.scan(text):
            if isinstance(token, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken)):
                raise ValueError(f"{context} YAML aliases and anchors are forbidden")  # noqa: TRY004
        # PyYAML follows YAML 1.1 and otherwise turns bare yes/on/off/no
        # into booleans. Require canonical true/false to make provenance
        # auditable instead of silently coercing ambiguous human text.
        for event in yaml.parse(text):
            if (
                isinstance(event, yaml.events.ScalarEvent)
                and event.style is None
                and event.value.lower() in {"yes", "no", "on", "off", "y", "n"}
            ):
                raise ValueError(f"{context} ambiguous YAML boolean text denied")
        # Reject multiple independent documents, not just the first.
        return yaml.load(text, Loader=_StrictMappingLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid {context} YAML source") from exc
