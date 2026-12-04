"""Shared bounded, duplicate-free YAML source parser; never executable authority.

Public RFA sidecars and portfolio loader consume the same exact safety
contract. Content hashes and source first-availability remain unverified.
"""
from __future__ import annotations

import os
from pathlib import Path
import stat
from typing import Any

import yaml

MAX_SOURCE_YAML_BYTES = 8 * 1024 * 1024
MAX_SOURCE_YAML_DEPTH = 64
# Expanded logical visits, not just unique Python object identities: a
# tiny alias graph can otherwise represent an exponential downstream tree.
MAX_SOURCE_YAML_EXPANDED_NODES = 250_000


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
    # PyYAML's merge-key flattening can recursively expand YAML aliases
    # *before* our constructed-graph budget runs. Reject merges at the node
    # boundary; explicit named source fields are required for auditability.
    if any(key.tag == "tag:yaml.org,2002:merge" for key, _ in node.value):
        raise ValueError(f"{loader.context} YAML merge aliases are not allowed")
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


def _validate_alias_graph(value: Any, context: str) -> None:
    """Deny cycles and bounded-depth alias expansion before domain loading."""
    active: set[int] = set()
    visits = 0

    def walk(node: Any, depth: int) -> None:
        nonlocal visits
        if depth > MAX_SOURCE_YAML_DEPTH:
            raise ValueError(f"{context} YAML expanded nesting depth exceeded")
        visits += 1
        if visits > MAX_SOURCE_YAML_EXPANDED_NODES:
            raise ValueError(f"{context} YAML expanded node budget exceeded")
        if not isinstance(node, (dict, list)):
            return
        if id(node) in active:
            raise ValueError(f"{context} YAML cyclic alias graph refused")
        active.add(id(node))
        try:
            if isinstance(node, dict):
                for key, item in node.items():
                    walk(key, depth + 1)
                    walk(item, depth + 1)
            else:
                for item in node:
                    walk(item, depth + 1)
        finally:
            active.remove(id(node))

    walk(value, 0)



def _read_pinned_source(path: str | Path, context: str) -> bytes:
    """Read only an unchanged single-link regular file; not source custody.

    O_NONBLOCK avoids waiting for a named pipe before its type is checked.
    O_NOFOLLOW protects the final path component; parent-directory symlink
    policy and original vendor timestamps are outside this local boundary.
    """
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_NONBLOCK"):
        raise ValueError(f"{context} YAML safe source descriptor unsupported")
    source_path = os.fspath(path)
    flags = (os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
             | getattr(os, "O_CLOEXEC", 0))
    try:
        fd = os.open(source_path, flags)
    except OSError as exc:
        raise ValueError(f"{context} YAML linked or unsafe source path") from exc
    try:
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise ValueError(f"{context} YAML linked or non-regular source refused")
            if before.st_size < 0 or before.st_size > MAX_SOURCE_YAML_BYTES:
                raise ValueError(f"{context} YAML source exceeds bounded byte limit")
            chunks: list[bytes] = []
            remaining = MAX_SOURCE_YAML_BYTES + 1
            while remaining > 0:
                chunk = os.read(fd, min(remaining, 1024 * 1024))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks)
            after = os.fstat(fd)
            named = os.stat(source_path, follow_symlinks=False)
        except OSError as exc:
            raise ValueError(f"{context} YAML unsafe source read") from exc
        if (before.st_dev, before.st_ino, before.st_size,
                before.st_mtime_ns, before.st_ctime_ns, before.st_nlink) != (
                after.st_dev, after.st_ino, after.st_size,
                after.st_mtime_ns, after.st_ctime_ns, after.st_nlink):
            raise ValueError(f"{context} YAML source changed during read")
        if (not stat.S_ISREG(named.st_mode)
                or (named.st_dev, named.st_ino) !=
                (after.st_dev, after.st_ino)):
            raise ValueError(f"{context} YAML source changed during read")
        if len(raw) > MAX_SOURCE_YAML_BYTES:
            raise ValueError(f"{context} YAML source exceeds bounded byte limit")
        if len(raw) != after.st_size:
            raise ValueError(f"{context} YAML source changed during read")
        return raw
    finally:
        os.close(fd)


def load_source_yaml(path: str | Path, *, context: str = "book") -> Any:
    """Parse one non-executable bounded YAML document without key collision."""
    if context not in ("book", "RFA sidecar"):
        raise ValueError("unsupported research YAML source context")
    raw = _read_pinned_source(path, context)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{context} YAML source must be valid UTF-8") from exc
    try:
        value = yaml.load(
            text, Loader=lambda stream: _UniqueKeySafeLoader(
                stream, context=context))
    except yaml.constructor.ConstructorError as exc:
        # PyYAML's SafeLoader may reject a recursive mapping alias during
        # construction, before our post-parse graph check can run. Normalize
        # both rejection paths into a stable public source contract.
        if "unconstructable recursive node" in str(exc):
            raise ValueError(f"{context} YAML cyclic alias graph refused") from exc
        raise ValueError(f"{context} YAML invalid source constructor") from exc
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"{context} YAML invalid or unsafe source") from exc
    _validate_alias_graph(value, context)
    return value
