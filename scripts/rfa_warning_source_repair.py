"""Propose and stage exact-source dependency warning-precedence repairs.

A reviewed non-error rule is appended instead of prepended, so an existing
universal -W error rule keeps priority. This is a source change, NOT a
runtime monkey patch. Never apply to the original pinned environment.
Inspection is syntactic only: aliases may be rebound; review the actual
attribution, dependency ownership, call semantics and exact diff first.
Native mutations, other APIs, startup hooks and child processes are out of
scope. Staged copies are not qualification evidence or an approved wheel.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

MAX_SOURCE_BYTES = 8 * 1024 * 1024
ACTIONS = frozenset({"ignore", "default", "always", "all", "module", "once"})
APPEND_POS = {"filterwarnings": 5, "simplefilter": 3}


def _digest(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _read(path: Path) -> bytes:
    with path.open("rb") as handle:
        source = handle.read(MAX_SOURCE_BYTES + 1)
    if len(source) > MAX_SOURCE_BYTES:
        raise ValueError("dependency source exceeds bounded size")
    # ast column offsets are UTF-8 bytes. Refuse non-UTF-8 and BOM rather
    # than rewriting a file using the wrong byte offsets.
    source.decode("utf-8")
    if source.startswith(b"\xef\xbb\xbf"):
        raise ValueError("dependency source must be UTF-8 without BOM")
    return source


def _offset(lines: list[bytes], line: int, column: int) -> int:
    return sum(map(len, lines[:line - 1])) + column


def _span(lines: list[bytes], node: ast.AST) -> tuple[int, int]:
    return (_offset(lines, node.lineno, node.col_offset),
            _offset(lines, node.end_lineno, node.end_col_offset))


def _api(call: ast.Call, aliases: dict[str, str]) -> str | None:
    # Only explicit warnings.<api> or directly imported module-level aliases.
    # This is still syntactic: shadowed/rebound names require manual review.
    func = call.func
    if isinstance(func, ast.Name):
        return aliases.get(func.id)
    if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            and func.value.id == "warnings" and func.attr in APPEND_POS):
        return func.attr
    return None


def _edit(source: bytes, lines: list[bytes], call: ast.Call,
          aliases: dict[str, str]) -> dict | None:
    api = _api(call, aliases)
    if api is None or any(isinstance(arg, ast.Starred) for arg in call.args):
        return None
    if any(kw.arg is None for kw in call.keywords):
        return None
    keys = {kw.arg: kw.value for kw in call.keywords}
    if len(keys) != len(call.keywords):
        return None
    if call.args and "action" in keys:
        return None
    action = call.args[0] if call.args else keys.get("action")
    if (not isinstance(action, ast.Constant) or not isinstance(action.value, str)
            or action.value not in ACTIONS):
        return None
    pos = APPEND_POS[api]
    if len(call.args) > pos + 1 or (len(call.args) > pos and "append" in keys):
        return None
    append = call.args[pos] if len(call.args) > pos else keys.get("append")
    if append is not None:
        if not isinstance(append, ast.Constant) or append.value is not False:
            return None
        start, end = _span(lines, append)
        replacement = b"True"
    else:
        args = [*call.args, *call.keywords]
        if not args:
            return None
        last = max(args, key=lambda node: (node.end_lineno, node.end_col_offset))
        _, end = _span(lines, last)
        start = end
        replacement = b", append=True"
    call_start, call_end = _span(lines, call)
    return {
        "line": call.lineno, "column": call.col_offset, "api": api,
        "action": action.value,
        "binding_review_required": True,
        "old_call": source[call_start:call_end].decode("utf-8"),
        "new_call": (source[call_start:start] + replacement
                     + source[end:call_end]).decode("utf-8"),
        "start_byte": start, "end_byte": end,
        "replacement": replacement.decode("ascii"),
    }


def inspect_source(source: bytes) -> dict:
    tree = ast.parse(source.decode("utf-8"))
    lines = source.splitlines(keepends=True)
    aliases = {}
    for statement in tree.body:
        if (isinstance(statement, ast.ImportFrom)
                and statement.module == "warnings" and statement.level == 0):
            for name in statement.names:
                if name.name in APPEND_POS:
                    aliases[name.asname or name.name] = name.name
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            edit = _edit(source, lines, node, aliases)
            if edit is not None:
                candidates.append(edit)
    candidates.sort(key=lambda row: (row["line"], row["column"]))
    return {"source_sha256": _digest(source), "candidates": candidates,
            "review_required": True, "qualification_certified": False}


def stage_source(source: bytes, *, expected_sha256: str,
                 selections: list[tuple[int, int]]) -> tuple[bytes, dict]:
    """Stage only explicitly selected line/column identities on exact bytes."""
    report = inspect_source(source)
    if report["source_sha256"] != expected_sha256:
        raise ValueError("dependency source SHA-256 mismatch")
    if not selections or len(set(selections)) != len(selections):
        raise ValueError("explicit unique warning repair selections required")
    candidates = {(row["line"], row["column"]): row for row in report["candidates"]}
    if any(key not in candidates for key in selections):
        raise ValueError("selection is not a supported warning call")
    chosen = [candidates[key] for key in selections]
    ordered = sorted(chosen, key=lambda row: row["start_byte"], reverse=True)
    previous_start = len(source) + 1
    patched = source
    for row in ordered:
        start, end = row["start_byte"], row["end_byte"]
        if end >= previous_start:
            raise ValueError("overlapping warning repair selections")
        patched = patched[:start] + row["replacement"].encode("ascii") + patched[end:]
        previous_start = start
    # Syntax check only; never import or execute staged dependency source.
    ast.parse(patched.decode("utf-8"))
    return patched, {"source_sha256": expected_sha256,
                     "staged_sha256": _digest(patched), "edits": chosen,
                     "original_environment_modified": False,
                     "qualification_certified": False}


def _selection(value: str) -> tuple[int, int]:
    try:
        line, column = value.split(":")
        return int(line), int(column)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected LINE:UTF8_BYTE_COLUMN") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--select", type=_selection, action="append", default=[])
    parser.add_argument("--stage-output", type=Path)
    args = parser.parse_args()
    source = _read(args.source)
    if args.stage_output is None:
        if args.select or args.expected_sha256:
            parser.error("staging options require --stage-output")
        report = inspect_source(source)
    else:
        if not args.expected_sha256 or not args.select:
            parser.error("staging requires exact SHA-256 and explicit selections")
        if args.stage_output.resolve() == args.source.resolve():
            parser.error("refusing to overwrite original dependency")
        patched, report = stage_source(
            source, expected_sha256=args.expected_sha256, selections=args.select)
        with args.stage_output.open("xb") as handle:
            handle.write(patched)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
