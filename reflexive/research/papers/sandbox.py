"""Static isolation checks for paper-derived candidate code.

Every candidate the paper pipeline builds must live under
``reflexive.research.sandbox_candidates`` and pass a static AST check before
it is evaluated. The check refuses code that could reach the network, the
filesystem, subprocesses, brokers, the live platform, the registry or the
approval machinery, because a candidate that can write the registry can
promote itself.

This is a static guard, not an operating-system sandbox. It stops the
ordinary ways generated code goes wrong; it does not stop deliberately
obfuscated code. Run the pipeline without broker credentials regardless.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

SANDBOX_PACKAGE = "reflexive.research.sandbox_candidates"

FORBIDDEN_IMPORT_ROOTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "io",
        "tempfile",
        "pickle",
        "marshal",
        "ctypes",
        "importlib",
        "builtins",
        "multiprocessing",
        "threading",
        "asyncio",
        "urllib",
        "http",
        "requests",
        "httpx",
        "aiohttp",
        "sqlite3",
        "yfinance",
        "fredapi",
        "openai",
        "google",
        "rfa",
        "data_loader",
    }
)
FORBIDDEN_IMPORT_PREFIXES = (
    "reflexive.platform",
    "reflexive.research.execution",
    "reflexive.research.registry",
    "reflexive.research.approvals",
    "reflexive.research.papers",
    "reflexive.research.broker_boundary",
    "reflexive.research.paper_",  # paper-trading ledgers
    "reflexive.bayes.investigate",
)
FORBIDDEN_CALLS = frozenset(
    {"open", "exec", "eval", "compile", "__import__", "globals", "breakpoint", "input"}
)


def _module_name(target: str) -> str:
    return target.rsplit(".", 1)[0]


def source_path(target: str) -> Path:
    spec = importlib.util.find_spec(_module_name(target))
    if spec is None or not spec.origin or not Path(spec.origin).is_file():
        raise ValueError(f"cannot locate source for {target!r}")
    return Path(spec.origin)


def _blocked(module: str) -> bool:
    root = module.split(".", 1)[0]
    return root in FORBIDDEN_IMPORT_ROOTS or any(
        module == p.rstrip(".") or module.startswith(p) for p in FORBIDDEN_IMPORT_PREFIXES
    )


def check_source(source: str) -> list[str]:
    """Violations found in candidate source text (empty list = clean)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax_error: {exc.msg}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _blocked(alias.name):
                    problems.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append("relative_import_outside_sandbox_check")
            elif node.module and _blocked(node.module):
                problems.append(f"forbidden_import: {node.module}")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else None
            if name in FORBIDDEN_CALLS:
                problems.append(f"forbidden_call: {name}")
            if isinstance(fn, ast.Attribute) and fn.attr in {
                "to_csv",
                "to_parquet",
                "to_pickle",
                "to_json",
                "write_text",
                "write_bytes",
                "system",
                "popen",
            }:
                problems.append(f"forbidden_call: .{fn.attr}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and (
            node.attr not in {"__name__", "__doc__", "__init__"}
        ):
            problems.append(f"dunder_access: {node.attr}")
    return sorted(set(problems))


def check_target(target: str) -> list[str]:
    """Location and static-content check for a candidate target."""
    if not isinstance(target, str) or "." not in target:
        return ["invalid_target"]
    if not target.startswith(SANDBOX_PACKAGE + "."):
        return ["target_outside_sandbox_package"]
    try:
        path = source_path(target)
    except (ValueError, ImportError):
        return ["target_source_missing"]
    return check_source(path.read_text(encoding="utf-8"))
