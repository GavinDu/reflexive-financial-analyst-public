"""Static execution-surface inventory; advisory, not a runtime call graph.

Run from the repository root. Unknown dynamic dispatch is explicitly reported.
"""
from __future__ import annotations

import ast
from pathlib import Path
import tomllib


BROKER_ROOTS = frozenset({
    "alpaca", "ib_insync", "ibapi", "ccxt", "binance", "nautilus_trader",
})
DYNAMIC_CALLS = frozenset({"eval", "exec", "__import__", "import_module"})


def inventory(root: Path) -> dict:
    config = tomllib.loads((root / "pyproject.toml").read_text())
    entrypoints = config["project"]["scripts"]
    findings: list[dict] = []
    files = sorted(set(
        p for directory in ("rfa", "reflexive", "data_loader", "scripts")
        for p in (root / directory).rglob("*.py")
    ))
    for path in files:
        tree = ast.parse(path.read_text(), filename=str(path))
        imports: set[str] = set()
        dynamic: set[str] = set()
        calls: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else (
                    func.attr if isinstance(func, ast.Attribute) else "<computed>")
                if name in DYNAMIC_CALLS or name == "<computed>":
                    dynamic.add(name)
                if name in {"submit_order", "place_order", "create_order",
                            "send_order", "submit_broker_order"}:
                    calls.add(name)
        if imports & BROKER_ROOTS or dynamic or calls:
            findings.append({
                "path": path.relative_to(root).as_posix(),
                "broker_imports": sorted(imports & BROKER_ROOTS),
                "dynamic_calls": sorted(dynamic),
                "write_like_calls": sorted(calls),
            })
    wrappers = sorted(p.name for p in (root / "scripts").glob("rfa-*") if p.is_file())
    return {
        "schema": "rfa/static-entrypoint-inventory/1",
        "console_scripts": dict(sorted(entrypoints.items())),
        "shell_wrappers": wrappers,
        "python_files_scanned": len(files),
        "findings": findings,
        "limitations": [
            "AST scanning cannot prove runtime dispatch, transitive imports or broker safety.",
            "External dependencies and generated code are outside this scan.",
            "A complete runtime call graph and human review remain required.",
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(inventory(Path(__file__).resolve().parents[2]), indent=2))
