#!/usr/bin/env python3
"""Deterministic static import/CLI wiring inventory (not runtime coverage).

This audit intentionally does not call an unimported module "dead": dynamic
registry targets, plugin imports, tests, and python -m workflows are valid
entry points. It checks a small set of safety-critical dispatch contracts and
reports potentially unexposed research modules for human investigation.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
import tomllib
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOTS = ("reflexive", "rfa", "data_loader")
CRITICAL_PATHS = {
    "rfa-allocate": {"rfa.allocate", "reflexive.research.allocator"},
    "rfa-gate": {"rfa.gate"},
    "rfa-calendar": {"rfa.calendar", "data_loader.market_calendar"},
    "rfa-execution-gate": {"rfa.execution_gate"},
    "rfa-orders": {"rfa.orders", "reflexive.research.execution"},
    "rfa-policy": {"rfa.policy"},
    "rfa-constrain": {"rfa.constrain"},
    "rfa-brief": {"rfa.brief"},
    "rfa-tax": {"rfa.tax"},
    "rfa-bayes": {"rfa.bayes"},
    "rfa-anomaly-scan": {"reflexive.platform.jobs.anomaly_scan"},
    "rfa-drive-news": {"data_loader.drive_news"},
    "rfa-crypto-network": {"data_loader.crypto_network"},
}
PROHIBITED_CLI_IMPORTS = {"numpy", "pandas", "scipy", "nautilus_trader"}
RESEARCH_CAPABILITY_SAMPLES = (
    "reflexive.bayes.calibrate",
    "reflexive.research.nautilus",
    "reflexive.research.hidden.effectiveness",
    "reflexive.research.hidden.synthetic",
    "reflexive.research.winloss",
)


def _modules() -> tuple[dict[str, tuple[Path, bool]], dict[str, ast.Module]]:
    source = {}
    parsed = {}
    for root in PACKAGE_ROOTS:
        for path in sorted((ROOT / root).rglob("*.py")):
            relative = path.relative_to(ROOT).with_suffix("")
            is_package = path.name == "__init__.py"
            module = ".".join(relative.parts[:-1] if is_package else relative.parts)
            source[module] = (path, is_package)
            parsed[module] = ast.parse(path.read_text(), filename=str(path))
    return source, parsed


def _imports(
    nodes: list[ast.AST], module: str, is_package: bool, modules: set[str]
) -> set[str]:
    out: set[str] = set()
    package = module if is_package else module.rpartition(".")[0]
    for top in nodes:
        for node in ast.walk(top):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules:
                        out.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    if not package:
                        continue
                    try:
                        target = importlib.util.resolve_name(
                            "." * node.level + (node.module or ""), package
                        )
                    except ImportError:
                        continue
                else:
                    target = node.module or ""
                if target in modules:
                    out.add(target)
                for alias in node.names:
                    submodule = f"{target}.{alias.name}"
                    if submodule in modules:
                        out.add(submodule)
    return out


def _reach(start: set[str], graph: dict[str, set[str]]) -> set[str]:
    found: set[str] = set()
    queue = deque(start)
    while queue:
        module = queue.popleft()
        if module in found:
            continue
        found.add(module)
        queue.extend(graph.get(module, set()) - found)
    return found


_BROKER_SDK_ROOTS = frozenset(
    {
        "ib_insync",
        "ibapi",
        "alpaca",
        "ccxt",
        "tradier",
        "robin_stocks",
        "binance",
        "metatrader5",
    }
)
_BROKER_WRITE_NAMES = frozenset(
    {
        "submit_order",
        "place_order",
        "send_order",
        "submit_orders",
        "create_market_order",
        "send_market_order",
        "execute_trade",
        "placeOrder",
        "submitOrder",
        "createOrder",
        "order_send",
    }
)


def _broker_write_violations(tree: ast.AST) -> list[str]:
    """Direct AST evidence only; not an oracle for dynamic Python calls."""
    bad: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _BROKER_SDK_ROOTS:
                    bad.add("broker_sdk_import:" + alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in _BROKER_SDK_ROOTS:
                bad.add("broker_sdk_import:" + node.module)
        elif isinstance(node, ast.Call):
            func = node.func
            method = (
                func.attr
                if isinstance(func, ast.Attribute)
                else func.id
                if isinstance(func, ast.Name)
                else None
            )
            if method in _BROKER_WRITE_NAMES:
                bad.add("broker_write_call:" + method)
    return sorted(bad)


def _rfa_broker_write_checks(parsed: dict[str, ast.Module]) -> list[dict]:
    return [
        {
            "name": module + "_no_direct_broker_write",
            "passed": not _broker_write_violations(tree),
            "violations": _broker_write_violations(tree),
        }
        for module, tree in sorted(parsed.items())
        if module == "rfa" or module.startswith("rfa.")
    ]


def report() -> dict:
    source, parsed = _modules()
    known = set(source)
    graph = {
        mod: _imports([tree], mod, source[mod][1], known)
        for mod, tree in parsed.items()
    }
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    scripts = config["project"]["scripts"]
    cli: dict[str, dict] = {}
    reachable: set[str] = set()
    for command, target in sorted(scripts.items()):
        module, function = target.split(":", 1)
        if module not in parsed:
            raise ValueError(
                f"console entry point {command} references missing {module}"
            )
        tree = parsed[module]
        selected = [
            x
            for x in tree.body
            if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef))
            and x.name == function
        ]
        if not selected:
            raise ValueError(f"entry point {command} has missing handler {target}")
        # Restrict this one handler to its own imports, rather than counting
        # every different handler in a multiplexed CLI module.
        top = [
            x
            for x in tree.body
            if not isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        entry_edges = _imports(top + selected, module, source[module][1], known)
        # Selected handler plus module-level imports only: do not count
        # other handlers in the multiplexed CLI as executed.
        path = {module} | _reach(entry_edges, graph)
        cli[command] = {
            "handler": target,
            "source_path": str(source[module][0].relative_to(ROOT)),
            "broker_write_permission": "not_attested_by_static_import_scan",
            "reachable_reflexive_modules": sorted(
                x for x in path if x.startswith("reflexive.")
            ),
            "reachable_application_modules": sorted(
                x for x in path if x.startswith("rfa.")
            ),
            "reachable_data_loader_modules": sorted(
                x for x in path if x.startswith("data_loader.")
            ),
        }
        reachable |= path

    # Reachability is an overapproximation (imports alone do not imply
    # invocation); a not-reached module is only a review candidate.
    unavailable = sorted(
        x for x in known if x.startswith("reflexive.") and x not in reachable
    )
    checks: list[dict] = []
    for command, modules in CRITICAL_PATHS.items():
        actual = (
            (
                set(cli[command]["reachable_reflexive_modules"])
                | set(cli[command]["reachable_application_modules"])
                | set(cli[command]["reachable_data_loader_modules"])
            )
            if command in cli
            else set()
        )
        missing = sorted(modules - actual)
        checks.append(
            {
                "name": f"{command}_critical_path",
                "passed": not missing,
                "missing_modules": missing,
            }
        )

    cli_modules = sorted(mod for mod in parsed if mod.startswith("rfa.cli."))
    for mod in cli_modules:
        direct_imports = [
            alias.name.split(".")[0]
            for node in ast.walk(parsed[mod])
            if isinstance(node, ast.Import)
            for alias in node.names
        ] + [
            (node.module or "").split(".")[0]
            for node in ast.walk(parsed[mod])
            if isinstance(node, ast.ImportFrom) and node.level == 0
        ]
        violations = sorted(set(direct_imports) & PROHIBITED_CLI_IMPORTS)
        checks.append(
            {
                "name": f"{mod}_no_quant_in_cli",
                "passed": not violations,
                "forbidden_imports": violations,
            }
        )
    checks.extend(_rfa_broker_write_checks(parsed))
    return {
        "method": "AST import reachability plus explicit CLI safety contracts",
        "limitations": [
            "Import reachability is not a runtime call trace or proof of safety.",
            "Dynamic importlib targets and python -m applications are not fully modeled.",
            "No broker SDK runtime monkeypatch/trace or independent approval proof.",
            "An unexposed module is NOT necessarily dead or duplicated.",
            "No arbitrary orphan-rate cutoff is meaningful for a research library.",
        ],
        "entrypoint_count": len(cli),
        "module_count": len(known),
        "console_entrypoints": cli,
        "reflexive_modules_not_statically_reachable_from_console": unavailable,
        "research_capability_visibility": {
            module: {
                "exists": module in known,
                "statically_reachable_from_console": module in reachable,
            }
            for module in RESEARCH_CAPABILITY_SAMPLES
        },
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="nonzero exit if required wiring contract fails",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="print concise inventory instead of full JSON",
    )
    args = parser.parse_args(argv)
    result = report()
    if args.summary:
        print(
            f"CLI entry points: {result['entrypoint_count']}; "
            f"internal modules: {result['module_count']}"
        )
        for name, row in result["console_entrypoints"].items():
            print(
                f"{name}: {row['handler']}; "
                f"reflexive-import-reachable="
                f"{len(row['reachable_reflexive_modules'])}"
            )
        print("Research visibility (does not imply invocation):")
        for name, visibility in result["research_capability_visibility"].items():
            print(f"  {name}: {visibility}")
        for check in result["checks"]:
            print(f"{'PASS' if check['passed'] else 'FAIL'}: {check['name']}")
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
    return int(args.check and not result["passed"])


if __name__ == "__main__":
    sys.exit(main())
