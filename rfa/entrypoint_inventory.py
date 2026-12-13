"""Frozen, STATIC CLI route inventory: no broker authorization or dynamic proof.

This is an audit of published packaging targets and syntactic top-level
callables. It does not execute or sandbox dynamic imports, network SDKs or
scheduled jobs. Those remain independent Epic #2 parent #13 requirements.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

from rfa.source_files import read_regular_source

MAX_ROUTE_SOURCE_BYTES = 8 * 1024 * 1024

LOCAL = "LOCAL_RESEARCH_IO"
NETWORK = "EXTERNAL_RESEARCH_NETWORK"
JOB = "LOCAL_RESEARCH_JOB"

# Explicit two-dimensional review: both the published name/target AND
# the intended effects must be reconsidered for any newly published route.
REVIEWED_ROUTES: dict[str, tuple[str, str]] = {
    "rfa-book": ("rfa.cli.rfa_tools:book_main", LOCAL),
    "rfa-policy": ("rfa.cli.rfa_tools:policy_main", LOCAL),
    "rfa-regime": ("rfa.cli.rfa_tools:regime_main", LOCAL),
    "rfa-scenarios": ("rfa.cli.rfa_tools:scenarios_main", LOCAL),
    "rfa-strategic": ("rfa.cli.rfa_tools:strategic_main", LOCAL),
    "rfa-allocate": ("rfa.cli.rfa_tools:allocate_main", LOCAL),
    "rfa-tax": ("rfa.cli.rfa_tools:tax_main", LOCAL),
    "rfa-axioms": ("rfa.cli.rfa_tools:axioms_main", LOCAL),
    "rfa-constrain": ("rfa.cli.rfa_tools:constrain_main", LOCAL),
    "rfa-gate": ("rfa.cli.rfa_tools:gate_main", LOCAL),
    "rfa-brief": ("rfa.cli.rfa_tools:brief_main", LOCAL),
    "rfa-drive-news": ("data_loader.drive_news:main", NETWORK),
    "rfa-hypotheses": ("rfa.cli.rfa_tools:hypotheses_main", LOCAL),
    "rfa-bayes": ("rfa.cli.rfa_tools:bayes_main", LOCAL),
    "rfa-crypto-network": ("data_loader.crypto_network:main", NETWORK),
    "rfa-question": ("rfa.cli.rfa_tools:question_main", LOCAL),
    "rfa-answer": ("rfa.cli.rfa_tools:answer_main", LOCAL),
    "rfa-explore": ("rfa.cli.rfa_tools:explore_main", NETWORK),
    "rfa-orders": ("rfa.cli.rfa_tools:orders_main", LOCAL),
    "rfa-execution-gate": ("rfa.cli.rfa_tools:execution_gate_main", LOCAL),
    "rfa-anomaly-scan": ("reflexive.platform.jobs.anomaly_scan:main", JOB),
    "rfa-calendar": ("rfa.cli.rfa_tools:calendar_main", LOCAL),
    "rfa-paper-ledger": ("rfa.cli.rfa_tools:paper_ledger_main", LOCAL),
    "rfa-backtest": ("rfa.cli.rfa_tools:backtest_main", LOCAL),
    "rfa-calibrate": ("rfa.cli.rfa_tools:calibrate_main", LOCAL),
    "rfa-manifest": ("rfa.cli.rfa_tools:manifest_main", LOCAL),
    "rfa-forecast": ("rfa.cli.rfa_tools:forecast_main", LOCAL),
    "rfa-research": ("rfa.cli.rfa_tools:research_main", LOCAL),
    "rfa-vintages": ("rfa.cli.rfa_tools:vintages_main", LOCAL),
    "rfa-vintage-import": ("rfa.cli.rfa_tools:vintage_import_main", LOCAL),
    "rfa-monitor": ("rfa.cli.rfa_tools:monitor_main", LOCAL),
    "rfa-e2e": ("rfa.e2e.runner:main", JOB),
}


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_receipt(root: Path, target: str) -> dict:
    if not isinstance(target, str) or not re.fullmatch(
        r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", target
    ):
        raise ValueError("invalid reviewed RFA entrypoint target")
    module, function = target.split(":")
    source = root.joinpath(*module.split(".")).with_suffix(".py")
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"missing or symlinked reviewed RFA source: {module}")
    # Reading a path after an is_file() probe is a TOCTOU source
    # substitution. Read through the shared bounded, nonblocking, no-follow
    # regular descriptor and hash exactly the validated bytes instead.
    data = read_regular_source(
        source,
        context="RFA reviewed route source",
        max_bytes=MAX_ROUTE_SOURCE_BYTES,
    )
    try:
        tree = ast.parse(data, filename=str(source))
    except (SyntaxError, UnicodeError) as exc:
        raise ValueError(f"unparseable RFA route source: {module}") from exc
    if not any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function
        for n in tree.body
    ):
        raise ValueError(f"reviewed RFA route callable missing: {target}")
    return {
        "source": source.relative_to(root).as_posix(),
        "source_sha256": _hash_bytes(data),
    }


def audit_published_routes(root: str | Path) -> dict:
    """Fail closed when an installed route changes without registry review."""
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 13)
        or sys.version_info[:3] == (3, 13, 11)
    ):
        raise RuntimeError(
            "RFA entrypoint audit requires CPython 3.13 excluding 3.13.11"
        )
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("RFA source root must be a normal directory")
    manifest_file = root / "pyproject.toml"
    if manifest_file.is_symlink() or not manifest_file.is_file():
        raise ValueError("missing RFA packaging manifest")
    raw_manifest = read_regular_source(
        manifest_file,
        context="RFA packaging manifest",
        max_bytes=MAX_ROUTE_SOURCE_BYTES,
    )
    source = tomllib.loads(raw_manifest.decode("utf-8"))
    if source["project"].get("requires-python") != ">=3.13,<3.14,!=3.13.11":
        raise ValueError("RFA runtime must target CPython 3.13 excluding 3.13.11")
    actual = source["project"].get("scripts")
    reviewed = {name: target for name, (target, _) in REVIEWED_ROUTES.items()}
    if actual != reviewed:
        raise ValueError("unreviewed added/removed/retargeted RFA CLI entrypoint")
    rows = {}
    for name in sorted(REVIEWED_ROUTES):
        target, tier = REVIEWED_ROUTES[name]
        if tier not in {LOCAL, NETWORK, JOB}:
            raise ValueError("unreviewed RFA effect tier")
        rows[name] = {
            "target": target,
            "declared_effect_tier": tier,
            **_source_receipt(root, target),
            "broker_order_write_authorized": False,
        }
    report = {
        "schema": "rfa/static-cli-effect-inventory/1",
        "runtime": "cpython-3.13-excluding-3.13.11",
        "pyproject_sha256": _hash_bytes(raw_manifest),
        "entries": rows,
        "declared_effect_tiers_not_runtime_proof": True,
        "dynamic_imports_network_and_sdk_effects_attested": False,
        "external_approval_attested": False,
        "broker_execution_allowed": False,
    }
    report["report_sha256"] = _hash_bytes(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return report
