"""Opt-in serial pytest evidence recorder; output is not independent attestation.

Load with ``-p scripts.rfa_pytest_inventory`` and set RFA_INVENTORY_HEAD,
RFA_INVENTORY_RUN_ID and RFA_INVENTORY_OUTPUT in the isolated test process.
The output path must be new. Report outcomes are not rewritten; recording
errors fail the invocation.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from .inventory_publication import MAX_BYTES, publish_inventory
from .pytest_phase_evidence import phases_passed


class InventoryRecorder:
    def __init__(self, head: str, run_id: str, output: Path) -> None:
        self.head = head
        self.run_id = run_id
        self.output = output
        self.collected: list[str] = []
        self.collection_completed = False
        self.collection_failures = 0
        self.deselected = 0
        self.reports: dict[str, list[dict[str, Any]]] = {}

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.collected = [item.nodeid for item in session.items]
        self.collection_completed = True

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.outcome != "passed":
            self.collection_failures += 1

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        self.deselected += len(items)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self.reports.setdefault(report.nodeid, []).append({
            "when": report.when,
            "outcome": report.outcome,
            "wasxfail": hasattr(report, "wasxfail"),
        })

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        payload = {
            "head_sha": self.head,
            "run_id": self.run_id,
            "collected": self.collected,
            "collection_completed": self.collection_completed,
            "collection_failures": self.collection_failures,
            "deselected": self.deselected,
            "exit_code": int(session.exitstatus),
            "executed": [
                {"nodeid": node, "outcome": "passed" if phases_passed(phases) else "nonpass",
                 "phases": phases}
                for node, phases in self.reports.items()
            ],
        }
        raw = json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
        if len(raw) > MAX_BYTES:
            raise pytest.UsageError("RFA inventory exceeds 4 MiB")
        publish_inventory(self.output, raw)


def pytest_configure(config: pytest.Config) -> None:
    if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 13, 5):
        raise pytest.UsageError("RFA inventory requires CPython 3.13.5")
    head = os.environ.get("RFA_INVENTORY_HEAD", "")
    run_id = os.environ.get("RFA_INVENTORY_RUN_ID", "")
    output = os.environ.get("RFA_INVENTORY_OUTPUT", "")
    if not re.fullmatch(r"[a-f0-9]{40}", head) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run_id) or not output:
        raise pytest.UsageError("RFA inventory requires head, run ID and output path")
    if getattr(config.option, "numprocesses", None) or hasattr(config, "workerinput"):
        raise pytest.UsageError("RFA inventory supports serial pytest only")
    if config.option.collectonly:
        raise pytest.UsageError("RFA execution inventory requires a test run")
    path = Path(output)
    if path.exists() or path.is_symlink():
        raise pytest.UsageError("RFA inventory output already exists")
    config.pluginmanager.register(InventoryRecorder(head, run_id, path), "rfa-inventory-recorder")
