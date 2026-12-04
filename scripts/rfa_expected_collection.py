"""Collect the expected pytest node manifest in a separate, operator-run process.

Run from a separately verified source root with the same environment/config as
execution. This tool does not authenticate the asserted commit or environment.
It intentionally rejects filtered or unsuccessful collections and never runs
pytest test bodies. Collection still imports project/test code.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import pytest

if __package__:
    from .inventory_publication import MAX_BYTES, publish_inventory
else:
    from inventory_publication import MAX_BYTES, publish_inventory


class CollectionRecorder:
    def __init__(self) -> None:
        self.nodeids: list[str] = []
        self.finished = False
        self.failures = 0
        self.deselected = 0
        self.warnings = 0
        self.executed = False

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.nodeids = [item.nodeid for item in session.items]
        self.finished = True

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.outcome != "passed":
            self.failures += 1

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        self.deselected += len(items)

    def pytest_warning_recorded(self, warning_message, when, nodeid, location) -> None:
        self.warnings += 1

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self.executed = True

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config) -> None:
        if not config.option.collectonly:
            raise pytest.UsageError("expected inventory requires collection-only mode")

    def manifest(self, head: str, exit_code: int) -> dict:
        nodes = self.nodeids
        if (exit_code != 0 or not self.finished or self.failures or self.deselected
                or self.warnings or self.executed or not nodes or len(set(nodes)) != len(nodes)
                or any(not node or node != node.strip()
                       or any(ord(char) < 32 or ord(char) == 127 for char in node) for node in nodes)):
            raise ValueError("expected collection is incomplete or unclean")
        return {"head_sha": head, "nodeids": sorted(nodes)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, help="Independently verified expected source commit")
    parser.add_argument("--output", type=Path, required=True, help="New manifest path")
    args = parser.parse_args(argv)
    if sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 13, 5):
        parser.error("only CPython 3.13.5 is supported")
    if not re.fullmatch(r"[a-f0-9]{40}", args.head):
        parser.error("invalid source commit")
    if args.output.exists() or args.output.is_symlink():
        parser.error("expected manifest output already exists")
    if os.environ.get("PYTEST_ADDOPTS") or os.environ.get("PYTEST_PLUGINS"):
        parser.error("inherited pytest arguments/plugins must be cleared")
    if os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") != "1":
        parser.error("set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 in both collection and execution")
    recorder = CollectionRecorder()
    # Ignore config addopts (which may include selection); the actual full test
    # process must use the same config and no selection-changing addopts.
    status = pytest.main(["--collect-only", "-W", "error", "-o", "addopts="], plugins=[recorder])
    try:
        payload = recorder.manifest(args.head, int(status))
        raw = json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")
        if len(raw) > MAX_BYTES:
            raise ValueError("expected inventory exceeds 4 MiB")
        publish_inventory(args.output, raw)
    except (OSError, ValueError) as exc:
        print(f"expected collection rejected: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
