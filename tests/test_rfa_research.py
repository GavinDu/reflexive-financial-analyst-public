"""Read-only research registry entry point cannot promote anything."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from reflexive.research.registry import Registry
from rfa.research import apply

ROOT = Path(__file__).resolve().parents[1]


def test_registry_surface_is_read_only(tmp_path):
    root = tmp_path / "research"
    registry = Registry(root)
    candidate = registry.register(
        "only research", "strategy",
        "reflexive.core.strategies.strategy_weekly_trend")
    before = (root / "candidates" / (candidate.id + ".json")).read_bytes()
    listing = apply({"schema": "rfa/1"}, registry_root=root)
    assert listing["research"]["trial_count"] == 1
    assert listing["research"]["promotion_authorized"] is False
    assert listing["research"]["broker_execution_allowed"] is False
    assert listing["research"]["candidates"][0]["status"] == "candidate"
    detail = apply({"schema": "rfa/1"}, registry_root=root,
                   candidate_id=candidate.id)
    assert detail["research"]["candidate"]["status"] == "candidate"
    assert before == (root / "candidates" / (candidate.id + ".json")).read_bytes()


def test_research_cli_keeps_rfa_json_contract(tmp_path):
    root = tmp_path / "research"
    Registry(root)
    command = [sys.executable, "scripts/rfa-research",
               "--registry-root", str(root)]
    ran = subprocess.run(command, cwd=ROOT,
                         input=json.dumps({"schema": "rfa/1"}),
                         text=True, capture_output=True, check=True)
    data = json.loads(ran.stdout)
    assert data["schema"] == "rfa/1"
    assert data["research"]["trial_count"] == 0
    assert data["research"]["candidates"] == []
