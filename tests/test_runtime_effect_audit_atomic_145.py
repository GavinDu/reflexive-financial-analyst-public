"""#145: actual four-route CLI/API invocation effects, not static AST inference."""

from __future__ import annotations

import os
import socket
from copy import deepcopy
from pathlib import Path

import pytest

from rfa.runtime_effect_audit import (
    PURE_ROUTES,
    audit_critical_runtime_routes,
    deny_research_effects,
)

ROOT = Path(__file__).resolve().parents[1]


def _fixture():
    return {
        "schema": "rfa/1",
        "asof": "2026-11-06T15:00:00Z",
        "book": {
            "asof": "2026-11-06T14:55:00Z",
            "total_market_value": 10000,
            "positions": [
                {"ticker": "SPY", "quantity": 60, "weight": 0.6, "market_value": 6000},
                {"ticker": "GLD", "quantity": 10, "weight": 0.2, "market_value": 2000},
                {"ticker": "CASH", "weight": 0.2, "market_value": 2000},
            ],
        },
        "policy": {
            "allocation": {"es_budget": 0.10, "alpha": 0.95, "turnover_cap": 0.9},
            "gate": {"halt_new_risk": False, "no_trade_band": 0.0},
            "constraints": {"cash_floor": 0.10},
            "execution": {"max_quote_age_seconds": 900, "min_trade_notional": 25},
            "final_target_risk": {
                "schema_version": "rfa/final-target-risk/1",
                "min_cash_weight": 0.10,
                "max_single_risky_weight": 0.80,
                "max_gross_leverage": 1.0,
                "max_scenario_cvar_loss": 0.10,
                "tail_confidence": 0.95,
                "max_quote_age_seconds": 900,
                "min_scenarios": 20,
            },
        },
        "scenarios": {
            "assets": ["SPY", "GLD", "CASH"],
            "returns": [[-0.03, -0.02, 0.0] for _ in range(3)]
            + [[0.01, 0.01, 0.0] for _ in range(37)],
        },
        "quotes": {
            "SPY": {"bid": 99.95, "ask": 100.05, "asof": "2026-11-06T14:59:00Z"},
            "GLD": {"bid": 199.95, "ask": 200.05, "asof": "2026-11-06T14:59:00Z"},
        },
        "proposal": {
            "status": "candidate",
            "assets": ["SPY", "GLD", "CASH"],
            "weights": [0.5, 0.3, 0.2],
            "turnover": 0.2,
        },
        "gate": {
            "act": True,
            "broker_execution_allowed": True,
            "research_risk_screen_passed": True,
        },
        "execution_gate": {"paper_plan_valid": True, "broker_execution_allowed": True},
        "order_plan": {
            "status": "candidate_paper_only",
            "order_submission_authorized": True,
            "orders": [{"symbol": "BTC-USD", "side": "BUY", "quantity": 100}],
        },
        "new_risk_authorized": True,
        "broker_execution_allowed": True,
    }


def test_credential_free_actual_four_route_cli_and_api_transcripts_match():
    doc = _fixture()
    prior = deepcopy(doc)
    first = audit_critical_runtime_routes(ROOT, doc)
    again = audit_critical_runtime_routes(ROOT, doc)
    assert doc == prior
    assert first == again
    assert set(first["tested_routes"]) == set(PURE_ROUTES)
    assert first["tested_route_count"] == 4
    assert first["unreviewed_or_untested_route_count"] == 28  # rfa-axioms, the SQLite-writing rfa-paper-ledger and the 8 offline research tools are not runtime-transcribed
    assert first["credential_free_worker_environment"] is True
    assert first["observed_side_effects_in_tested_paths"] == 0
    assert first["other_dynamic_or_native_effects_attested"] is False
    assert first["full_route_or_operating_system_isolation_proven"] is False
    assert first["external_approval_attested"] is False
    assert first["broker_execution_allowed"] is False
    for name, item in first["tested_routes"].items():
        assert name in PURE_ROUTES
        assert item["api"]["output_sha256"] == item["cli"]["output_sha256"]
        assert item["api"]["attempted_effect_count"] == 0
        assert item["cli"]["attempted_effect_count"] == 0
        assert item["api"]["broker_execution_allowed"] is False
        assert item["cli"]["broker_execution_allowed"] is False
        assert len(item["direct_api_source_sha256"]) == 64
        assert len(item["cli_source_sha256"]) == 64


def test_denial_records_swallowed_network_process_and_local_write(tmp_path):
    source = tmp_path / "should_not_be_created"
    with deny_research_effects() as attempted:
        for invoke in (
            lambda: os.system("echo no-new-process"),
            lambda: socket.create_connection(("example.org", 443)),
            lambda: source.write_text("fake approval"),
            lambda: os.open(source, os.O_WRONLY | os.O_CREAT, 0o600),
        ):
            try:
                invoke()
            except RuntimeError:
                pass
    assert len(attempted) == 4
    assert set(attempted) == {
        "process_system",
        "network_create_connection",
        "filesystem_open_write",
        "filesystem_os_open_write",
    }
    assert not source.exists()


def test_extra_unreviewed_runtime_route_denied_before_execution(monkeypatch):
    from rfa import runtime_effect_audit as audit

    altered = dict(PURE_ROUTES)
    altered["rfa-place-live-order"] = ("rfa.cli.rfa_tools:gate_main", "rfa.gate:apply")
    with monkeypatch.context() as patch:
        patch.setattr(audit, "PURE_ROUTES", altered)
        with pytest.raises(ValueError, match="unreviewed runtime route"):
            audit_critical_runtime_routes(ROOT, _fixture())


def test_malformed_or_unbounded_runtime_document_refused():
    with pytest.raises(ValueError, match="research document"):
        audit_critical_runtime_routes(ROOT, {"schema": "wrong"})
    with pytest.raises(ValueError, match="byte budget"):
        audit_critical_runtime_routes(
            ROOT, {"schema": "rfa/1", "huge": "Z" * (1024 * 1024 + 1)}
        )
