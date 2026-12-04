"""Monitoring is typed and adversarial, not a self-certifying trade gate."""
from __future__ import annotations

from copy import deepcopy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from reflexive.platform.monitoring import (
    MonitoringPolicy, evaluate_monitoring,
)
from rfa.monitoring import apply


NOW = "2026-11-11T14:05:00Z"


def policy():
    return MonitoringPolicy(
        version="paper-rules-1", max_feed_age_seconds=600,
        max_book_age_seconds=3600, max_daily_cvar95=0.04,
        max_pair_correlation=0.85, min_liquidity_ratio=0.3,
        max_uncertainty_stalled_days=8,
        min_calibration_regime_examples=50, max_brier=0.20)


def snapshot():
    return {
        "asof": "2026-11-11T14:04:00Z",
        "feed_at": "2026-11-11T14:03:00Z",
        "book_at": "2026-11-11T14:00:00Z",
        "daily_cvar95": 0.02,
        "max_pair_correlation": 0.5,
        "liquidity_ratio": 0.7,
        "uncertainty_set_size": 2,
        "uncertainty_stalled_days": 1,
        "brier_by_regime": {"risk_off": 0.11, "growth": 0.16},
        "calibration_examples_by_regime": {"risk_off": 150, "growth": 200},
    }


def test_all_healthy_metrics_never_grant_broker_permission():
    result = evaluate_monitoring(snapshot(), policy(), now=NOW)
    assert result["status"] == "healthy_research_observation"
    assert result["halt_new_risk_recommended"] is False
    assert result["broker_execution_allowed"] is False


@pytest.mark.parametrize("change,expected", [
    (lambda s: s.update(feed_at="2026-11-11T09:00:00Z"),
     "feed_snapshot_stale_or_future"),
    (lambda s: s.update(daily_cvar95=0.10), "cvar_budget_breach"),
    (lambda s: s.update(max_pair_correlation=0.97),
     "correlation_concentration_alert"),
    (lambda s: s.update(liquidity_ratio=0.10),
     "liquidity_discontinuity_alert"),
    (lambda s: s.update(uncertainty_stalled_days=8),
     "uncertainty_model_stagnation"),
    (lambda s: s["calibration_examples_by_regime"].update(growth=1),
     "regime_calibration_insufficient"),
    (lambda s: s["brier_by_regime"].update(growth=0.40),
     "regime_brier_above_operator_limit"),
])
def test_metric_breaches_produce_reason_coded_halt_recommendation(change, expected):
    item = snapshot()
    change(item)
    result = evaluate_monitoring(item, policy(), now=NOW)
    assert result["halt_new_risk_recommended"]
    assert expected in result["alert_codes"]
    assert result["broker_execution_allowed"] is False


def test_missing_monitoring_data_fails_closed():
    result = evaluate_monitoring({"risk": "all green"}, policy(), now=NOW)
    assert result["status"] == "alert"
    assert "missing_or_invalid_monitoring_evidence" in result["alert_codes"]


def test_versioned_config_and_cli_replay(tmp_path):
    snapfile = tmp_path / "snap.json"
    polfile = tmp_path / "monitor_policy.yaml"
    snapfile.write_text(json.dumps(snapshot()))
    polfile.write_text(yaml.safe_dump(policy().model_dump()))
    doc = {"schema": "rfa/1", "asof": NOW}
    out = apply(doc, snapshot_path=snapfile, policy_path=polfile)
    assert not out["monitoring"]["broker_execution_allowed"]
    assert out["monitoring"]["policy_version"] == "paper-rules-1"
    cmd = [sys.executable, "scripts/rfa-monitor",
           "--snapshot", str(snapfile), "--policy", str(polfile)]
    run = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1],
                         input=json.dumps(doc), text=True,
                         capture_output=True, check=True)
    result = json.loads(run.stdout)
    assert result["monitoring"]["status"] == "healthy_research_observation"
