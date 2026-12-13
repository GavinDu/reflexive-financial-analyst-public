"""Adversarial negative-path promotion tests."""
import pytest

from reflexive.research.broker_boundary import DecisionState
from reflexive.research.promotion import REQUIRED_ARTIFACTS, evaluate_promotion

HASHES = {name: "a" * 64 for name in REQUIRED_ARTIFACTS}
GATES = {key: True for key in (
    "pit_verified", "calibrated", "oos_net_cost_validated",
    "risk_passed", "replay_verified")}
NOW = "2026-11-12T15:00:00Z"


@pytest.mark.parametrize("tamper", [
    {}, {"strategy_code": "b" * 64}, {"model_artifact": "invalid"},
])
def test_artifact_tampering_cannot_promote(tamper):
    hashes = HASHES | tamper
    result = evaluate_promotion(
        observed_artifact_hashes=hashes,
        signed_approval={"reviewer": "claimed-human", "artifact_hashes": HASHES,
                         "expires_at": "2026-11-13T00:00:00Z",
                         "approved": True, "signature_verified": True},
        independent_quant_gates=GATES, now=NOW, operator_halt=False)
    assert result.state is DecisionState.RESEARCH_ONLY
    assert result.paper_eligible is False
    assert result.broker_execution_allowed is False
    assert "independent_approval_signature_not_verified" in result.reason_codes


def test_missing_calibration_and_expired_approval_blocked():
    result = evaluate_promotion(
        observed_artifact_hashes=HASHES,
        signed_approval={"reviewer": "claimed", "artifact_hashes": HASHES,
                         "expires_at": "2026-11-11T00:00:00Z"},
        independent_quant_gates=GATES | {"calibrated": False},
        now=NOW, operator_halt=False)
    assert "approval_expired" in result.reason_codes
    assert "independent_quant_gates_missing_or_inconclusive" in result.reason_codes
    assert not result.paper_eligible


def test_no_implicit_transition_with_every_self_claimed_gate():
    result = evaluate_promotion(
        observed_artifact_hashes=HASHES,
        signed_approval={"reviewer": "fake", "artifact_hashes": HASHES,
                         "expires_at": "2026-11-13T00:00:00Z",
                         "signature_verified": True, "state": "paper_eligible"},
        independent_quant_gates=GATES, now=NOW, operator_halt=False)
    assert result.state is DecisionState.RESEARCH_ONLY
    assert not result.paper_eligible
