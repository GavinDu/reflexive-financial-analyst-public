"""Challenger tests: exact paper authorization, risk and replay resistance."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from reflexive.research.paper_authority import (
    PaperNonceLedger, PaperRiskLimits, create_paper_permit,
    decision_digest, verify_paper_release,
)
from reflexive.research.provenance import build_manifest


SIGNER = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
VERIFIER = SIGNER.public_key()
ASOF = "2026-11-11T14:00:00+00:00"
NOW = "2026-11-11T14:01:00+00:00"


def _fixture(tmp_path):
    doc = {
        "asof": ASOF,
        "proposal": {"assets": ["SPY", "CASH"], "weights": [0.5, 0.5],
                     "status": "candidate", "risk_intent": "risk_reduction"},
        "policy": {"allocation": {"es_budget": 0.1}},
        "book": {"positions": [
            {"ticker": "SPY", "weight": 0.7, "quantity": 70},
            {"ticker": "CASH", "weight": 0.3},
        ]},
        "gate": {"act": True, "turnover": 0.4},
        "order_plan": {"mode": "paper_only",
                       "status": "candidate_paper_only", "orders": [
            {"order_id": "paper-1", "symbol": "SPY", "side": "SELL",
             "quantity": 20, "limit_price": 100.0,
             "commission_bps": 2.0}]},
        "execution_gate": {"paper_plan_valid": True,
                           "broker_execution_allowed": False},
    }
    risk = {
        "asof": ASOF, "assets": ["SPY", "CASH"],
        "prior_weights": [0.7, 0.3],
            "net_asset_value": 10000.0,
            "prices": {"SPY": 100.0},
        "scenario_returns": [[-0.02 if i % 10 == 0 else 0.003, 0]
                             for i in range(60)],
        "liquidity": {"SPY": 0.8, "CASH": 1.0},
    }
    path = tmp_path / "independent_risk_snapshot.json"
    path.write_text(json.dumps(risk))
    manifest = build_manifest(
        decision_asof=ASOF, files={"risk_snapshot": path},
        config={"paper_risk_policy_version": "test-1"},
        source_version={"commit": "test"})
    policy = PaperRiskLimits(max_es95=0.05, max_weight=0.60,
                             max_turnover=0.5)
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="human-risk-officer",
        expires_at="2026-11-11T16:00:00+00:00", nonce="one-time-1",
        signing_key=SIGNER, operator_policy=policy)
    return doc, risk, manifest, permit, policy, path


def _run(f):
    doc, risk, manifest, permit, policy, *_ = f
    return verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)


def test_human_authorized_paper_only_has_no_broker_permission(tmp_path):
    f = _fixture(tmp_path)
    decision = _run(f)
    assert decision["paper_release_eligible"] is True
    assert decision["broker_execution_allowed"] is False
    assert decision["independently_measured"]["cvar95"] < 0.05


@pytest.mark.parametrize("change", [
    lambda d: d["proposal"]["weights"].__setitem__(0, 0.7),
    lambda d: d["policy"]["allocation"].__setitem__("es_budget", 100),
    lambda d: d["order_plan"]["orders"][0].__setitem__("quantity", 9999),
    lambda d: d["gate"].__setitem__("turnover", 0.0),
    lambda d: d["execution_gate"].__setitem__("broker_execution_allowed", True),
])
def test_changed_proposal_or_approval_flags_fail_closed(tmp_path, change):
    doc, risk, manifest, permit, policy, p = _fixture(tmp_path)
    change(doc)
    verdict = _run((doc, risk, manifest, permit, policy, p))
    assert not verdict["paper_release_eligible"]
    assert verdict["broker_execution_allowed"] is False
    assert "paper_approval_binding_mismatch" in verdict["reason_codes"]


def test_wrong_verifier_or_untrusted_private_key_fails(tmp_path):
    doc, risk, manifest, permit, policy, *_ = _fixture(tmp_path)
    bad = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=Ed25519PrivateKey.generate().public_key(), now=NOW)
    assert not bad["paper_release_eligible"]
    assert "invalid_paper_approval_signature" in bad["reason_codes"]
    with pytest.raises(TypeError, match="Ed25519"):
        create_paper_permit(
            doc, manifest, risk, reviewer="LLM", nonce="bad",
            expires_at="2026-11-11T16:00:00Z", signing_key=b"not a signing private key",
            operator_policy=policy)


def test_manifest_source_mutation_fails_even_with_valid_old_signature(tmp_path):
    doc, risk, manifest, permit, policy, file = _fixture(tmp_path)
    file.write_text(json.dumps({"asof": ASOF, "assets": [], "scenario_returns": []}))
    verdict = _run((doc, risk, manifest, permit, policy, file))
    assert not verdict["paper_release_eligible"]
    assert "missing_or_invalid_paper_authorization_evidence" in verdict["reason_codes"]


def test_stale_independent_risk_snapshot_halts_new_paper_risk(tmp_path):
    doc, risk, manifest, permit, policy, path = _fixture(tmp_path)
    verdict = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=VERIFIER,
        now="2026-11-11T14:20:00+00:00")
    assert not verdict["paper_release_eligible"]
    assert "risk_snapshot_stale_or_future" in verdict["reason_codes"]


def test_independent_concentration_blocks_even_signed_plan(tmp_path):
    doc, risk, manifest, permit, policy, path = _fixture(tmp_path)
    strict = PaperRiskLimits(max_es95=0.05, max_weight=0.4)
    verdict = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=strict, verification_key=VERIFIER, now=NOW)
    assert "independent_concentration_exceeded" in verdict["reason_codes"]


def test_nonce_consumed_exactly_once_and_denied_approval_never_consumed(tmp_path):
    f = _fixture(tmp_path)
    good = _run(f)
    db = PaperNonceLedger(tmp_path / "permit_ledger.sqlite3")
    try:
        arguments = dict(doc=f[0], manifest=f[2], risk_snapshot=f[1],
                         permit=f[3], operator_policy=f[4],
                         verification_key=VERIFIER, now=NOW)
        assert db.consume(**arguments) is True
        assert db.consume(**arguments) is False
        forged = dict(f[3], nonce="unused")  # invalid signature
        assert db.consume(**dict(arguments, permit=forged)) is False
    finally:
        db.close()


def test_operator_kill_switch_blocks_new_paper_risk_even_with_valid_new_signature(tmp_path):
    doc, risk, manifest, old_permit, original, path = _fixture(tmp_path)
    halted = PaperRiskLimits(
        max_es95=0.05, max_weight=0.60, max_turnover=0.5,
        halt_new_risk=True, policy_version="emergency-halt-1",
    )
    # Sign a NEW valid permit against the halted policy, so a signature
    # mismatch cannot explain the block. The independent operator halt
    # must override even that otherwise authentic authorization.
    signed = create_paper_permit(
        doc, manifest, risk, reviewer="human-risk-officer",
        expires_at="2026-11-11T16:00:00+00:00", nonce="halted-2",
        signing_key=SIGNER, operator_policy=halted)
    verdict = verify_paper_release(
        doc, manifest=manifest, risk_snapshot=risk, permit=signed,
        operator_policy=halted, verification_key=VERIFIER, now=NOW)
    assert verdict["paper_release_eligible"] is False
    assert verdict["broker_execution_allowed"] is False
    assert "independent_kill_switch_engaged" in verdict["reason_codes"]


def test_valid_human_signature_cannot_approve_risk_on_or_unverified_alpha(tmp_path):
    doc, risk, manifest, permit, policy, *_ = _fixture(tmp_path)
    doc["proposal"]["risk_intent"] = "alpha"
    doc["proposal"]["weights"] = [0.8, 0.2]
    doc["order_plan"]["orders"][0]["side"] = "BUY"
    doc["calibration"] = {"calibration_eligible": True, "approved": True}
    signed = create_paper_permit(
        doc, manifest, risk, reviewer="risk-human",
        expires_at="2026-11-11T16:00:00+00:00", nonce="risk-increase-1",
        signing_key=SIGNER, operator_policy=policy)
    checked = verify_paper_release(
        doc, manifest=manifest, risk_snapshot=risk, permit=signed,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert checked["paper_release_eligible"] is False
    assert "missing_independent_risk_reduction_evidence" in checked["reason_codes"]
    assert checked["broker_execution_allowed"] is False


def test_signed_reduction_with_a_buy_order_is_rejected(tmp_path):
    doc, risk, manifest, permit, policy, *_ = _fixture(tmp_path)
    doc["order_plan"]["orders"][0]["side"] = "BUY"
    signed = create_paper_permit(
        doc, manifest, risk, reviewer="risk-human",
        expires_at="2026-11-11T16:00:00+00:00", nonce="mixed-intent-1",
        signing_key=SIGNER, operator_policy=policy)
    decision = verify_paper_release(
        doc, manifest=manifest, risk_snapshot=risk, permit=signed,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert "risk_reduction_requires_sell_only_plan" in decision["reason_codes"]


def test_signed_book_that_does_not_match_prior_snapshot_blocks_release(tmp_path):
    doc, risk, manifest, permit, policy, *_ = _fixture(tmp_path)
    doc["book"]["positions"][0]["weight"] = 0.9
    signed = create_paper_permit(
        doc, manifest, risk, reviewer="risk-human",
        expires_at="2026-11-11T16:00:00+00:00", nonce="book-mismatch-1",
        signing_key=SIGNER, operator_policy=policy)
    decision = verify_paper_release(
        doc, manifest=manifest, risk_snapshot=risk, permit=signed,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert not decision["paper_release_eligible"]
    assert "missing_independent_risk_reduction_evidence" in decision["reason_codes"]


def test_signed_risk_reduction_cannot_swap_sell_asset_or_exceed_inventory(tmp_path):
    doc, risk, manifest, permit, policy, *_ = _fixture(tmp_path)
    for symbol, qty, expected in [
        ("CASH", 1, "malformed_or_reused_paper_reduce_order"),
        ("SPY", 200, "paper_sale_does_not_match_reduced_position"),
    ]:
        candidate = deepcopy(doc)
        candidate["order_plan"]["orders"][0]["symbol"] = symbol
        candidate["order_plan"]["orders"][0]["quantity"] = qty
        approved_by_signer = create_paper_permit(
            candidate, manifest, risk, reviewer="human-review",
            expires_at="2026-11-11T16:00:00+00:00",
            nonce="signed-corrupted-" + symbol,
            signing_key=SIGNER, operator_policy=policy)
        result = verify_paper_release(
            candidate, manifest=manifest, risk_snapshot=risk,
            permit=approved_by_signer, operator_policy=policy,
            verification_key=VERIFIER, now=NOW)
        assert result["paper_release_eligible"] is False
        assert expected in result["reason_codes"]


def test_valid_signature_cannot_approve_one_share_as_twenty_percent_reduction(tmp_path):
    doc, risk, manifest, _, policy, _ = _fixture(tmp_path)
    doc["order_plan"]["orders"][0]["quantity"] = 1.0
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="human-risk-officer",
        expires_at="2026-11-11T16:00:00Z", nonce="tiny-sell",
        signing_key=SIGNER, operator_policy=policy)
    verdict = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert not verdict["paper_release_eligible"]
    assert "paper_order_quantities_do_not_reconcile_target" in verdict["reason_codes"]
    assert "independent_full_fill_concentration_exceeded" in verdict["reason_codes"]
    assert verdict["independently_measured"]["paper_intent"][
        "modeled_full_fill_weights"][0] > 0.68


def test_new_signed_but_inconsistent_quote_snapshot_fails_closed(tmp_path):
    doc, risk, _, _, policy, path = _fixture(tmp_path)
    risk["prices"]["SPY"] = 101.0
    path.write_text(json.dumps(risk))
    manifest = build_manifest(
        decision_asof=ASOF, files={"risk_snapshot": path},
        config={"paper_risk_policy_version": "test-1"},
        source_version={"commit": "test"})
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="human-risk-officer",
        expires_at="2026-11-11T16:00:00Z", nonce="bad-quoted-nav",
        signing_key=SIGNER, operator_policy=policy)
    verdict = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert not verdict["paper_release_eligible"]
    assert "missing_independent_paper_cashflow_evidence" in verdict["reason_codes"]


def test_resigned_understated_turnover_cannot_override_operator_cap(tmp_path):
    doc, risk, manifest, _, _, path = _fixture(tmp_path)
    policy = PaperRiskLimits(max_es95=0.05, max_weight=0.60,
                             max_turnover=0.30)
    # A *new valid signature* certifies the applicant's false self-report.
    # The independent verifier must still reconstruct the 40% L1 turnover.
    doc["gate"]["turnover"] = 0.0
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="human-risk-officer",
        expires_at="2026-11-11T16:00:00Z", nonce="false-turnover",
        signing_key=SIGNER, operator_policy=policy)
    result = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert result["paper_release_eligible"] is False
    assert result["broker_execution_allowed"] is False
    assert "independent_full_fill_turnover_exceeded" in result["reason_codes"]
    assert "signed_turnover_understates_order_plan" in result["reason_codes"]
    assert result["independently_measured"]["paper_intent"][
        "independent_full_fill_turnover"] == pytest.approx(0.4)


def test_resigned_turnover_misreport_denied_even_below_operator_cap(tmp_path):
    doc, risk, manifest, _, policy, _ = _fixture(tmp_path)
    doc["gate"]["turnover"] = -0.1
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="human-risk-officer",
        expires_at="2026-11-11T16:00:00Z", nonce="negative-turnover",
        signing_key=SIGNER, operator_policy=policy)
    result = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert not result["paper_release_eligible"]
    assert "signed_turnover_understates_order_plan" in result["reason_codes"]
    assert "independent_turnover_exceeded" in result["reason_codes"]


@pytest.mark.parametrize("overrides", [
    {"max_snapshot_age_seconds": float("inf")},
    {"max_snapshot_age_seconds": float("nan")},
    {"max_snapshot_age_seconds": True},
    {"max_snapshot_age_seconds": 900.5},
    {"max_snapshot_age_seconds": 90000},
    {"max_es95": True},
    {"max_turnover": "0.5"},
    {"max_weight": float("nan")},
])
def test_operator_owned_policy_does_not_accept_untyped_or_infinite_limits(overrides):
    with pytest.raises(ValueError, match="invalid independently governed"):
        PaperRiskLimits(**overrides)


def test_missing_gate_turnover_yields_strict_json_safe_refusal(tmp_path):
    doc, risk, manifest, _, policy, _ = _fixture(tmp_path)
    del doc["gate"]["turnover"]
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="human-risk-officer",
        expires_at="2026-11-11T16:00:00Z", nonce="missing-turnover",
        signing_key=SIGNER, operator_policy=policy)
    verdict = verify_paper_release(
        doc, risk_snapshot=risk, manifest=manifest, permit=permit,
        operator_policy=policy, verification_key=VERIFIER, now=NOW)
    assert verdict["paper_release_eligible"] is False
    assert verdict["independently_measured"]["paper_intent"][
        "signed_gate_turnover"] is None
    assert "signed_turnover_understates_order_plan" in verdict["reason_codes"]
    json.dumps(verdict, allow_nan=False)
