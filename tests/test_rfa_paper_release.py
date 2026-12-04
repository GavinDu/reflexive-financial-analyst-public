"""End-to-end paper authorization uses recomputed gates and independent evidence."""
from __future__ import annotations

from copy import deepcopy
import json
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from rfa.gate import apply as gate
from rfa.execution_gate import apply as execution_gate
from rfa.paper_release import apply as paper_release
from reflexive.research.paper_authority import (
    PaperRiskLimits, create_paper_permit,
)
from reflexive.research.provenance import build_manifest


SIGNER = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
VERIFIER = SIGNER.public_key()
ASOF = "2026-11-11T14:00:00+00:00"


def setup(tmp_path):
    scenarios = [[-0.02 if i % 10 == 0 else 0.003, 0.0]
                 for i in range(60)]
    doc = {
        "schema": "rfa/1", "asof": ASOF,
        "book": {"total_market_value": 10000, "positions": [
            {"ticker": "SPY", "quantity": 70, "weight": 0.7,
             "market_value": 7000},
            {"ticker": "CASH", "weight": 0.3,
             "market_value": 3000}]},
        "policy": {"allocation": {"es_budget": 0.1, "alpha": 0.95},
                   "constraints": {"cash_floor": 0.10}},
        "scenarios": {"assets": ["SPY", "CASH"],
                      "returns": scenarios, "historical_count": 60},
        "proposal": {"status": "candidate", "constraint_status": "passed",
                     "assets": ["SPY", "CASH"], "weights": [0.5, 0.5],
                     "risk_intent": "risk_reduction",
                     "turnover": 0.4, "cvar": 0.05},
        "order_plan": {"status": "candidate_paper_only", "mode": "paper_only",
                       "orders": [{"order_id": "planned-1", "symbol": "SPY",
                                   "side": "SELL", "quantity": 20.0,
                                   "limit_price": 100.0,
                                   "commission_bps": 2.0}]},
    }
    doc = gate(doc)
    assert doc["gate"]["act"] is True
    doc = execution_gate(doc)
    assert doc["execution_gate"]["paper_plan_valid"] is True
    risk = {"asof": ASOF, "assets": ["SPY", "CASH"],
            "prior_weights": [0.7, 0.3],
            "net_asset_value": 10000.0,
            "prices": {"SPY": 100.0},
            "scenario_returns": scenarios,
            "liquidity": {"SPY": 0.8, "CASH": 1.0}}
    risk_path = tmp_path / "risk.json"
    risk_path.write_text(json.dumps(risk))
    manifest = build_manifest(
        decision_asof=ASOF, files={"risk_snapshot": risk_path},
        config={"config_version": "separate-operator-policy-test"},
        source_version={"commit": "fixture"})
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    policy = PaperRiskLimits(max_es95=0.05, max_weight=0.6,
                             max_turnover=0.5)
    policy_path = tmp_path / "operator_policy.json"
    policy_path.write_text(json.dumps(policy.__dict__))
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="independent-risk-reviewer",
        expires_at="2026-11-11T16:00:00+00:00",
        nonce="approved-batch-001", signing_key=SIGNER,
        operator_policy=policy)
    permit_path = tmp_path / "permit.json"
    permit_path.write_text(json.dumps(permit))
    return doc, dict(
        manifest_path=manifest_path, risk_snapshot_path=risk_path,
        permit_path=permit_path, operator_policy_path=policy_path,
        verification_key=VERIFIER, nonce_ledger_path=tmp_path / "used_nonces.sqlite3",
        now="2026-11-11T14:01:00+00:00",
    )


def test_computed_risk_and_human_permit_required_to_release_paper(tmp_path):
    doc, params = setup(tmp_path)
    approved = paper_release(doc, **params)["paper_release"]
    assert approved["paper_release_eligible"] is True
    assert approved["broker_execution_allowed"] is False
    assert paper_release(doc, **params)["paper_release"]["paper_release_eligible"] is False


def test_unauthenticated_forged_gate_is_rejected_despite_valid_old_signature(tmp_path):
    doc, params = setup(tmp_path)
    manipulated = deepcopy(doc)
    manipulated["gate"]["cvar"] = 0
    verdict = paper_release(manipulated, **params)["paper_release"]
    assert verdict["paper_release_eligible"] is False
    assert "portfolio_gate_replay_mismatch" in verdict["reason_codes"]


def test_missing_key_and_untrusted_policy_replacement_fail_closed(tmp_path):
    doc, params = setup(tmp_path)
    invalid = paper_release(doc, **dict(params, verification_key=None))["paper_release"]
    assert not invalid["paper_release_eligible"]
    params["operator_policy_path"].write_text(json.dumps(
        PaperRiskLimits(max_es95=1.0, max_weight=1.0).__dict__))
    invalid = paper_release(doc, **params)["paper_release"]
    assert not invalid["paper_release_eligible"]
    assert "paper_approval_binding_mismatch" in invalid["reason_codes"]


def _stage_params(params, account_path):
    return {
        "ledger_path": account_path,
        "manifest_path": params["manifest_path"],
        "risk_snapshot_path": params["risk_snapshot_path"],
        "permit_path": params["permit_path"],
        "operator_policy_path": params["operator_policy_path"],
        "verification_key": params["verification_key"],
        "now": params["now"],
    }


def test_signed_sell_only_batch_stages_atomically_once_with_ledger_reconciliation(tmp_path):
    from rfa.approved_paper_stage import apply as stage
    from reflexive.research.paper_ledger import PaperLedger

    doc, params = setup(tmp_path)
    account = tmp_path / "approved-sells.sqlite3"
    ledger = PaperLedger(account)
    ledger.initialize(cash=3000, positions={"SPY": 70})
    ledger.close()
    approved = stage(doc, **_stage_params(params, account))["approved_paper_stage"]
    assert approved["status"] == "staged_verified_paper_reduction"
    assert approved["staged"] is True
    assert approved["broker_execution_allowed"] is False
    assert approved["proof"]["n_orders_staged"] == 1
    assert approved["ledger_snapshot"]["orders"][0]["approval_nonce"] == "approved-batch-001"
    assert approved["ledger_snapshot"]["approved_paper_reductions"][0]["reviewer"] == "independent-risk-reviewer"
    repeat = stage(doc, **_stage_params(params, account))["approved_paper_stage"]
    assert repeat["staged"] is False
    assert repeat["status"] == "blocked"
    assert "paper_permit_nonce_already_staged" in repeat["reason_codes"]
    ledger = PaperLedger(account)
    assert len(ledger.snapshot()["orders"]) == 1
    assert len(ledger.snapshot()["approved_paper_reductions"]) == 1
    ledger.close()


def test_signed_batch_rejects_stale_account_and_forged_flag(tmp_path):
    from rfa.approved_paper_stage import apply as stage
    from reflexive.research.paper_ledger import PaperLedger

    doc, params = setup(tmp_path)
    account = tmp_path / "stale-book.sqlite3"
    ledger = PaperLedger(account)
    ledger.initialize(cash=3000, positions={"SPY": 69})
    ledger.close()
    verdict = stage(doc, **_stage_params(params, account))["approved_paper_stage"]
    assert verdict["staged"] is False
    assert verdict["broker_execution_allowed"] is False
    assert "paper_account_position_stale" in verdict["reason_codes"]
    ledger = PaperLedger(account)
    assert ledger.snapshot()["orders"] == []
    ledger.close()
    forged = deepcopy(doc)
    forged["order_plan"]["orders"][0]["side"] = "BUY"
    forged["paper_release"] = {"paper_release_eligible": True}
    result = stage(forged, **_stage_params(params, account))["approved_paper_stage"]
    assert result["staged"] is False


def test_signed_multi_order_batch_rolls_back_on_missing_commission(tmp_path):
    from rfa.approved_paper_stage import apply as stage
    from reflexive.research.paper_ledger import PaperLedger

    doc, params = setup(tmp_path)
    doc["order_plan"]["orders"].append({
        "order_id": "second-no-cost", "symbol": "SPY", "side": "SELL",
        "quantity": 5.0, "limit_price": 100.0,
        # Deliberately not signed commission_bps.
    })
    doc = execution_gate(doc)
    assert doc["execution_gate"]["paper_plan_valid"]
    manifest = json.loads(params["manifest_path"].read_text())
    risk = json.loads(params["risk_snapshot_path"].read_text())
    policy = PaperRiskLimits(**json.loads(params["operator_policy_path"].read_text()))
    permit = create_paper_permit(
        doc, manifest, risk, reviewer="risk-owner",
        expires_at="2026-11-11T16:00:00Z", nonce="batch-rollback-case",
        signing_key=SIGNER, operator_policy=policy)
    params["permit_path"].write_text(json.dumps(permit))
    account = tmp_path / "rollback.sqlite3"
    ledger = PaperLedger(account)
    ledger.initialize(cash=3000, positions={"SPY": 70})
    ledger.close()
    failed = stage(doc, **_stage_params(params, account))["approved_paper_stage"]
    assert failed["status"] == "blocked"
    assert failed["staged"] is False
    assert "signed_order_commission_missing" in failed["reason_codes"]
    ledger = PaperLedger(account)
    state = ledger.snapshot()
    assert state["orders"] == []
    assert state["approved_paper_reductions"] == []
    assert state["positions"]["SPY"] == 70
    ledger.close()


def test_existing_unreviewed_open_order_blocks_signed_batch(tmp_path):
    from rfa.approved_paper_stage import apply as stage
    from reflexive.research.paper_ledger import PaperLedger

    doc, params = setup(tmp_path)
    account = tmp_path / "unreviewed-open.sqlite3"
    ledger = PaperLedger(account)
    ledger.initialize(cash=3000, positions={"SPY": 70})
    assert ledger.stage({
        "mode": "paper_only", "order_id": "sandbox-buy",
        "symbol": "SPY", "side": "BUY", "quantity": 1.0,
        "limit_price": 100.0, "commission_bps": 2.0,
        "submitted_at": "2026-11-11T14:00:30Z",
    })
    ledger.close()
    blocked = stage(doc, **_stage_params(params, account))["approved_paper_stage"]
    assert not blocked["staged"]
    assert "unreconciled_open_paper_orders" in blocked["reason_codes"]
    ledger = PaperLedger(account)
    assert len(ledger.snapshot()["orders"]) == 1
    assert ledger.snapshot()["orders"][0]["approval_nonce"] is None
    assert ledger.snapshot()["approved_paper_reductions"] == []
    ledger.close()


def test_approved_stage_cannot_ignore_pending_sell_receivable(tmp_path):
    from rfa.approved_paper_stage import apply as stage
    from reflexive.research.paper_ledger import PaperLedger

    doc, params = setup(tmp_path)
    account = tmp_path / "pending-settlement.sqlite3"
    ledger = PaperLedger(account)
    ledger.initialize(cash=3000, positions={"SPY": 70, "TLT": 1})
    ledger.stage({
        "mode": "paper_only", "order_id": "old-sale",
        "symbol": "TLT", "side": "SELL", "quantity": 1,
        "limit_price": 100, "commission_bps": 2,
        "submitted_at": "2026-11-11T13:50:00Z",
    })
    ledger.fill(
        fill_id="old-sale-fill", order_id="old-sale", quantity=1,
        price=100, observed_at="2026-11-11T13:55:00Z",
        settles_at="2026-11-12T15:00:00Z")
    assert ledger.snapshot()["unsettled_sell_proceeds"] > 0
    assert ledger.snapshot()["positions"]["TLT"] == 0
    assert all(o["state"] != "OPEN" for o in ledger.snapshot()["orders"])
    ledger.close()
    verdict = stage(doc, **_stage_params(params, account))["approved_paper_stage"]
    assert verdict["staged"] is False
    assert "unsettled_paper_sale_proceeds" in verdict["reason_codes"]
    ledger = PaperLedger(account)
    state = ledger.snapshot()
    assert len(state["orders"]) == 1
    assert not state["approved_paper_reductions"]
    ledger.close()


def test_valid_signed_permit_cannot_backdate_settled_paper_account(tmp_path):
    from rfa.approved_paper_stage import apply as stage
    from reflexive.research.paper_ledger import PaperLedger

    doc, params = setup(tmp_path)
    account = tmp_path / "already-settled-future.sqlite3"
    ledger = PaperLedger(account)
    # A prior TLT liquidation's later proceeds make today's cash match
    # the signed $3,000 book, despite not having been available at asof.
    ledger.initialize(cash=2900, positions={"SPY": 70, "TLT": 1})
    assert ledger.stage({
        "mode": "paper_only", "order_id": "tlt-sale",
        "symbol": "TLT", "side": "SELL", "quantity": 1,
        "limit_price": 100, "commission_bps": 0,
        "submitted_at": "2026-11-11T13:50:00Z",
    })
    ledger.fill(
        fill_id="tlt-fill", order_id="tlt-sale", quantity=1,
        price=100, observed_at="2026-11-11T13:55:00Z",
        settles_at="2026-11-12T15:00:00Z")
    ledger.settle(asof="2026-11-12T15:00:00Z")
    assert ledger.snapshot()["cash_settled"] == 3000
    assert ledger.snapshot()["unsettled_sell_proceeds"] == 0
    ledger.close()
    # The fresh valid permit itself remains eligible under the model;
    # the independent account clock is what prevents the backdated stage.
    result = stage(doc, **_stage_params(params, account))["approved_paper_stage"]
    assert not result["staged"]
    assert "paper_event_clock_backdated" in result["reason_codes"]
    ledger = PaperLedger(account)
    assert not ledger.snapshot()["approved_paper_reductions"]
    assert len(ledger.snapshot()["orders"]) == 1
    ledger.close()


def test_direct_python_release_cannot_skip_nonce_replay_protection(tmp_path):
    doc, params = setup(tmp_path)
    original = params.pop("nonce_ledger_path")
    denied = paper_release(doc, **params)["paper_release"]
    assert denied["paper_release_eligible"] is False
    assert "missing_durable_paper_nonce_ledger" in denied["reason_codes"]
    assert denied["broker_execution_allowed"] is False
    params["nonce_ledger_path"] = original
    first = paper_release(doc, **params)["paper_release"]
    assert first["paper_release_eligible"] is True
    second = paper_release(doc, **params)["paper_release"]
    assert second["paper_release_eligible"] is False
    assert second["broker_execution_allowed"] is False


def test_forged_schema_and_duplicate_signed_json_never_authorize(tmp_path):
    doc, params = setup(tmp_path)
    forged = deepcopy(doc)
    forged["schema"] = "untrusted/2"
    out = paper_release(forged, **params)["paper_release"]
    assert not out["paper_release_eligible"]
    assert "paper_release_requires_rfa_1_document" in out["reason_codes"]
    original = json.loads(params["permit_path"].read_text())
    payload = json.dumps(original)
    params["permit_path"].write_text(
        payload[:-1] + ',"nonce":' + json.dumps(original["nonce"]) + "}")
    out = paper_release(doc, **params)["paper_release"]
    assert not out["paper_release_eligible"]
    assert "paper_release_verification_failed" in out["reason_codes"]


def test_nonstandard_nan_and_duplicated_operator_policy_block(tmp_path):
    doc, params = setup(tmp_path)
    original = json.loads(params["operator_policy_path"].read_text())
    text = json.dumps(original)
    params["operator_policy_path"].write_text(
        text[:-1] + ',"max_weight":' + json.dumps(original["max_weight"]) + "}")
    denied = paper_release(doc, **params)["paper_release"]
    assert denied["paper_release_eligible"] is False
    assert "paper_release_verification_failed" in denied["reason_codes"]
    params["operator_policy_path"].write_text(
        text[:-1] + ',"extra_value":NaN}')
    denied = paper_release(doc, **params)["paper_release"]
    assert denied["paper_release_eligible"] is False
    assert denied["broker_execution_allowed"] is False


def test_linked_or_directory_nonce_path_never_authorizes(tmp_path):
    doc, params = setup(tmp_path)
    params["nonce_ledger_path"] = tmp_path
    invalid = paper_release(doc, **params)["paper_release"]
    assert invalid["paper_release_eligible"] is False
    assert "invalid_durable_paper_nonce_ledger" in invalid["reason_codes"]
    params["nonce_ledger_path"] = tmp_path / "linked.db"
    params["nonce_ledger_path"].symlink_to(tmp_path / "actual.db")
    invalid = paper_release(doc, **params)["paper_release"]
    assert invalid["paper_release_eligible"] is False
    assert "invalid_durable_paper_nonce_ledger" in invalid["reason_codes"]
