"""Atomic, separately verified paper risk-reduction staging.

Unlike the unrestricted OFFLINE simulation ledger, this adapter rechecks
both real RFA gates, validates a human-signed paper permit, and stages only
the exact SELL orders bound to that permit. The permit and orders are
consumed together inside one local SQLite transaction; never a broker call.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from reflexive.research.paper_ledger import PaperLedger, PaperStageDenied
from rfa.paper_release import _paper_preflight


def apply(doc: dict, *, ledger_path: str | Path,
          manifest_path: str | Path, risk_snapshot_path: str | Path,
          permit_path: str | Path, operator_policy_path: str | Path,
          verification_key, now: str | None = None) -> dict:
    out = deepcopy(doc)
    out["approved_paper_stage"] = {
        "status": "blocked", "broker_execution_allowed": False,
        "staged": False, "reason_codes": ["paper_stage_not_verified"],
    }
    asof = now or datetime.now(timezone.utc).isoformat()
    if not Path(ledger_path).exists():
        out["approved_paper_stage"]["reason_codes"] = [
            "preinitialized_paper_ledger_required"]
        return out
    # MUST NOT consume a separate nonce ledger here: permit usage, account
    # reservations, and staged orders need to succeed/fail atomically in
    # the SAME SQLite database to avoid orphaned approval/cash balances.
    # Read-only preflight is NOT an eligibility or nonce-consumption permit.
    # The existing PaperLedger validates the same signed input and consumes
    # the nonce and SELL order reservations atomically as one transaction.
    reasons, _detail, evidence = _paper_preflight(
        doc, manifest_path=manifest_path,
        risk_snapshot_path=risk_snapshot_path, permit_path=permit_path,
        operator_policy_path=operator_policy_path,
        verification_key=verification_key, now=asof)
    if reasons or evidence is None:
        out["approved_paper_stage"]["reason_codes"] = (
            reasons or ["paper_release_verification_failed"])
        return out
    manifest, risk, permit, operator_policy = evidence
    try:
        ledger = PaperLedger(ledger_path)
        try:
            staging = ledger.stage_verified_reduction(
                doc, manifest=manifest, risk_snapshot=risk,
                permit=permit, operator_policy=operator_policy,
                verification_key=verification_key, now=asof)
            state = ledger.snapshot()
        finally:
            ledger.close()
        out["approved_paper_stage"] = {
            "status": "staged_verified_paper_reduction",
            "staged": True, "broker_execution_allowed": False,
            "reason_codes": ["signed_risk_reduction_staged_atomically"],
            "proof": staging, "ledger_snapshot": state,
            "limitations": [
                "Only a local offline sandbox; not broker or exchange reconciliation.",
                "A test replay clock is not a trusted operational clock.",
                "The previous holdings/risk snapshot lacks vendor/custodian attestation.",
                "Paper permit issuer identity and public key custody require independent governance.",
            ],
        }
    except PaperStageDenied as exc:
        out["approved_paper_stage"] = {
            "status": "blocked", "staged": False,
            "broker_execution_allowed": False,
            "reason_codes": sorted(set(exc.reason_codes)),
        }
    except (OSError, ValueError, TypeError, KeyError,
            OverflowError) as exc:
        out["approved_paper_stage"] = {
            "status": "blocked", "staged": False,
            "broker_execution_allowed": False,
            "reason_codes": ["atomic_paper_stage_invalid_evidence"],
            "error_type": type(exc).__name__,
        }
    return out
