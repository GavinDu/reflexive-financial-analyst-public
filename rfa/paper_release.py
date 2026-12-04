"""RFA adapter: last-mile independent PAPER-ONLY release guard.

The main RFA pipeline can produce research proposals, but the paper release
requires an *out-of-band* operator permit, manifest-bound risk data, a
separate policy, and a fresh recomputation of the real RFA portfolio and order
gates. This module has no broker imports or submit action.
"""
from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from reflexive.research.paper_authority import (
    PaperNonceLedger,
    PaperRiskLimits,
    verify_paper_release,
)
from rfa.execution_gate import apply as recompute_order_gate
from rfa.gate import apply as recompute_portfolio_gate


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    """Never use last-key-wins parsing for original signed evidence."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate paper release evidence JSON field")
        result[key] = value
    return result


def _nonfinite_json_constant(value: str) -> None:
    raise ValueError("nonfinite paper release evidence JSON literal")


def _load_strict_json(path: str | Path):
    return json.loads(
        Path(path).read_text(), object_pairs_hook=_unique_json_object,
        parse_constant=_nonfinite_json_constant)


def _paper_preflight(doc: dict, *, manifest_path: str | Path,
                     risk_snapshot_path: str | Path,
                     permit_path: str | Path,
                     operator_policy_path: str | Path,
                     verification_key, now: str) -> tuple:
    """Private read-only risk/permit inspection; DOES NOT grant permission.

    The public paper_release API owns its nonce store. The atomic stage
    path uses this same calculation, but its PaperLedger consumes the
    nonce, portfolio and exact SELL orders in ONE transaction.
    """
    reasons: list[str] = []
    detail: dict = {}
    evidence = None
    if doc.get("schema") != "rfa/1":
        reasons.append("paper_release_requires_rfa_1_document")
    try:
        manifest = _load_strict_json(manifest_path)
        risk = _load_strict_json(risk_snapshot_path)
        permit = _load_strict_json(permit_path)
        policy = PaperRiskLimits(**_load_strict_json(operator_policy_path))
        recomputed_gate = recompute_portfolio_gate(doc)["gate"]
        if recomputed_gate != doc.get("gate"):
            reasons.append("portfolio_gate_replay_mismatch")
        checked = deepcopy(doc)
        checked["gate"] = recomputed_gate
        order_gate = recompute_order_gate(checked)["execution_gate"]
        if order_gate != doc.get("execution_gate"):
            reasons.append("order_gate_replay_mismatch")
        detail = verify_paper_release(
            doc, manifest=manifest, risk_snapshot=risk, permit=permit,
            operator_policy=policy, verification_key=verification_key,
            now=now)
        if not detail["paper_release_eligible"]:
            reasons.extend(detail["reason_codes"])
        evidence = (manifest, risk, permit, policy)
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        reasons.append("paper_release_verification_failed")
        detail = {"error_type": type(exc).__name__}
    return sorted(set(reasons)), detail, evidence


def apply(doc: dict, *, manifest_path: str | Path,
          risk_snapshot_path: str | Path, permit_path: str | Path,
          operator_policy_path: str | Path, verification_key,
          nonce_ledger_path: str | Path | None = None,
          now: str | None = None) -> dict:
    if not isinstance(doc, dict):
        raise TypeError("paper release requires a versioned RFA document")
    out = deepcopy(doc)
    at = now if now is not None else datetime.now(UTC).isoformat()
    reasons, detail, evidence = _paper_preflight(
        doc, manifest_path=manifest_path,
        risk_snapshot_path=risk_snapshot_path,
        permit_path=permit_path,
        operator_policy_path=operator_policy_path,
        verification_key=verification_key, now=at)
    if (not isinstance(nonce_ledger_path, (str, Path))
            or not str(nonce_ledger_path).strip()):
        reasons.append("missing_durable_paper_nonce_ledger")
    else:
        nonce_path = Path(nonce_ledger_path)
        if (nonce_path.is_symlink()
                or (nonce_path.exists() and not nonce_path.is_file())):
            reasons.append("invalid_durable_paper_nonce_ledger")
    if not reasons and evidence is not None:
        manifest, risk, permit, policy = evidence
        try:
            ledger = PaperNonceLedger(nonce_ledger_path)
            try:
                if not ledger.consume(
                    doc, manifest=manifest, risk_snapshot=risk,
                    permit=permit, operator_policy=policy,
                    verification_key=verification_key, now=at):
                    reasons.append("paper_permit_replay_or_expired")
            finally:
                ledger.close()
        except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
            reasons.append("paper_release_verification_failed")
            detail = {"error_type": type(exc).__name__}
    out["paper_release"] = {
        "paper_release_eligible": not reasons,
        "broker_execution_allowed": False,
        "status": "paper_only" if not reasons else "blocked",
        "reason_codes": sorted(set(reasons)) or ["independently_verified_paper_release"],
        "independent_risk": detail.get("independently_measured", {}),
        "limitations": [
            "Ed25519 requires a separately protected reviewer private key and pinned verifier public key; local SQLite remains unaudited custody.",
            "Manifest-bound risk snapshot still needs independent vendor/source custody.",
            "Broker execution is prohibited; this authorizes only paper replay.",
        ],
    }
    return out
