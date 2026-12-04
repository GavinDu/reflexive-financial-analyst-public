"""Independent, PAPER-ONLY release authority; no broker adapter exists.

Untrusted RFA documents cannot grant permission by setting 'approved': True.
The reviewer's private signing key remains out-of-band, and each permit is bound to
the exact decision, risk snapshot and content-addressed source manifest.

Ed25519 permits can be verified with a PUBLIC key without exposing reviewer's
private signing key. Operator identity, key custody, WORM storage, revocation
and live broker permissions still need independently operated infrastructure.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey,
)
import math
from pathlib import Path
import sqlite3

import numpy as np

from reflexive.research.provenance import verify_manifest
from reflexive.research.risk import scenario_cvar_loss


def _blob(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(value: object) -> str:
    return sha256(_blob(value)).hexdigest()


def _public_key_id(key: Ed25519PublicKey) -> str:
    return sha256(key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw)).hexdigest()


def _utc(when: str) -> datetime:
    dt = datetime.fromisoformat(str(when).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamp missing timezone")
    return dt.astimezone(timezone.utc)


_BOUND_KEYS = ("asof", "book", "policy", "proposal", "scenarios", "quotes",
               "open_orders", "order_plan", "gate", "execution_gate")


def decision_digest(doc: dict) -> str:
    return _digest({key: doc.get(key) for key in _BOUND_KEYS})


@dataclass(frozen=True)
class PaperRiskLimits:
    """Independent operator-owned configuration; NEVER from proposal JSON."""
    max_es95: float = 0.08
    max_weight: float = 0.40
    max_turnover: float = 0.75
    max_pair_correlation: float = 0.90
    min_liquidity: float = 0.15
    max_snapshot_age_seconds: int = 900
    halt_new_risk: bool = False
    policy_version: str = "paper-operator-v1"

    def __post_init__(self):
        # Runtime JSON is not type-checked by dataclass annotations.
        # In particular max_snapshot_age_seconds=Infinity would remove the
        # stale-source guard even for a validly signed operator policy.
        numeric = (self.max_es95, self.max_weight, self.max_turnover,
                   self.max_pair_correlation, self.min_liquidity)
        if (any(not isinstance(x, (float, int)) or isinstance(x, bool)
                or not math.isfinite(x) for x in numeric)
                or not 0 < self.max_es95 <= 1
                or not 0 < self.max_weight <= 1
                or not 0 < self.max_turnover <= 2
                or not -1 < self.max_pair_correlation < 1
                or not 0 <= self.min_liquidity <= 1
                or not isinstance(self.max_snapshot_age_seconds, int)
                or isinstance(self.max_snapshot_age_seconds, bool)
                or not 1 <= self.max_snapshot_age_seconds <= 86400
                or not isinstance(self.halt_new_risk, bool)
                or not isinstance(self.policy_version, str)
                or not self.policy_version.strip()):
            raise ValueError("invalid independently governed paper limits")


def create_paper_permit(doc: dict, manifest: dict, risk_snapshot: dict,
                        *, reviewer: str, expires_at: str, nonce: str,
                        signing_key: Ed25519PrivateKey,
                        operator_policy: PaperRiskLimits) -> dict:
    """Privileged human review service only. Not exposed via the RFA CLI."""
    if not isinstance(signing_key, Ed25519PrivateKey):
        raise TypeError("a dedicated reviewer's Ed25519 private key is required")
    if not reviewer.strip() or not nonce.strip():
        raise ValueError("reviewer and unique nonce required")
    verify_manifest(manifest)
    if not isinstance(risk_snapshot, dict):
        raise ValueError("risk snapshot must be JSON object")
    if not _utc(expires_at) > _utc(doc["asof"]):
        raise ValueError("permit must expire after decision")
    permit = {
        "schema": "rfa/paper-permit/2", "scope": "paper_only",
        "signer_key_id": _public_key_id(signing_key.public_key()),
        "reviewer": reviewer, "nonce": nonce, "expires_at": expires_at,
        "decision_sha256": decision_digest(doc),
        "manifest_sha256": manifest["manifest_sha256"],
        "risk_snapshot_sha256": _digest(risk_snapshot),
        "operator_policy_sha256": _digest(operator_policy.__dict__),
    }
    permit["ed25519_signature"] = signing_key.sign(_blob(permit)).hex()
    return permit


def _check_independent_risk(doc: dict, risk: dict,
                            limits: PaperRiskLimits,
                            asof: datetime) -> tuple[dict, list[str]]:
    reasons = []
    measured = {}
    # An independently governed operator halt cannot be overridden by
    # a proposal, LLM assertion, approved research registry entry or
    # otherwise valid human paper permit. A distinct reviewed risk-reduction
    # workflow would be required; it is not implemented here.
    if limits.halt_new_risk:
        reasons.append("independent_kill_switch_engaged")
    try:
        timestamp = _utc(risk["asof"])
        age = (asof - timestamp).total_seconds()
        if not 0 <= age <= limits.max_snapshot_age_seconds:
            reasons.append("risk_snapshot_stale_or_future")
        assets = list(risk["assets"])
        proposal = doc["proposal"]
        if (assets != proposal["assets"] or len(set(assets)) != len(assets)):
            raise ValueError("risk asset order mismatch")
        w = np.asarray(proposal["weights"], dtype=float)
        scenarios = np.asarray(risk["scenario_returns"], dtype=float)
        if (w.ndim != 1 or scenarios.ndim != 2
                or scenarios.shape[1] != len(assets)
                or scenarios.shape[0] < 40 or not np.isfinite(w).all()
                or not np.isfinite(scenarios).all()
                or (w < 0).any() or abs(float(w.sum()) - 1.0) > 1e-6):
            raise ValueError("invalid trusted scenarios or allocation")
        es = scenario_cvar_loss(scenarios, w, 0.95)
        measured["cvar95"] = es
        if es > limits.max_es95:
            reasons.append("independent_cvar_exceeded")
        max_weight = float(max(w[i] for i, asset in enumerate(assets)
                               if asset != "CASH") if any(
            a != "CASH" for a in assets) else 0)
        measured["largest_risky_weight"] = max_weight
        if max_weight > limits.max_weight:
            reasons.append("independent_concentration_exceeded")
        turnover = float((doc.get("gate") or {}).get("turnover", float("nan")))
        if not math.isfinite(turnover) or not 0 <= turnover <= limits.max_turnover:
            reasons.append("independent_turnover_exceeded")
        liquidity = risk["liquidity"]
        for asset, weight in zip(assets, w):
            if asset == "CASH" or weight < 1e-9:
                continue
            liquidity_score = float(liquidity[asset])
            if not math.isfinite(liquidity_score) or liquidity_score < limits.min_liquidity:
                reasons.append("independent_liquidity_exceeded")
                break
        # Compute stress co-movement rather than trusting a supplied
        # self-reported top-10 correlation metric.
        active = [i for i, a in enumerate(assets)
                  if a != "CASH" and w[i] > 1e-9
                  and scenarios[:, i].std() > 1e-10]
        if len(active) >= 2:
            cor = np.corrcoef(scenarios[:, active], rowvar=False)
            off_diag = cor[np.triu_indices(len(active), k=1)]
            worst = float(np.max(off_diag))
            measured["max_pair_correlation"] = worst
            if not math.isfinite(worst) or worst > limits.max_pair_correlation:
                reasons.append("independent_correlation_exceeded")
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        reasons.append("missing_or_invalid_trusted_risk_inputs")
    return measured, sorted(set(reasons))


def _check_risk_reduction_intent(doc: dict, risk: dict,
                                 limits: PaperRiskLimits) -> tuple[dict, list[str]]:
    """No new paper alpha/risk tilts without an independently proven model.

    Risk reduction is intentionally narrow: SELL-only and all risky asset
    weights weakly decrease, cash weakly increases, CVaR cannot worsen.
    Require an independently supplied prior allocation from the manifest-
    bound risk snapshot AND reconciliation to the signed book. This is not
    authority for live orders or even for an unsupervised paper broker.
    """
    reasons: list[str] = []
    observed: dict = {}
    try:
        proposal = doc["proposal"]
        assets = list(proposal["assets"])
        new = np.asarray(proposal["weights"], dtype=float)
        prior = np.asarray(risk["prior_weights"], dtype=float)
        matrix = np.asarray(risk["scenario_returns"], dtype=float)
        if (proposal.get("risk_intent") != "risk_reduction"
                or not isinstance(assets, list) or len(set(assets)) != len(assets)
                or "CASH" not in assets or new.shape != prior.shape
                or new.shape != (len(assets),) or matrix.ndim != 2
                or matrix.shape[1] != len(assets)
                or matrix.shape[0] < 40
                or not np.isfinite(prior).all() or not np.isfinite(new).all()
                or not np.isfinite(matrix).all()
                or (prior < -1e-10).any() or (new < -1e-10).any()
                or abs(prior.sum() - 1) > 1e-6
                or abs(new.sum() - 1) > 1e-6):
            raise ValueError("invalid source-anchored risk-reduction weights")
        # A prior book without independently reconciled position weights
        # cannot establish that the candidate actually reduces exposure.
        book = doc["book"]
        positions = book["positions"]
        if not isinstance(positions, list) or not positions:
            raise ValueError("missing signed prior positions")
        book_weights = {row["ticker"]: float(row["weight"]) for row in positions}
        if (len(book_weights) != len(positions)
                or set(book_weights) != set(assets)
                or any(not math.isfinite(x) or x < 0 for x in book_weights.values())
                or any(abs(float(prior[i]) - book_weights[asset]) > 1e-5
                       for i, asset in enumerate(assets))):
            raise ValueError("signed book and separately supplied prior weights diverged")
        risky = [i for i, asset in enumerate(assets) if asset != "CASH"]
        if any(new[i] > prior[i] + 1e-8 for i in risky):
            reasons.append("new_risky_exposure_without_calibrated_alpha")
        cash_id = assets.index("CASH")
        if new[cash_id] < prior[cash_id] - 1e-8:
            reasons.append("risk_reduction_cash_not_increasing")
        plan = doc["order_plan"]
        orders = plan["orders"]
        if (plan.get("mode") != "paper_only"
                or plan.get("status") != "candidate_paper_only"
                or plan.get("blocked")
                or not isinstance(orders, list) or not orders
                or any(not isinstance(o, dict) or o.get("side") != "SELL"
                       for o in orders)):
            reasons.append("risk_reduction_requires_sell_only_plan")
        else:
            by_symbol = {row["ticker"]: row for row in positions}
            used: set[str] = set()
            sells: dict[str, float] = {}
            for order in orders:
                sym = order.get("symbol")
                oid = order.get("order_id")
                qty = float(order.get("quantity", float("nan")))
                px = float(order.get("limit_price", float("nan")))
                if (not isinstance(oid, str) or not oid or oid in used
                        or sym not in assets or sym == "CASH"
                        or not math.isfinite(qty) or qty <= 0
                        or not math.isfinite(px) or px <= 0):
                    reasons.append("malformed_or_reused_paper_reduce_order")
                    continue
                used.add(oid)
                sells[sym] = sells.get(sym, 0.0) + qty
            if not sells:
                reasons.append("risk_reduction_has_no_risky_asset_sales")
            for sym, qty in sells.items():
                previous = float(by_symbol[sym].get("quantity", float("nan")))
                i = assets.index(sym)
                if (not math.isfinite(previous) or previous < qty - 1e-8
                        or new[i] >= prior[i] - 1e-8):
                    reasons.append("paper_sale_does_not_match_reduced_position")
            for i in risky:
                if new[i] < prior[i] - 1e-8 and assets[i] not in sells:
                    reasons.append("reduced_weight_has_no_corresponding_sale")
            # Missing explicit commission is a separately actionable
            # rejection reason; preserve this diagnostic for operators.
            if any("commission_bps" not in order for order in orders):
                reasons.append("signed_order_commission_missing")
            # Signed permissions are insufficient when SELL quantities do
            # not actually yield the proposed lower-risk portfolio.
            # Treat full fills at limits as a *model*, not observed fills.
            try:
                nav = float(risk["net_asset_value"])
                marks = risk["prices"]
                if not math.isfinite(nav) or nav <= 0 or not isinstance(marks, dict):
                    raise ValueError("missing independent NAV/quotes")
                book_nav = book.get("total_market_value")
                if book_nav is not None and (
                        not math.isfinite(float(book_nav))
                        or abs(float(book_nav) - nav) > max(0.02, nav * 1e-5)):
                    raise ValueError("independent NAV does not match signed book")
                marked_values = prior.copy() * nav
                for i in risky:
                    asset = assets[i]
                    price = float(marks[asset])
                    held = float(by_symbol[asset]["quantity"])
                    if (not math.isfinite(price) or price <= 0
                            or not math.isfinite(held) or held < 0
                            or abs(price * held - marked_values[i])
                            > max(0.02, nav * 1e-5)):
                        raise ValueError("independent quotes and prior holdings disagree")
                gross_proceeds = commission = marked_notional = 0.0
                for order in orders:
                    symbol = order["symbol"]
                    quantity = float(order["quantity"])
                    price = float(order["limit_price"])
                    fee_bps = float(order["commission_bps"])
                    if (symbol not in marks or not math.isfinite(quantity)
                            or quantity <= 0 or not math.isfinite(price)
                            or price <= 0 or not math.isfinite(fee_bps)
                            or not 0 <= fee_bps <= 1000):
                        raise ValueError("invalid signed full-fill economics")
                    marked_notional += quantity * float(marks[symbol])
                    marked_values[assets.index(symbol)] -= (
                        quantity * float(marks[symbol]))
                    gross_proceeds += quantity * price
                    commission += quantity * price * fee_bps / 10000
                marked_values[cash_id] += gross_proceeds - commission
                modeled_nav = float(marked_values.sum())
                if (not math.isfinite(modeled_nav) or modeled_nav <= 0
                        or (marked_values < -max(0.02, nav * 1e-8)).any()):
                    raise ValueError("signed full-fill plan not self-financing")
                modeled = np.maximum(marked_values, 0) / modeled_nav
                modeled_es = scenario_cvar_loss(matrix, modeled, alpha=0.95)
                # "Turnover" is the two-sided L1 weight change: a sale of
                # 20% risky NAV moves 20% into CASH and counts as 40%.
                # Independently reconstruct it from orders, not doc.gate.
                # Include worst marked/limit notional so unrealistic limit
                # prices cannot make a large intended sale look small.
                reconstructed_turnover = float(max(
                    np.abs(modeled - prior).sum(),
                    2 * marked_notional / nav, 2 * gross_proceeds / nav))
                reported_turnover = float(
                    (doc.get("gate") or {}).get("turnover", float("nan")))
                observed["independent_full_fill_turnover"] = reconstructed_turnover
                observed["signed_gate_turnover"] = (
                    reported_turnover if math.isfinite(reported_turnover) else None)
                if reconstructed_turnover > limits.max_turnover + 1e-8:
                    reasons.append("independent_full_fill_turnover_exceeded")
                # Tolerate 0.5% NAV discrepancy from fees/marking precision,
                # but never a material underreported trade volume.
                if (not math.isfinite(reported_turnover)
                        or reported_turnover + 0.005 < reconstructed_turnover):
                    reasons.append("signed_turnover_understates_order_plan")
                observed.update({
                    "hypothetical_full_fill_only": True,
                    "modeled_full_fill_weights": modeled.tolist(),
                    "modeled_full_fill_nav": modeled_nav,
                    "modeled_full_fill_cvar95": float(modeled_es),
                    "modeled_commission": commission,
                })
                if np.max(np.abs(modeled - new)) > 1e-3:
                    reasons.append("paper_order_quantities_do_not_reconcile_target")
                if modeled_es > limits.max_es95 + 1e-10:
                    reasons.append("independent_full_fill_cvar_exceeded")
                if any(modeled[i] > limits.max_weight + 1e-10 for i in risky):
                    reasons.append("independent_full_fill_concentration_exceeded")
                if modeled_es > scenario_cvar_loss(matrix, prior, 0.95) + 1e-8:
                    reasons.append("paper_full_fill_cvar_worsened")
            except (KeyError, TypeError, ValueError, OverflowError, IndexError):
                reasons.append("missing_independent_paper_cashflow_evidence")
        before = scenario_cvar_loss(matrix, prior, alpha=0.95)
        after = scenario_cvar_loss(matrix, new, alpha=0.95)
        observed.update({"prior_cvar95": float(before), "target_cvar95": float(after),
                         "prior_weights": prior.tolist(),
                         "target_weights": new.tolist()})
        if after > before + 1e-8:
            reasons.append("risk_reduction_cvar_worsened")
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError):
        reasons.append("missing_independent_risk_reduction_evidence")
    return observed, sorted(set(reasons))


def verify_paper_release(doc: dict, *, manifest: dict,
                         risk_snapshot: dict, permit: dict,
                         operator_policy: PaperRiskLimits,
                         verification_key: Ed25519PublicKey, now: str) -> dict:
    """Independent paper execution decision; broker writes ALWAYS forbidden."""
    reasons = []
    measurements = {}
    try:
        if not isinstance(verification_key, Ed25519PublicKey):
            raise ValueError("missing trusted operator public verification key")
        verify_manifest(manifest)
        risk_entry = manifest["inputs"]["risk_snapshot"]
        stored = json.loads(Path(risk_entry["path"]).read_text())
        if stored != risk_snapshot:
            reasons.append("risk_snapshot_not_manifest_bound")
        payload = {k: v for k, v in permit.items() if k != "ed25519_signature"}
        try:
            verification_key.verify(
                bytes.fromhex(str(permit.get("ed25519_signature", ""))),
                _blob(payload))
        except (ValueError, TypeError, InvalidSignature):
            reasons.append("invalid_paper_approval_signature")
        if (payload.get("signer_key_id") != _public_key_id(verification_key)):
            reasons.append("wrong_paper_approval_signer")
        if (payload.get("schema") != "rfa/paper-permit/2"
                or payload.get("scope") != "paper_only"
                or not payload.get("reviewer") or not payload.get("nonce")):
            reasons.append("invalid_paper_approval_scope")
        if (payload.get("manifest_sha256") != manifest["manifest_sha256"]
                or payload.get("decision_sha256") != decision_digest(doc)
                or payload.get("risk_snapshot_sha256") != _digest(risk_snapshot)
                or payload.get("operator_policy_sha256") != _digest(operator_policy.__dict__)):
            reasons.append("paper_approval_binding_mismatch")
        decision_time, current = _utc(doc["asof"]), _utc(now)
        if not decision_time <= current < _utc(payload["expires_at"]):
            reasons.append("paper_approval_expired_or_future")
        if not (doc.get("execution_gate") or {}).get("paper_plan_valid"):
            reasons.append("paper_order_gate_not_passed")
        if (doc.get("execution_gate") or {}).get("broker_execution_allowed") is not False:
            reasons.append("broker_permission_must_be_false")
        if not (doc.get("gate") or {}).get("act"):
            reasons.append("portfolio_gate_not_passed")
        measurements, risk_reasons = _check_independent_risk(
            doc, risk_snapshot, operator_policy, current)
        reasons += risk_reasons
        intent_metrics, intent_reasons = _check_risk_reduction_intent(
            doc, risk_snapshot, operator_policy)
        measurements["paper_intent"] = intent_metrics
        reasons += intent_reasons
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        reasons.append("missing_or_invalid_paper_authorization_evidence")
    return {
        "paper_release_eligible": not reasons,
        "broker_execution_allowed": False,
        "reason_codes": sorted(set(reasons)) or ["independent_paper_release_passed"],
        "independently_measured": measurements,
        "scope": "paper_only",
    }


class PaperNonceLedger:
    """Local one-time-use idempotency guard; not external tamperproof custody."""

    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(path)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS consumed_paper_permits(
            nonce TEXT PRIMARY KEY, signature TEXT NOT NULL)""")
        self.conn.commit()

    def consume(self, doc: dict, *, manifest: dict, risk_snapshot: dict,
                permit: dict, operator_policy: PaperRiskLimits,
                verification_key: Ed25519PublicKey, now: str) -> bool:
        # Do not accept a caller-supplied "approved" verdict: an LLM or CLI
        # could forge that mutable Boolean. Verify every safety condition
        # AGAIN immediately before consuming the one-use permit.
        verdict = verify_paper_release(
            doc, manifest=manifest, risk_snapshot=risk_snapshot,
            permit=permit, operator_policy=operator_policy,
            verification_key=verification_key, now=now)
        if not verdict["paper_release_eligible"]:
            return False
        nonce = str(permit["nonce"])
        if not nonce:
            raise ValueError("missing permit nonce")
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            self.conn.execute(
                "INSERT INTO consumed_paper_permits(nonce,signature) VALUES(?,?)",
                (nonce, str(permit["ed25519_signature"])))
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            self.conn.rollback()
            return False

    def close(self):
        self.conn.close()
