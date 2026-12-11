"""Offline multi-bar modeled LIMIT fills through the original funded ledger.

All source, order acknowledgment, fill and cancellation receipts are *modeled*.
This bridge neither connects to brokers nor attests quotes, venue sessions,
queue priority, liquidity, settlement, or permission to trade capital.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from math import isfinite

from reflexive.research.paper_bar_source_windows import (
    ModeledBarReceipt,
    plan_causal_bar_windows,
)
from reflexive.research.paper_event_ledger import (
    PaperLedgerPolicy,
    PaperOrder,
    PaperTransition,
    order_plan_sha256,
    replay_paper_events,
)
from reflexive.research.paper_fills import FillAssumptions, simulate_limit_fill


def _modeled_id(order_id: str, kind: str, source: str) -> str:
    """Bounded deterministic local idempotency ID, never a broker receipt."""
    digest = sha256(json.dumps([order_id, kind, source], separators=(",", ":"))
                    .encode("utf-8")).hexdigest()
    return f"model:{digest}"


def replay_multi_modeled_bar_fills(
    *, order: PaperOrder, bars: list[ModeledBarReceipt],
    submitted_at: str, assumptions: FillAssumptions,
    policy: PaperLedgerPolicy, initial_cash_usd: float,
    initial_shares: dict[str, float], lot_size: float = 1.0,
    cancellation_requested_at: str | None = None,
    cancellation_at: str | None = None,
) -> dict:
    """Reconcile simulated candidate bars to actual canonical paper ledger.

    The order's artificial SUBMIT/ACK and any cancel acknowledgment are only
    local scenario events, not original brokerage messages. Fail closed if
    source-clock, funded ledger or fee assumptions disagree.
    """
    if (type(order) is not PaperOrder
            or type(assumptions) is not FillAssumptions
            or type(policy) is not PaperLedgerPolicy
            or type(lot_size) not in (int, float)):
        raise TypeError("typed modeled order, assumptions, policy and lot required")
    # The frozen Pydantic order and funding policy may also be mutated via
    # object.__setattr__ after their constructor checks. Capture fresh
    # fully validated values for the order-plan digest, source planner,
    # every fill and the actual funded replay to avoid mid-run policy drift.
    order = PaperOrder.model_validate(order.model_dump())
    policy = PaperLedgerPolicy.model_validate(policy.model_dump())
    # A frozen assumption object can be altered after construction. Capture
    # one revalidated copy for source planning, every modeled fill, and the
    # audit report so those stages cannot disagree about economics or clocks.
    assumptions = FillAssumptions(**asdict(assumptions))
    # Starting inventory belongs to the source state, not to the eventual
    # funded replay invocation. Pin a private plain-dict snapshot *before*
    # planning bars so later caller mutations cannot mint synthetic shares
    # or change the source inventory digest after source decisions were made.
    if type(initial_shares) is not dict:
        raise ValueError("invalid modeled initial share inventory")
    initial_shares = initial_shares.copy()
    # Lot size is an execution-model policy; validate it even when all bars
    # are halted or canceled. Bound magnitude before isfinite on a huge int.
    if abs(lot_size) > 1e9 or not isfinite(lot_size) or lot_size <= 0:
        raise ValueError("invalid modeled lot-size policy")
    if policy.order_plan_sha256 != order_plan_sha256([order]):
        raise ValueError("model order plan differs from pinned ledger order plan")
    if assumptions.max_quote_age_seconds != policy.max_quote_age_seconds:
        raise ValueError("model and ledger quote-age policy differ")
    if assumptions.commission_bps > policy.max_modeled_fee_bps:
        raise ValueError("model commission exceeds ledger maximum")

    # Source validation inside the planner is necessary but not enough:
    # caller-owned frozen bar objects can be mutated between planning and
    # fill modeling. Retain ONE validated local snapshot for BOTH steps.
    if (type(bars) is not list or not 1 <= len(bars) <= 252
            or any(type(b) is not ModeledBarReceipt for b in bars)):
        raise ValueError("invalid bounded paper source-bar schedule")
    source_bars = [ModeledBarReceipt(**asdict(b)) for b in bars]
    planned = plan_causal_bar_windows(
        source_bars, symbol=order.symbol,
        submitted_at=submitted_at,
        decision_asof=policy.decision_asof,
        replay_asof=policy.replay_asof,
        cancellation_requested_at=cancellation_requested_at,
        cancellation_at=cancellation_at,
        max_quote_age_seconds=assumptions.max_quote_age_seconds,
    )
    # Local synthetic order ACK has no independent broker source attestation.
    transitions = [
        PaperTransition(
            event_id=_modeled_id(order.order_id, "SUBMIT", submitted_at),
            order_id=order.order_id, sequence=1, kind="SUBMIT",
            occurred_at=submitted_at, known_at=submitted_at,
        ),
        PaperTransition(
            event_id=_modeled_id(order.order_id, "ACK", submitted_at),
            order_id=order.order_id, sequence=2, kind="ACK",
            occurred_at=submitted_at, known_at=submitted_at,
        ),
    ]
    cumulative = Decimal(0)
    models: list[dict] = []
    for bar, window in zip(source_bars, planned["bar_windows"], strict=True):
        if window["status"] != "candidate_research_only":
            models.append({"source_id": bar.source_id,
                           "status": window["status"], "reason_code": window["status"]})
            continue
        if cumulative >= Decimal(str(order.quantity)):
            models.append({"source_id": bar.source_id,
                           "status": "already_filled", "reason_code": "order_complete"})
            continue
        modeled = simulate_limit_fill(
            {
                "order_id": order.order_id, "symbol": order.symbol,
                "side": order.side, "quantity": order.quantity,
                "limit_price": order.limit_price, "lot_size": lot_size,
                "submitted_at": submitted_at,
            },
            {
                "symbol": bar.symbol, "start_at": bar.start_at,
                "end_at": bar.end_at, "quote_asof": bar.quote_at,
                "bid": bar.bid, "ask": bar.ask, "volume": bar.volume,
                "volatility": bar.volatility, "halted": bar.halted,
            },
            assumptions=assumptions,
            evaluated_at=bar.first_available_at,
            already_filled=float(cumulative),
        )
        models.append({"source_id": bar.source_id, **modeled})
        if modeled["status"] not in ("paper_simulated_partial", "paper_simulated_full"):
            continue
        q = Decimal(str(modeled["filled_quantity"]))
        cumulative += q
        kind = "FILL" if modeled["status"] == "paper_simulated_full" else "PARTIAL_FILL"
        if (kind == "FILL") != (cumulative == Decimal(str(order.quantity))):
            raise ValueError("modeled cumulative fill does not reconcile order quantity")
        transitions.append(PaperTransition(
            event_id=_modeled_id(order.order_id, "FILL", bar.source_id),
            order_id=order.order_id, sequence=len(transitions) + 1,
            kind=kind, occurred_at=bar.end_at,
            known_at=bar.first_available_at,
            fill_quantity=modeled["filled_quantity"],
            fill_price=modeled["fill_price"],
            fee_usd=modeled["commission"], quote_at=bar.quote_at,
        ))

    if cancellation_at is not None:
        if cumulative >= Decimal(str(order.quantity)):
            # A later effective cancellation of an already fully filled order
            # requires a separate modeled rejection/ack state machine.
            raise ValueError("modeled effective cancel contradicts prior full fill")
        transitions.append(PaperTransition(
            event_id=_modeled_id(order.order_id, "CANCEL", cancellation_at),
            order_id=order.order_id, sequence=len(transitions) + 1,
            kind="CANCEL", occurred_at=cancellation_at, known_at=cancellation_at,
        ))

    ledger = replay_paper_events(
        orders=[order], transitions=transitions,
        initial_cash_usd=initial_cash_usd, initial_shares=initial_shares,
        policy=policy,
    )
    modeled_fills = [r for r in models if r.get("status") in (
        "paper_simulated_partial", "paper_simulated_full")]
    if (len(ledger["fills"]) != len(modeled_fills)
            or ledger["broker_execution_allowed"] is not False
            or ledger["subfills_attested_by_broker"] is not False):
        raise ValueError("modeled stream and canonical funded ledger do not reconcile")
    for source, applied in zip(modeled_fills, ledger["fills"], strict=True):
        if (source["filled_quantity"] != applied["quantity"]
                or source["fill_price"] != applied["price"]
                or source["commission"] != applied["modeled_fee_usd"]):
            raise ValueError("modeled fill differs from funded ledger receipt")
    report = {
        "schema": "rfa/multi-bar-modeled-funded-replay/1",
        "status": "research_only_offline_modeled_replay",
        "order_plan_sha256": policy.order_plan_sha256,
        "source_window_sha256": planned["report_sha256"],
        "source_window_report": planned,
        "assumptions": asdict(assumptions),
        "lot_size_model": lot_size,
        "source_bar_model_results": models,
        "modeled_transitions": [x.model_dump(mode="json") for x in transitions],
        "funded_paper_replay": ledger,
        "source_vendor_attested": False,
        "quote_source_attested": False,
        "venue_calendar_attested": False,
        "original_broker_ack_or_fill_attested": False,
        "modeled_cancel_ack_source_attested": False,
        "native_nautilus_subfill_stream_attested": False,
        "paper_orders_executed": False,
        # Complete OHLC/volume/volatility is only known after bar close;
        # retroactive bar-end modeled fills are counterfactual research, NOT
        # evidence that an actionable queue/venue fill was then attainable.
        "bar_end_fills_are_retrospective_counterfactuals": True,
        "tradable_execution_timing_verified": False,
        "new_risk_authorized": False,
        "broker_execution_allowed": False,
        "promotion_authorized": False,
    }
    report["report_sha256"] = sha256(json.dumps(
        report, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    return report
