"""Convert a gated target allocation into guarded, paper-only limit ladders.

Never submits orders. Requires point-in-time bids/asks and actual holdings;
unknown quantities are blocked instead of being inferred from stale prices.
Buy funding is based on existing free cash, *not* anticipated sell proceeds.
"""
from __future__ import annotations

import math
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from hashlib import sha256

from reflexive.research.execution import propose_levels


def _number(value: object) -> float:
    """Never coerce untrusted bool/text/nonfinite evidence into a paper order."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("order policy and market evidence must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite order economics")
    return number


def _utc(value: str) -> datetime:
    dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        raise ValueError("timestamps must include timezone")
    return dt.astimezone(UTC)


def _valid_quote(quote: dict, at: datetime, max_age: int, max_spread_bps: float) -> str | None:
    try:
        t = _utc(quote["asof"])
        bid, ask = _number(quote["bid"]), _number(quote["ask"])
        if t > at or (at - t).total_seconds() > max_age:
            return "stale_or_future_quote"
        if not (math.isfinite(bid) and math.isfinite(ask) and 0 < bid <= ask):
            return "invalid_bid_ask"
        if (ask - bid) / ((ask + bid) / 2) * 10000 > max_spread_bps:
            return "spread_exceeds_limit"
    except (KeyError, ValueError, TypeError, OverflowError):
        return "invalid_quote"
    return None


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    blocked: list[dict] = []
    base = {"status": "not_ready", "mode": "paper_only", "orders": [], "blocked": blocked,
            "reason_code": ""}
    proposal, gate = doc.get("proposal") or {}, doc.get("gate") or {}
    if proposal.get("status") != "candidate" or gate.get("act") is not True:
        base["reason_code"] = "allocation_gate_did_not_pass"
        out["order_plan"] = base
        return out
    try:
        at = _utc(doc["asof"])
    except (KeyError, ValueError, TypeError):
        base["reason_code"] = "missing_timestamped_asof"
        out["order_plan"] = base
        return out
    book = doc.get("book") or {}
    try:
        total = _number(book["total_market_value"])
        raw_positions = book["positions"]
        if total <= 0 or not isinstance(raw_positions, list) or not raw_positions:
            raise ValueError("missing reconciled position entries")
        positions = {}
        for position in raw_positions:
            if not isinstance(position, dict):
                raise TypeError("invalid portfolio holding")
            symbol = position.get("ticker")
            if (not isinstance(symbol, str) or not symbol.strip()
                    or symbol in positions):
                raise ValueError("invalid or duplicated holding ticker")
            positions[symbol] = position
    except (ValueError, TypeError, KeyError, OverflowError):
        base["reason_code"] = "invalid_portfolio_snapshot"
        out["order_plan"] = base
        return out
    assets = proposal.get("assets") or []
    weights = proposal.get("weights") or []
    try:
        if (not isinstance(assets, list) or not isinstance(weights, list)
                or len(assets) != len(weights) or not assets
                or any(not isinstance(a, str) or not a.strip() for a in assets)
                or len(set(assets)) != len(assets)):
            raise ValueError("unreconciled allocation assets")
        validated_weights = [_number(w) for w in weights]
        if (any(w < 0 for w in validated_weights)
                or abs(math.fsum(validated_weights) - 1.0) > 1e-6):
            raise ValueError("invalid allocation weights")
    except (ValueError, TypeError, OverflowError):
        base["reason_code"] = "invalid_allocation_weights"
        out["order_plan"] = base
        return out
    execution = (doc.get("policy") or {}).get("execution") or {}
    try:
        max_quote_age = execution.get("max_quote_age_seconds", 900)
        max_spread = _number(execution.get("max_spread_bps", 80))
        min_trade = _number(execution.get("min_trade_notional", 25))
        max_book_age = _number(execution.get("max_book_age_hours", 36))
        floor = _number(((doc.get("policy") or {}).get("constraints") or {}).get("cash_floor", 0))
        commission_bps = _number(execution["commission_bps"])
        raw_cash = _number((positions.get("CASH") or {}).get("market_value", 0))
        if (type(max_quote_age) is not int
                or not 1 <= max_quote_age <= 86400
                or not 0 < max_spread <= 10000
                or min_trade < 0 or not 0 < max_book_age <= 168
                or not 0 <= floor <= 1
                or not 0 <= commission_bps <= 1000
                or raw_cash < 0 or raw_cash > total):
            raise ValueError("invalid finite policy or available cash")
        budget = _number(max(0.0, raw_cash - total * floor))
        book_at = _utc(book["asof"])
        if book_at > at or (at - book_at).total_seconds() > max_book_age * 3600:
            base["reason_code"] = "stale_portfolio_snapshot"
            out["order_plan"] = base
            return out
    except (ValueError, TypeError, KeyError, OverflowError):
        base["reason_code"] = "missing_or_invalid_execution_policy"
        out["order_plan"] = base
        return out
    quotes = doc.get("quotes") or {}
    # Never interpret an explicitly malformed pending-order ledger as empty:
    # that would manufacture free cash and available sellable inventory.
    open_orders = doc.get("open_orders", [])
    if not isinstance(quotes, dict) or not isinstance(open_orders, list):
        base["reason_code"] = "malformed_quote_or_open_order_inventory"
        out["order_plan"] = base
        return out
    pending_symbols: set[str] = set()
    for pending in open_orders:
        try:
            qty = _number(pending["remaining_quantity"])
            side = pending["side"]
            sym = pending["symbol"]
            px = _number(pending["limit_price"])
            notional = qty * px
            if (not isinstance(sym, str) or not sym.strip() or sym == "CASH"
                    or qty < 0 or px <= 0 or not math.isfinite(notional)
                    or side not in ("BUY", "SELL")):
                raise ValueError
            if qty > 0:
                pending_symbols.add(sym)
                if side == "BUY":
                    pending_fee = _number(pending["commission_bps"])
                    if not 0 <= pending_fee <= 1000:
                        raise ValueError("invalid pending buy commission")
                    obligation = notional * (1 + pending_fee / 10000)
                    if not math.isfinite(obligation):
                        raise ValueError("overflowed pending reservation")
                    budget -= obligation
                    if not math.isfinite(budget):
                        raise ValueError("overflowed pending reservation")
        except (ValueError, TypeError, KeyError, OverflowError):
            base["reason_code"] = "malformed_existing_open_order"
            out["order_plan"] = base
            return out
    budget = max(0.0, budget)
    orders: list[dict] = []
    # Sells first in the report, but their expected proceeds never finance buys.
    changes = []
    try:
        for asset, weight in zip(assets, validated_weights):
            if asset == "CASH":
                continue
            current = _number((positions.get(asset) or {}).get("market_value", 0))
            delta = _number(weight * total - current)
            if current < 0:
                raise ValueError("negative source holding value")
            if abs(delta) >= min_trade:
                changes.append((asset, delta))
    except (TypeError, ValueError, OverflowError):
        base["reason_code"] = "invalid_holding_or_target_economics"
        out["order_plan"] = base
        return out
    for asset, delta in sorted(changes, key=lambda row: (row[1] > 0, row[0])):
        if asset in pending_symbols:
            blocked.append({"symbol": asset, "reason_code": "open_order_requires_reconciliation"})
            continue
        quote = quotes.get(asset)
        reason = _valid_quote(quote, at, max_quote_age, max_spread) if isinstance(quote, dict) else "missing_quote"
        if reason:
            blocked.append({"symbol": asset, "reason_code": reason})
            continue
        side = "BUY" if delta > 0 else "SELL"
        try:
            lot_size = _number(quote.get("lot_size", 1))
            tick_size = _number(quote.get("tick_size", 0.01))
            if lot_size <= 0 or tick_size <= 0:
                raise ValueError("invalid positive lot or tick")
        except (ValueError, TypeError, OverflowError):
            blocked.append({"symbol": asset, "reason_code": "invalid_lot_or_tick_size"})
            continue
        if side == "SELL":
            available = (positions.get(asset) or {}).get("quantity")
            if available is None:
                blocked.append({"symbol": asset, "reason_code": "unknown_sellable_quantity"})
                continue
            try:
                available_qty = _number(available)
                if available_qty < 0:
                    raise ValueError("invalid sellable position")
                quantity = min(abs(delta) / _number(quote["bid"]), available_qty)
            except (ValueError, TypeError, OverflowError):
                blocked.append({"symbol": asset, "reason_code": "invalid_sellable_quantity"})
                continue
        else:
            if budget < min_trade:
                blocked.append({"symbol": asset, "reason_code": "insufficient_uncommitted_cash"})
                continue
            quantity = min(delta, budget / (1 + commission_bps / 10000)) / _number(
                quote["ask"])
        try:
            candidates, method = propose_levels(
                symbol=asset, side=side, quantity=quantity, bid=_number(quote["bid"]),
                ask=_number(quote["ask"]), lot_size=lot_size, tick_size=tick_size,
                historical_returns=quote.get("historical_returns"),
                bars_per_window=execution.get("bars_per_window", (12, 39, 78)))
        except (ValueError, TypeError, OverflowError, ArithmeticError):
            blocked.append({"symbol": asset, "reason_code": "ladder_generation_failed"})
            continue
        if not candidates:
            blocked.append({"symbol": asset, "reason_code": "order_below_lot_size"})
            continue
        for order in candidates:
            order["model"] = method
            order["commission_bps"] = commission_bps
            order["quote_asof"] = quote["asof"]
            order["plan_asof"] = at.isoformat()
            order["order_id"] = sha256(f"{asset}|{side}|{order['level']}|{at.isoformat()}".encode()).hexdigest()[:20]
            orders.append(order)
        if side == "BUY":
            try:
                required = math.fsum(
                    _number(o["max_notional"]) * (1 + commission_bps / 10000)
                    for o in candidates)
            except (ValueError, TypeError, OverflowError):
                required = float("inf")
            if not math.isfinite(required) or required > budget:
                del orders[-len(candidates):]
                blocked.append({"symbol": asset, "reason_code": "buy_ladder_exceeds_uncommitted_cash"})
                continue
            budget -= required
    base.update({"status": "candidate_paper_only" if orders else "not_ready",
                 "reason_code": "paper_order_proposal" if orders else "no_valid_order_candidates",
                 "asof": at.isoformat(),
                 "valid_until": (at + timedelta(hours=72)).isoformat(),
                 "orders": orders, "reserved_buy_notional": round(sum(
                     o["max_notional"] for o in orders if o["side"] == "BUY"), 2),
                 "reserved_buy_cash_with_commission": math.fsum(
                     o["max_notional"] * (1 + commission_bps / 10000)
                     for o in orders if o["side"] == "BUY"),
                 "commission_source": "explicit_policy_model_not_observed_cost",
                 "remaining_free_cash": round(budget, 2),
                 "open_orders_considered": len(open_orders),
                 "unfilled_targets_are_not_guaranteed": True})
    out["order_plan"] = base
    return out
