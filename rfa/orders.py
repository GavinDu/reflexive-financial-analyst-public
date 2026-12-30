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
from reflexive.research.execution.ladder import InvalidTouchHistoryError
from rfa.gate import apply as recompute_advisory_gate

# Conservative local sanity ceilings, NOT signed/approved risk policy.
# Domain policy ownership and independent promotion remain #3/#12/#27.
MAX_PAPER_QUOTE_AGE_SECONDS = 24 * 3600
MAX_PAPER_BOOK_AGE_HOURS = 72
MAX_PAPER_SPREAD_BPS = 1000


def _finite_number(value: object, *, integer: bool = False) -> float | int:
    """Reject boolean, string, nonfinite and coercive risk settings."""
    if integer:
        if type(value) is not int:
            raise ValueError("expected an integer execution control")
        return value
    if type(value) not in (int, float):
        raise ValueError("expected a numeric execution control")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite execution number")
    return number


def _utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError("order timestamp must be a string")
    if "Z" in value[:-1]:
        raise ValueError("order timestamp contains embedded Z")
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timestamps must include timezone")
    return dt.astimezone(UTC)


def _valid_quote(
    quote: dict, at: datetime, max_age: int, max_spread_bps: float
) -> str | None:
    try:
        t = _utc(quote["asof"])
        # Quote prices are market evidence, not permissive parsing inputs:
        # float(True) and float("100.05") must not become observed quotes.
        if type(quote["bid"]) not in (int, float) or type(quote["ask"]) not in (
            int,
            float,
        ):
            return "invalid_bid_ask"
        bid, ask = _finite_number(quote["bid"]), _finite_number(quote["ask"])
        if t > at or (at - t).total_seconds() > max_age:
            return "stale_or_future_quote"
        if not (math.isfinite(bid) and math.isfinite(ask) and 0 < bid <= ask):
            return "invalid_bid_ask"
        if (ask - bid) / ((ask + bid) / 2) * 10000 > max_spread_bps:
            return "spread_exceeds_limit"
    except (KeyError, ValueError, TypeError, OverflowError):
        return "invalid_quote"
    return None


def _canonical_book_and_proposal(
    book: object,
    proposal: dict,
) -> tuple[float, dict[str, dict], list[str], list[float]]:
    """Require a fully typed and reconciled *local* portfolio snapshot.

    The planner must not trust an upstream/serialized advisory PASS to make
    a duplicated position or text balance into funded tradable inventory.
    This does NOT attest original broker custody or source first-availability.
    """
    if (
        not isinstance(book, dict)
        or not isinstance(book.get("positions"), list)
        or not 1 <= len(book["positions"]) <= 1000
    ):
        raise ValueError("missing or oversized portfolio position inventory")
    total = _finite_number(book.get("total_market_value"))
    if total <= 0:
        raise ValueError("invalid positive portfolio NAV")
    positions: dict[str, dict] = {}
    values: list[float] = []
    for item in book["positions"]:
        if not isinstance(item, dict):
            raise TypeError("portfolio position must be a mapping")
        symbol = item.get("ticker")
        if (
            type(symbol) is not str
            or not symbol.strip()
            or len(symbol) > 64
            or symbol in positions
        ):
            raise ValueError("missing or duplicated portfolio symbol")
        value = _finite_number(item.get("market_value"))
        if value < 0:
            raise ValueError("negative portfolio position value")
        if "quantity" in item:
            quantity = _finite_number(item["quantity"])
            if quantity < 0:
                raise ValueError("negative or unknown portfolio inventory")
        positions[symbol] = item
        values.append(value)
    if "CASH" not in positions:
        raise ValueError("portfolio cash must be explicit")
    # A missing or duplicated position must never mint apparent purchasing
    # power. One cent of posted-book tolerance is for currency rounding,
    # not broker inventory attestation.
    actual_total = math.fsum(values)
    if not math.isfinite(actual_total) or abs(actual_total - total) > 0.01:
        raise ValueError("portfolio positions do not reconcile to total NAV")
    assets, raw_weights = proposal.get("assets"), proposal.get("weights")
    if (
        not isinstance(assets, list)
        or not isinstance(raw_weights, list)
        or not assets
        or len(assets) != len(raw_weights)
        or len(assets) > len(positions)
        or any(type(symbol) is not str or not symbol.strip() for symbol in assets)
        or len(set(assets)) != len(assets)
        or assets.count("CASH") != 1
        or set(assets) - set(positions)
    ):
        raise ValueError("invalid candidate asset universe")
    weights = [_finite_number(weight) for weight in raw_weights]
    if (
        any(weight < 0 or weight > 1 for weight in weights)
        or abs(math.fsum(weights) - 1.0) > 1e-9
    ):
        raise ValueError("unfunded or invalid candidate target weights")
    return float(total), positions, assets, weights


def apply(doc: dict) -> dict:
    out = deepcopy(doc)
    blocked: list[dict] = []
    base = {
        "status": "not_ready",
        "mode": "paper_only",
        "execution_mode": "PAPER_TRADING",
        "orders": [],
        "blocked": blocked,
        "broker_execution_allowed": False,
        "new_risk_authorized": False,
        "order_submission_authorized": False,
        "reason_code": "",
    }
    proposal = doc.get("proposal")
    # A serialized gate.act=true is attacker-controlled. Always recompute.
    fresh_gate = recompute_advisory_gate(doc)["gate"]
    out["gate"] = fresh_gate
    out["broker_execution_allowed"] = False
    out["new_risk_authorized"] = False
    if isinstance(out.get("execution_gate"), dict):
        out["execution_gate"]["broker_execution_allowed"] = False
        out["execution_gate"]["new_risk_authorized"] = False
    if (
        not isinstance(proposal, dict)
        or proposal.get("status") != "candidate"
        or not fresh_gate["research_risk_screen_passed"]
    ):
        base["reason_code"] = "independent_final_target_gate_did_not_pass"
        base["gate_reason_codes"] = fresh_gate["reason_codes"]
        out["order_plan"] = base
        return out
    try:
        at = _utc(doc["asof"])
    except (KeyError, ValueError, TypeError):
        base["reason_code"] = "missing_timestamped_asof"
        out["order_plan"] = base
        return out
    book = doc.get("book")
    try:
        total, positions, assets, weights = _canonical_book_and_proposal(book, proposal)
    except (ValueError, TypeError, OverflowError):
        base["reason_code"] = "invalid_or_unreconciled_portfolio_snapshot"
        out["order_plan"] = base
        return out
    from rfa.account_orders import place
    from rfa.accounts import read_accounts
    from rfa.eligibility import below_implementation

    held_back = below_implementation(doc.get("instruments"), assets, doc.get("asof"))
    if isinstance(held_back, str):
        base["reason_code"] = held_back
        out["order_plan"] = base
        return out
    not_tradable = {assets[i] for i in held_back}
    execution = (doc.get("policy") or {}).get("execution") or {}
    try:
        if not isinstance(execution, dict):
            raise TypeError("execution settings must be a mapping")
        windows = execution.get("bars_per_window", (12, 39, 78))
        if (
            not isinstance(windows, (list, tuple))
            or len(windows) != 3
            or any(
                type(window) is not int or not 1 <= window <= 500 for window in windows
            )
        ):
            raise ValueError("invalid forward bar horizons")
        max_quote_age = _finite_number(
            execution.get("max_quote_age_seconds", 900), integer=True
        )
        max_spread = _finite_number(execution.get("max_spread_bps", 80))
        min_trade = _finite_number(execution.get("min_trade_notional", 25))
        max_book_age = _finite_number(execution.get("max_book_age_hours", 36))
        floor = _finite_number(
            ((doc.get("policy") or {}).get("constraints") or {}).get("cash_floor", 0)
        )
        free_cash = _finite_number((positions.get("CASH") or {}).get("market_value"))
        budget = max(0.0, free_cash - total * floor)
        if not (
            0 <= floor <= 1
            and min_trade >= 0
            and 0 < max_quote_age <= MAX_PAPER_QUOTE_AGE_SECONDS
            and 0 < max_spread <= MAX_PAPER_SPREAD_BPS
            and 0 < max_book_age <= MAX_PAPER_BOOK_AGE_HOURS
        ):
            raise ValueError("invalid execution limits")
        book_at = _utc(book["asof"])
        if book_at > at or (at - book_at).total_seconds() > max_book_age * 3600:
            base["reason_code"] = "stale_portfolio_snapshot"
            out["order_plan"] = base
            return out
    except (ValueError, TypeError, KeyError, OverflowError):
        base["reason_code"] = "missing_or_invalid_execution_policy"
        out["order_plan"] = base
        return out
    try:
        accounts = read_accounts(doc)
    except (TypeError, AttributeError, KeyError, ValueError):
        accounts = "invalid_account_policy"
    if isinstance(accounts, str):
        base["reason_code"] = accounts
        out["order_plan"] = base
        return out
    quotes = doc.get("quotes") or {}
    # An explicit malformed order inventory is not the same as NO orders.
    # The independent last-hop screen already enforces this contract, but
    # the standalone planner must not emit optimistic candidate paper plans.
    pending_inventory = doc.get("open_orders", [])
    if not isinstance(pending_inventory, list) or len(pending_inventory) > 1000:
        base["reason_code"] = "malformed_existing_open_order"
        out["order_plan"] = base
        return out
    pending_symbols: set[str] = set()
    pending_ids: set[str] = set()
    open_buys = 0.0
    for pending in pending_inventory:
        try:
            if not isinstance(pending, dict):
                raise TypeError("open order must be a mapping")
            qty = _finite_number(pending["remaining_quantity"])
            px = _finite_number(pending["limit_price"])
            side = pending["side"]
            sym = pending["symbol"]
            if (
                type(sym) is not str
                or not sym.strip()
                or len(sym) > 64
                or sym == "CASH"
                or sym not in positions
                or type(side) is not str
                or side not in ("BUY", "SELL")
                or qty < 0
                or px <= 0
                or not math.isfinite(qty * px)
            ):
                raise ValueError("malformed existing order reservation")
            if "order_id" in pending:
                order_id = pending["order_id"]
                if (
                    type(order_id) is not str
                    or not order_id.strip()
                    or len(order_id) > 128
                    or order_id in pending_ids
                ):
                    raise ValueError("missing or duplicated pending order id")
                pending_ids.add(order_id)
            if qty > 0:
                pending_symbols.add(sym)
                if side == "BUY":
                    budget -= qty * px
                    open_buys += qty * px
        except (ValueError, TypeError, KeyError, OverflowError):
            base["reason_code"] = "malformed_existing_open_order"
            out["order_plan"] = base
            return out
    budget = max(0.0, budget)
    orders: list[dict] = []
    # Sells first in the report, but their expected proceeds never finance buys.
    changes = []
    for asset, weight in zip(assets, weights):
        if asset == "CASH":
            continue
        current = float(positions[asset]["market_value"])
        delta = weight * total - current
        if abs(delta) >= min_trade:
            changes.append((asset, delta))
    def ladder(asset, side, quantity, quote, account=None):
        lot_size = _finite_number(quote.get("lot_size", 1))
        tick_size = _finite_number(quote.get("tick_size", 0.01))
        try:
            candidates, method = propose_levels(
                symbol=asset,
                side=side,
                quantity=quantity,
                bid=float(quote["bid"]),
                ask=float(quote["ask"]),
                lot_size=lot_size,
                tick_size=tick_size,
                historical_returns=quote.get("historical_returns"),
                bars_per_window=windows,
            )
        except InvalidTouchHistoryError:
            return "invalid_historical_return_evidence"
        except (ValueError, TypeError, OverflowError):
            return "ladder_generation_failed"
        if not candidates:
            return "order_below_lot_size"
        for order in candidates:
            order["model"] = method
            order["quote_asof"] = quote["asof"]
            order["plan_asof"] = at.isoformat()
            order_id = f"{asset}|{side}|{order['level']}|{at.isoformat()}"
            if account is not None:
                order["account"] = account
                order_id += f"|{account}"
            order["order_id"] = sha256(order_id.encode()).hexdigest()[:20]
        return candidates

    wanted = []
    for asset, delta in sorted(changes, key=lambda row: (row[1] > 0, row[0])):
        if asset in not_tradable:
            blocked.append(
                {"symbol": asset, "reason_code": "instrument_below_implementation"}
            )
            continue
        if asset in pending_symbols:
            blocked.append(
                {"symbol": asset, "reason_code": "open_order_requires_reconciliation"}
            )
            continue
        quote = quotes.get(asset)
        reason = (
            _valid_quote(quote, at, max_quote_age, max_spread)
            if isinstance(quote, dict)
            else "missing_quote"
        )
        if reason:
            blocked.append({"symbol": asset, "reason_code": reason})
            continue
        side = "BUY" if delta > 0 else "SELL"
        try:
            lot_size = _finite_number(quote.get("lot_size", 1))
            tick_size = _finite_number(quote.get("tick_size", 0.01))
            if lot_size <= 0 or tick_size <= 0:
                raise ValueError("nonpositive modeled instrument increment")
        except (ValueError, TypeError, OverflowError):
            blocked.append({"symbol": asset, "reason_code": "invalid_lot_or_tick_size"})
            continue
        if accounts is not None:
            wanted.append((asset, side, abs(delta), quote))
            continue
        if side == "SELL":
            available = (positions.get(asset) or {}).get("quantity")
            if available is None:
                blocked.append(
                    {"symbol": asset, "reason_code": "unknown_sellable_quantity"}
                )
                continue
            quantity = min(abs(delta) / float(quote["bid"]), float(available))
        else:
            if budget < min_trade:
                blocked.append(
                    {"symbol": asset, "reason_code": "insufficient_uncommitted_cash"}
                )
                continue
            quantity = min(delta, budget) / float(quote["ask"])
        result = ladder(asset, side, quantity, quote)
        if isinstance(result, str):
            blocked.append({"symbol": asset, "reason_code": result})
            continue
        orders.extend(result)
        if side == "BUY":
            budget -= sum(o["max_notional"] for o in result)
            # Model-derived buy limits never exceed the ask in normal input;
            # if a quote anomaly produces one, the independent gate rejects it.
    if accounts is not None:
        placed, held_back, trades, unplaced, budget = place(
            wanted,
            accounts,
            (doc.get("tax_costs") or {}).get("sale_lots") or {},
            budget,
            open_buys,
            min_trade,
            ladder,
        )
        orders.extend(placed)
        blocked.extend(held_back)
    base.update(
        {
            "status": "candidate_paper_only" if orders else "not_ready",
            "reason_code": "paper_order_proposal"
            if orders
            else "no_valid_order_candidates",
            "asof": at.isoformat(),
            "valid_until": (at + timedelta(hours=72)).isoformat(),
            "orders": orders,
            "reserved_buy_notional": round(
                sum(o["max_notional"] for o in orders if o["side"] == "BUY"), 2
            ),
            "remaining_free_cash": round(budget, 2),
            "open_orders_considered": len(doc.get("open_orders") or []),
            "unfilled_targets_are_not_guaranteed": True,
        }
    )
    if accounts is not None:
        base["account_trades"] = trades
        base["account_unplaced"] = unplaced
    out["order_plan"] = base
    return out
