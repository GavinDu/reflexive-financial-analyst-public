"""Conservative paper-only LIMIT fill approximation for event-driven research.

This is a *bar-level* approximation, never L2/L3 queue simulation. Bid/ask
quotes must predate the execution bar; bar volume/volatility are only used
after that bar closes. A nonmarketable order or a modeled price beyond its
limit does NOT fill. This cannot establish executable live performance.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation, localcontext

from reflexive.research._clock_precision import require_microsecond_clock


def _utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise TypeError("timestamps require UTC offsets")
    require_microsecond_clock(value)
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("timestamps require UTC offsets")
    return dt.astimezone(UTC)


@dataclass(frozen=True)
class FillAssumptions:
    max_participation: float = 0.02
    impact_coefficient: float = 0.5
    commission_bps: float = 1.0
    max_quote_age_seconds: int = 120

    def __post_init__(self):
        # Dataclass annotations do not validate runtime JSON inputs.
        # Infinity in quote age silently disables the stale-quote gate.
        numeric = (self.max_participation, self.impact_coefficient,
                   self.commission_bps)
        if (any(not isinstance(x, (int, float)) or isinstance(x, bool)
                or not math.isfinite(x) for x in numeric)
                or not isinstance(self.max_quote_age_seconds, int)
                or isinstance(self.max_quote_age_seconds, bool)
                or not 0 < self.max_participation <= 0.20
                or not 0 <= self.impact_coefficient <= 10
                or not 0 <= self.commission_bps <= 1000
                or not 1 <= self.max_quote_age_seconds <= 86400):
            raise ValueError("invalid fill assumptions")


def _number(value: object) -> float:
    """Reject coercible text/boolean market and order fields."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("execution evidence must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite execution evidence")
    return number


def simulate_limit_fill(order: dict, bar: dict,
                        *, assumptions: FillAssumptions,
                        evaluated_at: str,
                        already_filled: float = 0.0) -> dict:
    """Evaluate a later bar; returns a deterministic paper-only non-broker fill."""
    # Precision is a public input contract, not a blocked-fill outcome.
    # Validate before the conservative simulation catch-all below.
    require_microsecond_clock(evaluated_at)
    result = {"status": "blocked", "filled_quantity": 0.0,
              "remaining_quantity": None, "fill_price": None,
              "commission": 0.0, "market_impact": None,
              "reason_code": "",
              "fills_are_synthetic_model_only": True,
              "native_nautilus_subfill_stream_attested": False,
              "original_broker_fill_attested": False,
              "venue_queue_priority_attested": False,
              "promotion_authorized": False,
              "broker_execution_allowed": False}
    try:
        # A frozen dataclass can be modified after its original validation
        # through object.__setattr__. Revalidate a private snapshot here so
        # stale-quote, fee, impact and participation policy stays consistent
        # for the entire single modeled fill calculation.
        if type(assumptions) is not FillAssumptions:
            raise TypeError("typed fill assumptions required")
        assumptions = FillAssumptions(**asdict(assumptions))
        # Plain source dictionaries are caller-owned. Pin order and bar
        # fields before the clock/quote and modeled economics calculations;
        # a post-validation update must not rewrite modeled cashflows.
        if type(order) is not dict or type(bar) is not dict:
            raise TypeError("typed plain order/bar source dictionaries required")
        order = order.copy()
        bar = bar.copy()
        symbol = order["symbol"]
        side = order["side"]
        qty, limit_price = _number(order["quantity"]), _number(order["limit_price"])
        filled = _number(already_filled)
        if (not isinstance(symbol, str) or not symbol or symbol.casefold() == "cash"
                or not isinstance(side, str)
                or side not in ("BUY", "SELL")
                or not all(math.isfinite(x) for x in (qty, limit_price, filled))
                or qty <= 0 or limit_price <= 0 or filled < 0 or filled > qty):
            raise ValueError("invalid order")
        result["remaining_quantity"] = qty - filled
        # Source identity is mandatory: equal bid/ask on another instrument
        # is never evidence that this order could fill. No aliases or inferred
        # symbol are permitted without a separate versioned security master.
        bar_symbol = bar.get("symbol") if isinstance(bar, dict) else None
        if type(bar_symbol) is not str or bar_symbol != symbol:
            result["reason_code"] = "missing_or_mismatched_bar_symbol"
            return result
        entered = _utc(order["submitted_at"])
        opened = _utc(bar["start_at"])
        ended = _utc(bar["end_at"])
        quote_time = _utc(bar["quote_asof"])
        evaluated = _utc(evaluated_at)
        # A bar that begins at submission time is not a later source bar.
        # Aggregate bar volume cannot establish same-instant execution.
        if not (entered < opened < ended <= evaluated):
            result["reason_code"] = "future_bar_or_order_time_mismatch"
            return result
        # The quote must precede the opening bar, but modeled fill
        # economics use the *completed* bar. Bound its age at bar END,
        # consistent with the canonical paper ledger fill event clock and
        # the causal multi-bar source preflight. Checking only at bar open
        # permits a stale quote to price an after-close modeled fill.
        if not (0 < (opened - quote_time).total_seconds()
                and (ended - quote_time).total_seconds()
                <= assumptions.max_quote_age_seconds):
            result["reason_code"] = "stale_or_future_quote"
            return result
        # Missing or ambiguous halt status is not evidence that an exchange
        # was open. Never coerce "false", 0 or None into a tradable bar.
        if not isinstance(bar.get("halted"), bool):
            result["reason_code"] = "missing_or_invalid_market_halt_status"
            return result
        if bar["halted"]:
            result["reason_code"] = "market_halted"
            return result
        bid, ask, volume, sigma = (_number(bar[key])
                                   for key in ("bid", "ask", "volume", "volatility"))
        lot = _number(order.get("lot_size", 1.0))
        if (not all(math.isfinite(x) for x in (bid, ask, volume, sigma, lot))
                or bid <= 0 or ask < bid or volume <= 0 or sigma < 0 or lot <= 0):
            raise ValueError("invalid execution bar")
        modeled_fee_bps = assumptions.commission_bps
        if "commission_bps" in order:
            ticket_fee_bps = _number(order["commission_bps"])
            if ticket_fee_bps < 0 or ticket_fee_bps > 1000:
                raise ValueError("invalid order commission")
            # Never charge fewer modeled fees than the original order's
            # explicit commission assumption or the scenario stress.
            modeled_fee_bps = max(modeled_fee_bps, ticket_fee_bps)
        # Decimal lot accounting refuses BOTH a nonconforming original
        # ticket and fractional previously filled quantities, rather than
        # reporting a false fill on an impossible remaining lot.
        with localcontext() as ctx:
            ctx.prec = 350
            lot_decimal = Decimal(str(lot))
            qty_decimal = Decimal(str(qty))
            filled_decimal = Decimal(str(filled))
            if qty_decimal % lot_decimal or filled_decimal % lot_decimal:
                result["reason_code"] = "unaligned_order_or_past_fill_lots"
                return result
            remain_decimal = qty_decimal - filled_decimal
            remaining = float(remain_decimal)
            result["remaining_quantity"] = remaining
            available = min(
                remain_decimal,
                Decimal(str(volume)) * Decimal(str(assumptions.max_participation)))
            lots = int((available / lot_decimal).to_integral_value(
                rounding=ROUND_FLOOR))
            executed = Decimal(lots) * lot_decimal
            units = float(executed)
            left = remain_decimal - executed
        if units <= 0:
            result["reason_code"] = "insufficient_volume_or_filled"
            return result
        if not math.isfinite(units) or units > remaining or left < 0:
            result["reason_code"] = "nonfinite_modeled_fill_economics"
            return result
        # Impact cost uses executed participation, not requested quantity,
        # and never assumes a guaranteed touch or unknown queue priority.
        mid = (bid + ask) / 2
        impact = mid * assumptions.impact_coefficient * sigma * math.sqrt(units / volume)
        modeled_price = (ask + impact) if side == "BUY" else (bid - impact)
        if ((side == "BUY" and modeled_price > limit_price + 1e-12)
                or (side == "SELL" and modeled_price < limit_price - 1e-12)):
            result["reason_code"] = "limit_not_marketable_after_modeled_impact"
            return result
        if not math.isfinite(impact) or not math.isfinite(modeled_price):
            result["reason_code"] = "nonfinite_modeled_fill_economics"
            return result
        # Conservative price ticks: never display a better execution price
        # than modeled (BUY ceil, SELL floor at eight decimals).
        with localcontext() as ctx:
            ctx.prec = 350
            rounded_price = float(Decimal(str(modeled_price)).quantize(
                Decimal("0.00000001"),
                rounding=ROUND_CEILING if side == "BUY" else ROUND_FLOOR))
        if modeled_price <= 0 or rounded_price <= 0:
            result["reason_code"] = "invalid_modeled_execution_price"
            return result
        if ((side == "BUY" and rounded_price > limit_price)
                or (side == "SELL" and rounded_price < limit_price)):
            result["reason_code"] = "limit_not_marketable_after_modeled_impact"
            return result
        # The displayed eight-decimal execution price is the cashflow price.
        # Fees based on the prior unrounded price undercharged a BUY rounded
        # upward (and could disagree with an order ledger using fill_price).
        gross = units * rounded_price
        if not math.isfinite(gross) or gross <= 0:
            result["reason_code"] = "nonfinite_modeled_fill_economics"
            return result
        with localcontext() as ctx:
            ctx.prec = 350
            actual_notional = Decimal(str(units)) * Decimal(str(rounded_price))
            fee_decimal = (actual_notional * Decimal(str(modeled_fee_bps))
                           / Decimal(10000))
            reported_fee = float(fee_decimal.quantize(
                Decimal("0.00000001"), rounding=ROUND_CEILING))
        if not math.isfinite(reported_fee):
            result["reason_code"] = "nonfinite_modeled_fill_economics"
            return result
        result.update({
            "status": "paper_simulated_partial" if left > 0
                      else "paper_simulated_full",
            "filled_quantity": units,
            "remaining_quantity": float(left),
            "fill_price": rounded_price,
            "commission": reported_fee,
            "commission_assumption_bps": modeled_fee_bps,
            "market_impact": round(impact, 8),
            "reason_code": "modeled_fill_not_observed",
        })
        return result
    except (KeyError, ValueError, OverflowError, TypeError, InvalidOperation):
        result["reason_code"] = "missing_or_invalid_paper_fill_inputs"
        return result
