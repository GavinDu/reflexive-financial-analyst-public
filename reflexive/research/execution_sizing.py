"""Deterministic whole-share USD research reference, not a native fill engine.

Only call at the modeled execution session after all required marks are
available; the caller must independently enforce prior-session target intent.
Integer cents and parts-per-million weights make all rounding explicit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_POLICY = "usd_whole_share_sell_first_cents_v1"
_WEIGHT_SCALE = 1_000_000
_BPS_SCALE = 10_000
_MAX = 2**53 - 1


@dataclass(frozen=True, slots=True)
class OrderIntent:
    symbol: str
    signed_quantity: int
    price_cents: int
    fee_cents: int


@dataclass(frozen=True, slots=True)
class WholeSharePlan:
    policy: str
    opening_nav_cents: int
    closing_nav_cents: int
    opening_cash_cents: int
    closing_cash_cents: int
    reserved_cash_cents: int
    total_fee_cents: int
    cost_bps: int
    target_shares: tuple[tuple[str, int], ...]
    closing_shares: tuple[tuple[str, int], ...]
    unfilled_target_shares: tuple[tuple[str, int], ...]
    orders: tuple[OrderIntent, ...]
    broker_execution_allowed: bool = field(default=False, init=False)
    settlement_attested: bool = field(default=False, init=False)
    parity_certified: bool = field(default=False, init=False)


def _integer(value: object, name: str, *, minimum: int = 0, maximum: int = _MAX) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid sizing {name}: expected bounded literal integer")
    return value


def _fee(notional: int, bps: int) -> int:
    # Conservative upward cent rounding per order, not native commission policy.
    return (notional * bps + _BPS_SCALE - 1) // _BPS_SCALE


def plan_whole_share_rebalance(
    *, prices_cents: dict[str, int], shares: dict[str, int],
    weights_ppm: dict[str, int], cash_cents: int, cost_bps: int,
    reserved_cash_cents: int = 0,
) -> WholeSharePlan:
    """Plan one simultaneous-mark rebalance; no orders are sent.

    Floors targets on pre-fee marked NAV. Sell first, then allocate cash to
    buys in lexical symbol order, never borrowing or spending the cash reserve.
    Sale proceeds are immediately reusable *in this model only*. No venue,
    liquidity, slippage, queue, settlement or native timing claims are made.
    Unfunded target quantities remain visible; no redistribution is hidden.
    """
    if (any(type(panel) is not dict for panel in (prices_cents, shares, weights_ppm))
            or not 1 <= len(prices_cents) <= 1000
            or set(prices_cents) != set(shares) or set(prices_cents) != set(weights_ppm)
            or any(type(s) is not str or s == "CASH" or not re.fullmatch(r"[A-Z][A-Z0-9._-]{0,31}", s)
                   for s in prices_cents)):
        raise ValueError("invalid sizing universe: complete identical equity symbols required")
    cash = _integer(cash_cents, "cash")
    reserve = _integer(reserved_cash_cents, "reserve", maximum=cash)
    bps = _integer(cost_bps, "cost bps", maximum=1000)
    symbols = sorted(prices_cents)
    prices = {s: _integer(prices_cents[s], "price cents", minimum=1) for s in symbols}
    held = {s: _integer(shares[s], "shares") for s in symbols}
    weights = {s: _integer(weights_ppm[s], "weight ppm", maximum=_WEIGHT_SCALE) for s in symbols}
    if sum(weights.values()) > _WEIGHT_SCALE:
        raise ValueError("invalid sizing leverage: weight sum exceeds one million ppm")
    nav = _integer(cash + sum(held[s] * prices[s] for s in symbols), "NAV", minimum=1)
    targets = {s: weights[s] * nav // (_WEIGHT_SCALE * prices[s]) for s in symbols}
    orders: list[OrderIntent] = []
    for s in symbols:
        sell = max(0, held[s] - targets[s])
        if sell:
            notional = sell * prices[s]
            fee = _fee(notional, bps)
            cash += notional - fee
            held[s] -= sell
            orders.append(OrderIntent(s, -sell, prices[s], fee))
    for s in symbols:
        desired = max(0, targets[s] - held[s])
        # For integer available cash, notional + ceil(fee) <= cash is
        # equivalent to the following exact integer affordability bound.
        affordable = (cash - reserve) * _BPS_SCALE // (prices[s] * (_BPS_SCALE + bps))
        buy = min(desired, affordable)
        if buy:
            notional = buy * prices[s]
            fee = _fee(notional, bps)
            cash -= notional + fee
            held[s] += buy
            orders.append(OrderIntent(s, buy, prices[s], fee))
    total_fee = sum(order.fee_cents for order in orders)
    closing_nav = cash + sum(held[s] * prices[s] for s in symbols)
    if cash < reserve or closing_nav != nav - total_fee or closing_nav <= 0:
        raise ValueError("invalid sizing conservation or exhausted NAV")
    return WholeSharePlan(
        policy=_POLICY, opening_nav_cents=nav, closing_nav_cents=closing_nav,
        opening_cash_cents=cash_cents, closing_cash_cents=cash,
        reserved_cash_cents=reserve, total_fee_cents=total_fee, cost_bps=bps,
        target_shares=tuple(targets.items()), closing_shares=tuple(held.items()),
        unfilled_target_shares=tuple((s, targets[s] - held[s]) for s in symbols if held[s] != targets[s]),
        orders=tuple(orders),
    )
