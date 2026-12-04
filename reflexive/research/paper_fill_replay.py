"""Conservative deterministic paper-only partial-fill accounting.

No live broker adapter. Prices and fills are modeled, not observed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _amount(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("invalid fill amount")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("invalid fill amount") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError("nonfinite or negative fill amount")
    return number


@dataclass(frozen=True)
class PaperFill:
    action_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    fee: float


def replay_paper_fills(*, cash: float, holdings: dict[str, float],
                       fills: list[PaperFill]) -> dict:
    """Reject overfills, duplicate IDs, negative cash or short sales.

    Explicitly excludes settlement, slippage estimation, borrow and pending
    orders; this is a fill-accounting primitive, not a complete broker ledger.
    """
    balance = _amount(cash)
    if (not isinstance(holdings, dict) or not isinstance(fills, list)
            or any(not isinstance(k, str) or not k.strip() or k == "CASH"
                   for k in holdings)):
        raise ValueError("invalid paper ledger inputs")
    positions = {name: _amount(qty) for name, qty in holdings.items()}
    seen: set[str] = set()
    for fill in fills:
        if not isinstance(fill, PaperFill):
            raise TypeError("invalid paper fill")
        if (not isinstance(fill.action_id, str) or not fill.action_id.strip()
                or fill.action_id in seen
                or not isinstance(fill.symbol, str) or not fill.symbol.strip()
                or fill.symbol == "CASH" or fill.side not in ("BUY", "SELL")):
            raise ValueError("duplicate or invalid fill identity")
        seen.add(fill.action_id)
        quantity, price, fee = (_amount(fill.quantity),
                                _amount(fill.price), _amount(fill.fee))
        if quantity <= 0 or price <= 0:
            raise ValueError("nonpositive fill")
        notional = _amount(quantity * price)
        if notional == 0:
            raise ValueError("paper fill notional underflow")
        if fill.side == "BUY":
            debit = _amount(notional + fee)
            if debit > balance:
                raise ValueError("paper cash exceeded")
            next_balance = _amount(balance - debit)
            next_position = _amount(positions.get(fill.symbol, 0.) + quantity)
            balance = next_balance
            positions[fill.symbol] = next_position
        else:
            available = positions.get(fill.symbol, 0.)
            if quantity > available:
                raise ValueError("paper sell inventory exceeded")
            if fee > notional:
                raise ValueError("paper sale fee exceeds proceeds")
            next_position = _amount(available - quantity)
            next_balance = _amount(balance + _amount(notional - fee))
            positions[fill.symbol] = next_position
            balance = next_balance
    # Do not round away a real liability or manufacture a small positive
    # balance. Callers own the decimal/lot-size policy for their venue.
    return {"cash": balance, "positions": positions,
            "processed_action_ids": sorted(seen),
            "cost_provenance": "modeled_not_observed",
            "broker_execution_allowed": False}
