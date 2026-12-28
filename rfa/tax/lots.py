"""Tax lots, holding periods, lot selection, the tax on a sale and wash-sale screening.

Unknown inputs fail closed: a missing cost basis is treated as zero basis (the
whole sale is gain) and a missing acquisition date as short-term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Any

from rfa_core import native as _native


@dataclass
class Lot:
    ticker: str
    value: float  # current market value of the lot, USD
    basis: float | None = None  # total cost basis, USD; None = unknown
    acquired: date | None = None  # None = unknown
    account: str | None = None


def _day(d: date | None) -> tuple[int, int, int] | None:
    return None if d is None else (d.year, d.month, d.day)


def holding_term(acquired: date | None, sold: date) -> str:
    """'long' only if held more than one year; unknown dates are 'short'."""
    return "long" if _native.is_long_term(_day(acquired), _day(sold)) else "short"


# The lots file's ``tax_character`` for shares in an account where a sale is not taxed,
# such as an IRA or a 401(k).
TAX_ADVANTAGED = "tax_advantaged"


def held_lots(
    ticker: str,
    market_value: float | None,
    quantity: float | None,
    rows: list[dict[str, Any]],
) -> list[Lot] | None:
    """The rows of the lots file for one holding, valued at today's price.

    ``rows`` are complete rows of ``rfa.tax_lot_sources.load_lots``. Returns None when the
    holding's value or share count is unknown, so its lots can't be valued. Raises when the
    lots don't add up to the shares held, because the missing shares' cost is unknown.
    """
    if not market_value or not quantity:
        return None
    total = math.fsum(row["quantity"] for row in rows)
    if abs(total - quantity) > 1e-4 * quantity:
        raise ValueError(f"{ticker}: lots add up to {total:g} shares, not {quantity:g}")
    lots = []
    for row in rows:
        value = market_value * row["quantity"] / total
        sheltered = row["tax_character"] == TAX_ADVANTAGED
        lots.append(
            Lot(
                ticker,
                value,
                # No gain to tax: the sale stays inside the account.
                value if sheltered else row["quantity"] * row["cost_basis_per_unit"],
                date.fromisoformat(row["acquired_at"]),
                row["account"],
            )
        )
    return lots


def sale_tax(
    lots: list[Lot], dollars: float, sold_on: date, rates: dict[str, float]
) -> dict[str, float]:
    """The tax on selling ``dollars`` of a holding, taking the least-taxed lots first.

    Only gains are taxed. A loss is reported but not counted as a saving: whether it can be
    used depends on the year's other gains and on purchases within 30 days.
    """
    sale = plan_sale(lots, dollars, sold_on, rates, "min_tax")
    if sale["shortfall"] > 1e-6 * max(1.0, dollars):
        raise ValueError("sale is larger than the lots held")
    gains = [(row["gain"], rates[row["term"]]) for row in sale["lots"]]
    return {
        "tax": math.fsum(max(0.0, gain) * rate for gain, rate in gains),
        "gain": math.fsum(max(0.0, gain) for gain, _ in gains),
        "loss_not_counted": math.fsum(max(0.0, -gain) for gain, _ in gains),
    }


def plan_sale(
    lots: list[Lot],
    dollars: float,
    sold_on: date,
    rates: dict[str, float],
    method: str = "min_tax",
) -> dict[str, Any]:
    """Select lots to sell ``dollars`` of a position and report realized gains.

    ``rates`` maps 'short' and 'long' to the marginal tax rate on a gain of that
    term (used only to rank lots for method ``min_tax``).
    """
    if method not in ("min_tax", "fifo", "hifo"):
        raise ValueError(f"unknown lot method {method!r}")
    picked, shortfall = _native.plan_sale(
        [(lot.value, lot.basis, _day(lot.acquired)) for lot in lots],
        dollars, _day(sold_on), method, rates["short"], rates["long"],
    )
    out = {
        "short_gain": 0.0,
        "long_gain": 0.0,
        "sold": 0.0,
        "lots": [],
        "basis_unknown": False,
        "date_unknown": False,
        "shortfall": shortfall,
    }
    for index, amount, gain, long_term in picked:
        lot, term = lots[index], "long" if long_term else "short"
        row = {
            "ticker": lot.ticker,
            "sold": amount,
            "term": term,
            "gain": gain,
            "basis_unknown": lot.basis is None,
            "date_unknown": lot.acquired is None,
        }
        out[f"{term}_gain"] += gain
        out["sold"] += amount
        out["basis_unknown"] |= row["basis_unknown"]
        out["date_unknown"] |= row["date_unknown"]
        out["lots"].append(row)
    return out


def wash_sale_flag(
    ticker: str,
    loss: float,
    asof: date,
    recent_purchases: list[dict[str, Any]],
    applies: bool,
) -> bool:
    """True if a loss sale falls inside the 30-day window of a purchase."""
    if not applies:
        return False
    days = [
        date.fromisoformat(d) if isinstance(d, str) else d
        for d in (p.get("date") for p in recent_purchases or []
                  if str(p.get("ticker", "")).upper() == ticker)
    ]
    return _native.is_wash_sale(loss, [(asof - d).days for d in days if d])
